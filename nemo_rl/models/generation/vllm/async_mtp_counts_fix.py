# SPDX-License-Identifier: Apache-2.0
"""Preserve accepted-token count ownership across async MTP batch changes.

The audited V1 align path reorders a pinned D2H destination before waiting for
the copy, then gathers those already-reordered rows again. Upstream report:
https://github.com/vllm-project/vllm/pull/53919.
"""

import __future__

import ast
import inspect
import logging
import textwrap
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakKeyDictionary

from nemo_rl.models.generation.vllm.mrope_slot_fix import _implementation_hash

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

G_NATIVE_STATES_SHA256 = (
    "3f661afeb5df033cc88bf7aad1df77d45cb57bcba92a0eed8355d909d2ae82c9"
)
G_NATIVE_PREPARE_SHA256 = (
    "b23f0db67a71b288a69534550b542f3cd3bc05ec0c8c48bdfa73656bf093f65b"
)
G_ENABLED = False


class _RemoveRepeatedGather(ast.NodeTransformer):
    def __init__(self) -> None:
        self.replacements = 0

    def visit_If(self, node: ast.If) -> ast.If | list[ast.stmt]:
        expected = ast.parse(
            "self.use_async_scheduling and prev_req_id_to_index", mode="eval"
        ).body
        if ast.dump(node.test) == ast.dump(expected):
            direct_copy = ast.parse(
                "self.num_accepted_tokens.np[:num_reqs] = "
                "self.input_batch.num_accepted_tokens_cpu[:num_reqs]"
            ).body
            if ast.dump(ast.Module(body=node.orelse, type_ignores=[])) != ast.dump(
                ast.Module(body=direct_copy, type_ignores=[])
            ):
                raise RuntimeError(
                    "Unexpected native accepted-token direct-copy branch"
                )
            self.replacements += 1
            return node.orelse
        self.generic_visit(node)
        return node


def _with_accepted_count_ownership(native: Callable) -> Callable:
    """Retain GDN state-slot counts while a request is temporarily unscheduled."""
    suspended_by_runner: WeakKeyDictionary[Any, dict[str, int]] = WeakKeyDictionary()

    @wraps(native)
    def update_states(self: "GPUModelRunner", output: "SchedulerOutput"):
        if not (
            self.use_async_scheduling
            and self.cache_config.mamba_cache_mode == "align"
            and self.num_accepted_tokens_event is not None
        ):
            return native(self, output)
        # Row removal and reordering must follow the previous pinned D2H copy.
        self.num_accepted_tokens_event.synchronize()
        batch = self.input_batch
        suspended = suspended_by_runner.get(self)
        leaving = {
            request: int(batch.num_accepted_tokens_cpu[index])
            for index, request in enumerate(batch.req_ids)
            if request not in output.num_scheduled_tokens
        }
        if suspended is None and not leaving:
            return native(self, output)
        if suspended is None:
            suspended = {}
            suspended_by_runner[self] = suspended
        suspended.update(leaving)
        reset = (
            set(output.finished_req_ids)
            | set(output.preempted_req_ids or ())
            | set(output.scheduled_cached_reqs.resumed_req_ids)
            | {request.req_id for request in output.scheduled_new_reqs}
        )
        for request in reset:
            suspended.pop(request, None)
        result = native(self, output)
        # InputBatch.add_request defaults to count1, but a temporarily removed
        # request still owns its speculative GDN banks and accepted state slot.
        if suspended:
            for index, request in enumerate(batch.req_ids):
                if request in suspended:
                    count = suspended.pop(request)
                    batch.num_accepted_tokens_cpu[index] = count
                    logging.getLogger(__name__).debug(
                        "Restored accepted-token count for cached request %s: %d",
                        request,
                        count,
                    )
        if not suspended:
            suspended_by_runner.pop(self, None)
        return result

    return update_states


def _patch_runner(runner_class: type["GPUModelRunner"]) -> None:
    """Apply both halves of the race fix to the exact audited native methods."""
    # vLLM imports are excluded from static checking; keep the foreign-class
    # method replacement at this narrow, source-verified dynamic boundary.
    hooks = cast(Any, runner_class)
    original_states = hooks._update_states
    original_prepare = hooks._prepare_inputs
    for implementation, expected in (
        (original_states, G_NATIVE_STATES_SHA256),
        (original_prepare, G_NATIVE_PREPARE_SHA256),
    ):
        actual = _implementation_hash(implementation)
        if actual != expected:
            raise RuntimeError(
                "Unsupported vLLM async accepted-count implementation: "
                f"{implementation.__name__} AST SHA256={actual}"
            )
    tree = ast.parse(textwrap.dedent(inspect.getsource(original_prepare)))
    function = tree.body[0]
    if (
        not isinstance(function, ast.FunctionDef)
        or function.decorator_list
        or original_prepare.__closure__ is not None
    ):
        raise RuntimeError("Expected an undecorated native input preparation method")
    transform = _RemoveRepeatedGather()
    tree = transform.visit(tree)
    if transform.replacements != 1:
        raise RuntimeError("Expected exactly one native accepted-count gather")
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, original_prepare.__code__.co_firstlineno - 1)
    namespace: dict[str, Any] = {}
    code = compile(
        tree,
        original_prepare.__code__.co_filename,
        "exec",
        flags=original_prepare.__code__.co_flags & __future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    # The method retains its actual module globals. Separate locals prevent
    # replacing any module-level symbol while compiling the audited method.
    exec(code, original_prepare.__globals__, namespace)
    prepare = wraps(original_prepare)(namespace[original_prepare.__name__])

    hooks._update_states = _with_accepted_count_ownership(original_states)
    hooks._prepare_inputs = prepare


def enable_async_mtp_counts_fix() -> None:
    """Enable the source-audited hook in an engine or spawned GPU worker."""
    global G_ENABLED
    if G_ENABLED:
        return
    # vLLM and its GPU model runner are optional inference dependencies.
    from vllm.distributed import get_tp_group
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _patch_runner(GPUModelRunner)
    _patch_tp_sampling(GPUModelRunner, get_tp_group)
    G_ENABLED = True
    logging.getLogger(__name__).info(
        "Enabled async MTP accepted-count fix: wait before row changes; copy current order"
    )


def _patch_tp_sampling(
    runner_class: type["GPUModelRunner"], group_getter: Callable[[], Any]
) -> None:
    """Use the output owner's accepted tokens on every TP rank before caching.

    Async sampling can disagree across ranks at a thinking-budget boundary.
    Synchronize token IDs before native state updates and drafting derive their
    acceptance counts. Only the TP leader's logprobs are returned to the caller.
    This small GPU broadcast runs outside the captured model forward.
    """
    hooks = cast(Any, runner_class)
    original = hooks._sample

    @wraps(original)
    def sample(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        if self.use_async_scheduling and self.speculative_config is not None:
            group = group_getter()
            if group.world_size > 1:
                group.broadcast(output.sampled_token_ids, src=0)
        return output

    hooks._sample = sample
