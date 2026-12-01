# SPDX-License-Identifier: Apache-2.0
"""Keep accepted GDN cache slots when a decode step has no draft tokens."""

import __future__

import ast
import inspect
import textwrap
from collections.abc import Callable
from functools import wraps
from typing import Any

from nemo_rl.models.generation.vllm.mrope_slot_fix import _implementation_hash

G_BUILDER_SHA256 = "d3b4ec5d7f7562ccd336493cfd7a1d7f24f46afd2876d89bbdc8d9c24bc72e94"
G_RUNNER_SHA256 = "a48f6941056ff18fa9f7d4fd29a9a68f856f2de7aeeffa9b807353289fdc91cc"
G_ENABLED = False


class _KeepAcceptedSlots(ast.NodeTransformer):
    def __init__(self) -> None:
        self.replacements = 0

    def visit_If(self, node: ast.If) -> ast.If:
        expected = ast.parse(
            "num_spec_decodes == 0 or "
            "num_decode_draft_tokens_cpu[spec_sequence_masks_cpu].sum().item() == 0",
            mode="eval",
        ).body
        if ast.dump(node.test) == ast.dump(expected):
            node.test = ast.parse("num_spec_decodes == 0", mode="eval").body
            self.replacements += 1
        self.generic_visit(node)
        return node


def _retain_zero_draft_slots(native: Callable, expected_hash: str) -> Callable:
    """Retain the native multi-slot path even for a one-token query."""
    if _implementation_hash(native) != expected_hash:
        raise RuntimeError("Unsupported GDN attention metadata implementation")
    tree = ast.parse(textwrap.dedent(inspect.getsource(native)))
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef) or function.decorator_list:
        raise RuntimeError("Expected an undecorated GDN metadata builder")
    transform = _KeepAcceptedSlots()
    tree = transform.visit(tree)
    if transform.replacements != 1:
        raise RuntimeError("Expected exactly one zero-draft GDN fallback")
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    code = compile(
        tree,
        native.__code__.co_filename,
        "exec",
        flags=native.__code__.co_flags & __future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(code, native.__globals__, namespace)
    return wraps(native)(namespace[native.__name__])


def _with_accepted_slots(native: Callable) -> Callable:
    @wraps(native)
    def build_metadata(runner: Any, *args: Any, **kwargs: Any) -> Any:
        counts = kwargs.get("num_scheduled_tokens")
        if runner.speculative_config is not None and counts is not None:
            use_spec_decode = kwargs.get("use_spec_decode", False)
            if use_spec_decode and all(count != 1 for count in counts.values()):
                return native(runner, *args, **kwargs)
            # A one-token decode may follow a four-token acceptance. The
            # sampler needs no drafts, but GDN still needs the accepted slot.
            drafts = runner.num_decode_draft_tokens
            if not use_spec_decode:
                drafts.np.fill(-1)
            changed = False
            for index, request in enumerate(runner.input_batch.req_ids):
                if counts[request] != 1:
                    continue
                if use_spec_decode and (
                    drafts.np[index] >= 0
                    or runner.input_batch.num_computed_tokens_cpu[index]
                    < runner.input_batch.num_prompt_tokens[index]
                ):
                    continue
                drafts.np[index] = 0
                changed = True
            if not use_spec_decode or changed:
                drafts.copy_to_gpu()
                kwargs = dict(kwargs, use_spec_decode=True)
        return native(runner, *args, **kwargs)

    return build_metadata


def enable_gdn_transition_fix() -> None:
    """Install before graph capture; leave sampling and model arithmetic intact."""
    global G_ENABLED
    if G_ENABLED:
        return
    # vLLM and its GPU dependencies are optional outside inference workers.
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    runner = GPUModelRunner._build_attention_metadata
    if _implementation_hash(runner) != G_RUNNER_SHA256:
        raise RuntimeError("Unsupported GDN runner metadata implementation")
    builder = _retain_zero_draft_slots(
        GDNAttentionMetadataBuilder.build, G_BUILDER_SHA256
    )
    GDNAttentionMetadataBuilder.build = builder
    GPUModelRunner._build_attention_metadata = _with_accepted_slots(runner)
    G_ENABLED = True
