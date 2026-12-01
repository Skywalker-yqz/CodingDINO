# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Report model logprobs before tool grammar masking, preserving native sampling."""

import __future__
import ast
from collections.abc import Callable
from functools import wraps
import inspect
import textwrap
from typing import Any

import torch

from nemo_rl.models.generation.vllm.mrope_slot_fix import _implementation_hash

G_SAMPLE_TOKENS_SHA256 = "2d616ab20884b52757fa77c1d8bb13fdb414c04092e9d510f8c904dafbcce53b"
G_SAMPLE_SHA256 = "795c3212cade60acf8056fffcaf0344821f533867b6f547e56eb8c5c0ff46d90"
G_ENABLED = False


def _preserve_before_grammar(native: Callable, expected_hash: str) -> Callable:
    """Pass an explicit raw snapshot across the pinned runner's grammar boundary."""
    if _implementation_hash(native) != expected_hash:
        raise RuntimeError("Unsupported vLLM grammar sampling implementation")
    native = inspect.unwrap(native)
    tree = ast.parse(textwrap.dedent(inspect.getsource(native)))
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef):
        raise RuntimeError("Expected a native runner method")
    function.decorator_list = []
    test = ast.dump(ast.parse("grammar_output is not None", mode="eval").body)
    boundaries = [
        i for i, node in enumerate(function.body)
        if isinstance(node, ast.If) and ast.dump(node.test) == test
    ]
    calls = [
        node for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self" and node.func.attr == "_sample"
    ]
    if len(boundaries) != 1 or len(calls) != 1 or calls[0].keywords:
        raise RuntimeError("Expected one native grammar boundary and sampler call")
    snapshot = ast.parse(
        "unmasked_logits = (logits.clone() if grammar_output is not None "
        "and logits is not None "
        "and self.input_batch.sampling_metadata.max_num_logprobs is not None "
        "and self.sampler.logprobs_mode in ('raw_logprobs', 'raw_logits') else None)"
    ).body[0]
    function.body.insert(boundaries[0], snapshot)
    calls[0].keywords.append(ast.keyword(
        arg="unmasked_logits", value=ast.Name(id="unmasked_logits", ctx=ast.Load())
    ))
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    exec(compile(
        tree, native.__code__.co_filename, "exec",
        flags=native.__code__.co_flags & __future__.annotations.compiler_flag,
        dont_inherit=True,
    ), native.__globals__, namespace)
    return wraps(native)(namespace[native.__name__])


def _with_model_logprobs(native: Callable) -> Callable:
    @wraps(native)
    def sample(
        runner: Any, logits: torch.Tensor | None, spec_decode_metadata: Any,
        *, unmasked_logits: torch.Tensor | None = None,
    ) -> Any:
        # Run the native constrained sampler exactly once. Its token selection,
        # rejection sampling, RNG and cache updates remain authoritative.
        output = native(runner, logits, spec_decode_metadata)
        if unmasked_logits is None:
            return output
        metadata = runner.input_batch.sampling_metadata
        count = metadata.max_num_logprobs
        if count is None:
            raise RuntimeError("Raw grammar snapshot has no requested logprobs")
        if spec_decode_metadata is not None:
            # Reuse vLLM's exact accepted/rejected/bonus slot mapping, including
            # placeholders. Only its logprob source changes to pre-grammar logits.
            output.logprobs_tensors = runner.rejection_sampler._get_logprobs_tensors(
                count, spec_decode_metadata, unmasked_logits,
                unmasked_logits[spec_decode_metadata.target_logits_indices].float(),
                unmasked_logits[spec_decode_metadata.bonus_logits_indices].float(),
                output.sampled_token_ids,
            )
        else:
            values = unmasked_logits.float()
            if runner.sampler.logprobs_mode == "raw_logprobs":
                values = runner.sampler.compute_logprobs(values)
            tokens = output.sampled_token_ids.flatten().long()
            if metadata.logprob_token_ids:
                output.logprobs_tensors = runner.sampler.gather_specific_token_logprobs(
                    values, metadata.logprob_token_ids, tokens
                )
            elif count == -1:
                output.logprobs_tensors = output.logprobs_tensors._replace(logprobs=values)
            else:
                output.logprobs_tensors = runner.sampler.gather_logprobs(values, count, tokens)
        return output

    return sample


def install_raw_grammar_logprobs() -> None:
    """Install in the aligned inference worker before sampling or graph capture."""
    global G_ENABLED
    if G_ENABLED:
        return
    # vLLM is optional outside inference workers and CPU regression tests.
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    actual_hash = _implementation_hash(GPUModelRunner._sample)
    if actual_hash != G_SAMPLE_SHA256:
        raise RuntimeError(f"Unsupported vLLM native sampler implementation: {actual_hash}")
    boundary = _preserve_before_grammar(
        GPUModelRunner.sample_tokens, G_SAMPLE_TOKENS_SHA256
    )
    GPUModelRunner._sample = _with_model_logprobs(GPUModelRunner._sample)
    GPUModelRunner.sample_tokens = torch.inference_mode()(boundary)
    G_ENABLED = True
