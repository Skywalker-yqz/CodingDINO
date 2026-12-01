# SPDX-License-Identifier: Apache-2.0
"""Separate absolute draft KV indices from multimodal rotary coordinates.

The installed V1 proposer uses the compressed M-RoPE temporal coordinate to
address KV blocks. See https://github.com/vllm-project/vllm/issues/54498.
This process-local compatibility plugin leaves the shared runtime untouched.
"""

import ast
import hashlib
import inspect
import logging
import textwrap
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

G_NATIVE_UPDATE_SHA256 = (
    "33ba5ca6d5aaf0d5680bb19a8961f43632d91929aea6b109cd4b65c1123b76c6"
)
G_ENABLED = False


def _implementation_hash(implementation: Callable[..., object]) -> str:
    """Hash executable syntax without docstring indentation from inspect."""
    node = ast.parse(textwrap.dedent(inspect.getsource(implementation))).body[0]
    if not isinstance(node, ast.FunctionDef):
        raise RuntimeError("Expected a plain vLLM proposer method")
    if ast.get_docstring(node) is not None:
        node.body.pop(0)
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def _patch_proposer(
    proposer_class: type["SpecDecodeBaseProposer"],
    update_kernel: Callable[..., None],
) -> None:
    """Patch only the audited native implementation, before graph capture."""
    # Torch is optional outside inference workers and this compatibility path.
    import torch

    # vLLM imports are excluded from static analysis in this repository; this
    # narrow dynamic boundary patches the runtime-audited foreign class.
    proposer_hooks = cast(Any, proposer_class)
    original_init = proposer_hooks.__init__
    original_update = proposer_hooks._update_positions_dependent_metadata
    source_hash = _implementation_hash(original_update)
    if source_hash != G_NATIVE_UPDATE_SHA256:
        raise RuntimeError(
            "Unsupported vLLM draft metadata implementation; "
            f"review the M-RoPE KV compatibility fix (AST SHA256={source_hash})"
        )

    @wraps(original_init)
    def initialize(
        self: "SpecDecodeBaseProposer",
        vllm_config: "VllmConfig",
        device: "torch.device",
        pass_hidden_states_to_model: bool,
        runner: object | None = None,
    ) -> None:
        original_init(self, vllm_config, device, pass_hidden_states_to_model, runner)
        if self.uses_mrope:
            # The native M-RoPE branch does not allocate this ordinary RoPE
            # buffer. Use it as persistent absolute-position scratch instead.
            self.positions = torch.zeros(
                self.max_positions, dtype=torch.int64, device=device
            )

    def update(
        self: "SpecDecodeBaseProposer",
        positions: "torch.Tensor",
        common_attn_metadata: "CommonAttentionMetadata",
        batch_size: int,
        input_batch_size: int,
        block_size: int,
    ) -> "torch.Tensor":
        if not self.uses_mrope:
            return original_update(
                self,
                positions,
                common_attn_metadata,
                batch_size,
                input_batch_size,
                block_size,
            )

        # GPU sequence lengths count actual tokens, including every image
        # patch. Rotary coordinates deliberately compress those same patches.
        absolute_positions = self.positions[:batch_size]
        torch.sub(common_attn_metadata.seq_lens[:batch_size], 1, out=absolute_positions)
        update_kernel(
            positions_1d=absolute_positions,
            block_table_tensor=common_attn_metadata.block_table_tensor,
            seq_lens=common_attn_metadata.seq_lens,
            block_size=block_size,
            max_model_len=self.max_model_len,
            out_clamped_positions=absolute_positions,
            out_slot_mapping=self._slot_mapping_buffer[:input_batch_size],
            input_batch_size=input_batch_size,
        )
        common_attn_metadata.slot_mapping = self._slot_mapping_buffer[:batch_size]
        rotary_positions = self.mrope_positions[:, :batch_size]
        torch.add(positions, 1, out=rotary_positions)
        rotary_positions.masked_fill_(rotary_positions >= self.max_model_len, 0)

        # Preserve the native metadata progression and optional CPU mirrors.
        common_attn_metadata.max_seq_len = min(
            common_attn_metadata.max_seq_len + 1, self.max_model_len
        )
        if common_attn_metadata._seq_lens_cpu is not None:
            common_attn_metadata._seq_lens_cpu += 1
        if common_attn_metadata._num_computed_tokens_cpu is not None:
            common_attn_metadata._num_computed_tokens_cpu += 1
        if common_attn_metadata.seq_lens_cpu_upper_bound is not None:
            common_attn_metadata.seq_lens_cpu_upper_bound += 1
        return rotary_positions

    proposer_hooks.__init__ = initialize
    proposer_hooks._update_positions_dependent_metadata = update


def enable_mrope_slot_fix() -> None:
    """Enable the compatibility hook in an API, engine, or spawned GPU worker."""
    global G_ENABLED
    if G_ENABLED:
        return
    # vLLM is optional; import only in processes that actually enable the hook.
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    from vllm.v1.spec_decode.utils import eagle_step_update_slot_mapping_and_metadata

    _patch_proposer(SpecDecodeBaseProposer, eagle_step_update_slot_mapping_and_metadata)
    G_ENABLED = True
    logging.getLogger(__name__).info(
        "Enabled M-RoPE draft KV fix: slots use absolute GPU sequence lengths"
    )
