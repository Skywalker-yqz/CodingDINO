# SPDX-License-Identifier: Apache-2.0
"""Use the learner's fused FLA prefill with vLLM's V-first cache contract."""

import hashlib
import os
import sys
from functools import cache
from pathlib import Path

# Qualified fla-core 0.5.2 implementation; its private forward API is intentional.
CHUNK_SHA256 = "fd4e01dc22a8c139c2a6eb61e47ae472a50322e4b4fff006cc5039a4602b310e"


@cache
def load_fla():
    packages = Path(os.environ["SVG_LEARNER_PACKAGES"])
    path = packages / "fla/ops/gated_delta_rule/chunk.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHUNK_SHA256:
        raise RuntimeError("Learner FLA differs from the qualified implementation")
    # Append, never prepend: preserve inference Torch/Triton and native libraries.
    if str(packages) not in sys.path:
        sys.path.append(str(packages))
    import fla.ops.gated_delta_rule.chunk as chunk
    from fla.modules.l2norm import l2norm_fwd
    from fla.ops.utils import prepare_chunk_indices

    if Path(chunk.__file__).resolve() != path.resolve():
        raise RuntimeError("Rollout imported a different FLA from the learner")
    return chunk, l2norm_fwd, prepare_chunk_indices


def aligned_chunk(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_offsets=None,
    use_qk_l2norm_in_kernel=False,
    core_attn_out=None,
):
    chunk, l2norm, prepare_indices = load_fla()
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm(q.contiguous())
        k, _ = l2norm(k.contiguous())
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_indices(cu_seqlens, 64)
    result = chunk.chunk_gated_delta_rule_fwd(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=q.shape[-1] ** -0.5 if scale is None else scale,
        initial_state=None if initial_state is None else initial_state.contiguous(),
        output_final_state=output_final_state,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=64,
    )
    out, state = result[1].to(q.dtype), result[3]
    if core_attn_out is not None:
        if core_attn_out.numel() != out.numel() or core_attn_out.dtype != out.dtype:
            raise ValueError("FLA output buffer has incompatible size or dtype")
        view = core_attn_out.view_as(out)
        view.copy_(out)
        out = view
    return out, state


def install_aligned_fla():
    load_fla()
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn

    gdn.fla_chunk_gated_delta_rule = aligned_chunk
