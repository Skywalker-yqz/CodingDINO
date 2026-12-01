# SPDX-License-Identifier: Apache-2.0
"""Match CP attention to full-sequence FA2 without changing precision.

Singleton packing is represented as batch-one SBHD to avoid FA2 THD all-gather
reading the wrong physical chunk. Inside all-gather, use the varlen kernel for
both directions: the fixed-length kernel rounds short chunk attention differently.
Native TE communication, causal chunk ordering and gradient reductions are kept.
"""

from contextvars import ContextVar
from functools import wraps
import inspect
from typing import Any

import torch
from torch import Tensor

G_ACTIVE = ContextVar("singleton_cp_varlen", default=False)
G_INSTALLED = False


def install() -> None:
    """Install the aligned singleton CP path before building the learner."""
    global G_INSTALLED
    if G_INSTALLED:
        return
    _install_packed_adapter()
    # These optional training dependencies must not load on rollout workers.
    from transformer_engine.pytorch.attention.dot_product_attention import (
        backends,
        context_parallel,
    )

    original_fwd = backends._flash_attn_fwd
    original_bwd = backends._flash_attn_bwd
    varlen_fwd = backends._flash_attn_varlen_fwd
    varlen_bwd = backends._flash_attn_varlen_bwd
    cls = context_parallel.AttnFuncWithCPAndKVAllGather
    original_cp_fwd, original_cp_bwd = cls.forward, cls.backward
    signature = inspect.signature(original_cp_fwd)

    def layout(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, int, int]:
        assert q.ndim == k.ndim == v.ndim == 4
        assert q.shape[0] == k.shape[0] == v.shape[0] == 1
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        qlen, klen = q.shape[1], k.shape[1]
        cuq = torch.tensor([0, qlen], dtype=torch.int32, device=q.device)
        cuk = torch.tensor([0, klen], dtype=torch.int32, device=q.device)
        return cuq, cuk, qlen, klen

    def forward(q: Tensor, k: Tensor, v: Tensor, *args: Any, **kwargs: Any) -> tuple:
        if not G_ACTIVE.get():
            return original_fwd(q, k, v, *args, **kwargs)
        assert not args and kwargs["dropout_p"] == 0.0
        cuq, cuk, qlen, klen = layout(q, k, v)
        out, lse, softmax, rng = varlen_fwd(
            q.squeeze(0), k.squeeze(0), v.squeeze(0), cuq, cuk, qlen, klen, **kwargs
        )
        return out.unsqueeze(0), lse.unsqueeze(0), softmax, rng

    def backward(
        dout: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        lse: Tensor,
        dq: Tensor,
        dk: Tensor,
        dv: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        if not G_ACTIVE.get():
            return original_bwd(dout, q, k, v, out, lse, dq, dk, dv, *args, **kwargs)
        assert not args and kwargs["dropout_p"] == 0.0
        cuq, cuk, qlen, klen = layout(q, k, v)
        return varlen_bwd(
            dout.squeeze(0),
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            out.squeeze(0),
            lse.squeeze(0).contiguous(),
            dq.squeeze(0),
            dk.squeeze(0),
            dv.squeeze(0),
            cuq,
            cuk,
            qlen,
            klen,
            **kwargs,
        )

    @wraps(original_cp_fwd)
    def cp_forward(*args: Any, **kwargs: Any) -> Tensor:
        bound = signature.bind(*args, **kwargs).arguments
        use = (
            not bound["use_fused_attention"]
            and not bound["use_flash_attn_3"]
            and not bound["fp8"]
        )
        if use:
            assert bound["qkv_format"] == "bshd", bound["qkv_format"]
            assert bound["dropout_p"] == 0.0
        token = G_ACTIVE.set(use)
        try:
            return original_cp_fwd(*args, **kwargs)
        finally:
            G_ACTIVE.reset(token)

    @wraps(original_cp_bwd)
    def cp_backward(ctx: Any, *args: Any) -> tuple:
        use = not ctx.use_fused_attention and not ctx.use_flash_attn_3 and not ctx.fp8
        if use:
            assert ctx.qkv_format == "bshd" and ctx.dropout_p == 0.0
        token = G_ACTIVE.set(use)
        try:
            return original_cp_bwd(ctx, *args)
        finally:
            G_ACTIVE.reset(token)

    backends._flash_attn_fwd, backends._flash_attn_bwd = forward, backward
    cls.forward, cls.backward = staticmethod(cp_forward), staticmethod(cp_backward)
    G_INSTALLED = True


def _install_packed_adapter() -> None:
    # Megatron is optional outside the learner process.
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.transformer.enums import AttnMaskType

    original = TEDotProductAttention._forward

    def forward(
        self: Any,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        attn_mask_type: Any,
        attention_bias: Tensor | None = None,
        packed_seq_params: Any = None,
        num_splits: int | None = None,
        bf16_backward: bool | None = None,
    ) -> Tensor:
        packed = packed_seq_params
        if (
            packed is None
            or self.config.context_parallel_size == 1
            or self.cp_comm_type != "all_gather"
        ):
            return original(
                self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed,
                num_splits=num_splits,
                bf16_backward=bf16_backward,
            )
        assert packed.qkv_format == "thd" and self.qkv_format == "sbhd"
        assert attention_mask is None and attention_bias is None
        assert attn_mask_type in (AttnMaskType.causal, AttnMaskType.padding_causal)
        assert query.ndim == key.ndim == value.ndim == 3
        cp_size = self.cp_group.size()
        for cu, padded, tensor in [
            (packed.cu_seqlens_q, packed.cu_seqlens_q_padded, query),
            (packed.cu_seqlens_kv, packed.cu_seqlens_kv_padded, key),
        ]:
            assert cu.numel() == padded.numel() == 2, "Singleton packing required"
            assert int(cu[0]) == int(padded[0]) == 0
            assert 0 < int(cu[-1]) <= int(padded[-1]) == tensor.shape[0] * cp_size
        assert query.shape[0] == key.shape[0] == value.shape[0]
        # One causal segment: back padding cannot affect any real token.
        # Preserve the existing per-rank front/back chunks, merely add batch=1.
        out = original(
            self,
            query.unsqueeze(1),
            key.unsqueeze(1),
            value.unsqueeze(1),
            None,
            AttnMaskType.causal,
            attention_bias=None,
            packed_seq_params=None,
            num_splits=num_splits,
            bf16_backward=bf16_backward,
        )
        return out.reshape(query.shape[0], -1)

    TEDotProductAttention._forward = forward
