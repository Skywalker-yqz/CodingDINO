# SPDX-License-Identifier: Apache-2.0
"""Shared BF16 decoder attention with prefix-independent 8K KV partitions.

Both runtimes use the pinned inference CuTe kernel. Fixed partitions make a
query's reduction independent of prefill length, paging and concurrent requests.
Vision and the learner's backward retain FA2. The upstream package is copied to
an isolated local cache; neither installed runtime is modified.
"""

import functools
import hashlib
import importlib
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

G_LEARNER_INSTALLED = False
G_ROLLOUT_INSTALLED = False
G_LEARNER_QUERY_CHUNK = 1024


@functools.cache
def _shared_kernel():
    from filelock import FileLock

    packages = Path(os.environ["SVG_INFERENCE_PACKAGES"])
    source = packages / "vllm/vllm_flash_attn/cute"
    files = sorted(source.rglob("*.py"))
    if not files:
        raise FileNotFoundError(source)
    digest = hashlib.sha256(b"svg-fixed8k-attention-v1")
    for path in files:
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    cache_parent = Path(tempfile.gettempdir()) / "svg-aligned-attention"
    cache_parent.mkdir(exist_ok=True)
    cache = cache_parent / digest.hexdigest()[:20]
    namespace = "svg_aligned_fa4"
    with FileLock(str(cache) + ".lock"):
        if not cache.exists():
            with tempfile.TemporaryDirectory(dir=cache_parent) as temporary:
                staged = Path(temporary) / "kernel"
                package = staged / namespace
                shutil.copytree(
                    source,
                    package,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
                for path in package.rglob("*.py"):
                    path.write_text(
                        path.read_text().replace("vllm.vllm_flash_attn.cute", namespace)
                    )
                path = package / "block_info.py"
                text = path.read_text()
                old = (
                    "            num_n_blocks_per_split = (\n"
                    "                Int32(0)\n"
                    "                if n_block_max <= n_block_min\n"
                    "                else (n_block_max - n_block_min + num_splits - 1) // num_splits\n"
                    "            )"
                )
                if text.count(old) != 1:
                    raise RuntimeError("CuTe KV partition implementation changed")
                path.write_text(
                    text.replace(
                        old,
                        "            num_n_blocks_per_split = Int32(8192 // self.tile_n)",
                    )
                )
                path = package / "flash_fwd_sm90.py"
                text = path.read_text()
                old = "num_n_blocks_per_split = cute.ceil_div(n_block_max_full, num_splits)"
                if text.count(old) != 2:
                    raise RuntimeError(
                        "CuTe causal KV partition implementation changed"
                    )
                path.write_text(
                    text.replace(
                        old, "num_n_blocks_per_split = Int32(8192 // self.tile_n)"
                    )
                )
                staged.rename(cache)
    # Append dependencies so the learner retains its own Torch/TE installation.
    for path in (packages, packages / "nvidia_cutlass_dsl/dsl_packages", cache):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    return importlib.import_module(f"{namespace}.interface")._flash_attn_fwd


def shared_forward(
    q, k, v, *, cuq, cuk, maxq, maxk, used=None, pages=None, scale=None, out=None
):
    """Use identical split boundaries and combine order for every query prefix."""
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Aligned decoder requires BF16 Q/K/V")
    if q.shape[-1] != 256 or maxk > 204800:
        raise ValueError("Fixed decoder partitions require head256 and context <=200K")
    result = _shared_kernel()(
        q,
        k,
        v,
        cu_seqlens_q=cuq,
        cu_seqlens_k=cuk,
        seqused_k=used,
        page_table=pages,
        max_seqlen_q=maxq,
        max_seqlen_k=maxk,
        softmax_scale=scale,
        causal=True,
        num_splits=25,
        pack_gqa=True,
        tile_mn=(64, 64),
        return_lse=True,
        out=out,
    )
    return result[0], result[1]


def _validate_options(kwargs):
    window = kwargs.get("window_size") or (
        kwargs.get("window_size_left", -1),
        kwargs.get("window_size_right", -1),
    )
    if (
        tuple(window) not in ((-1, -1), (-1, 0))
        or kwargs.get("softcap", 0) != 0
        or kwargs.get("alibi_slopes") is not None
        or kwargs.get("q_v") is not None
        or kwargs.get("s_aux") is not None
    ):
        raise ValueError("Unsupported aligned decoder attention options")


def learner_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cuq: torch.Tensor,
    cuk: torch.Tensor,
    maxq: int,
    maxk: int,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound singleton SplitKV workspace while retaining every causal prefix.

    CP all-gather supplies one dense query segment and its full KV prefix.
    A query chunk ending at ``end`` sees ``maxk - maxq + end`` keys. Keeping
    that prefix and the same twenty-five fixed 8K partitions preserves both the
    causal positions and reduction order. Native FA2 backward still consumes
    the complete output and LSE tensors.
    """
    if q.shape[0] <= G_LEARNER_QUERY_CHUNK or cuq.numel() != 2 or cuk.numel() != 2:
        return shared_forward(
            q, k, v, cuq=cuq, cuk=cuk, maxq=maxq, maxk=maxk, scale=scale
        )
    if (
        maxq != q.shape[0]
        or maxk != k.shape[0]
        or v.shape[0] != maxk
        or not 0 < maxq <= maxk <= 204800
        or cuq.tolist() != [0, maxq]
        or cuk.tolist() != [0, maxk]
    ):
        raise ValueError("Chunked learner attention requires one complete dense prefix")
    output = torch.empty_like(q)
    lse = torch.empty((q.shape[1], maxq), dtype=torch.float32, device=q.device)
    for start in range(0, maxq, G_LEARNER_QUERY_CHUNK):
        end = min(start + G_LEARNER_QUERY_CHUNK, maxq)
        prefix = maxk - maxq + end
        chunk_cuq = torch.tensor([0, end - start], dtype=torch.int32, device=q.device)
        chunk_cuk = torch.tensor([0, prefix], dtype=torch.int32, device=q.device)
        _, chunk_lse = shared_forward(
            q[start:end],
            k[:prefix],
            v[:prefix],
            cuq=chunk_cuq,
            cuk=chunk_cuk,
            maxq=end - start,
            maxk=prefix,
            scale=scale,
            out=output[start:end],
        )
        lse[:, start:end].copy_(chunk_lse)
    return output, lse


def install_learner() -> None:
    """Share the decoder forward; preserve native TE/FA2 backward and vision."""
    global G_LEARNER_INSTALLED
    if G_LEARNER_INSTALLED:
        return
    _shared_kernel()
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    native: Any = backends._flash_attn_varlen_fwd

    def forward(q, k, v, cuq, cuk, maxq, maxk, **kwargs):
        if not kwargs.get("causal", False) or q.shape[-1] != 256:
            return native(q, k, v, cuq, cuk, maxq, maxk, **kwargs)
        _validate_options(kwargs)
        if (
            kwargs.get("dropout_p", 0) != 0
            or kwargs.get("block_table") is not None
            or kwargs.get("return_softmax", False)
        ):
            raise ValueError("Aligned learner requires dense dropout-free attention")
        out, lse = learner_forward(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cuq=cuq,
            cuk=cuk,
            maxq=maxq,
            maxk=maxk,
            scale=kwargs.get("softmax_scale", q.shape[-1] ** -0.5),
        )
        return (
            out,
            lse,
            torch.empty(0, device=q.device, dtype=q.dtype),
            torch.zeros(2, device=q.device, dtype=torch.int64),
        )

    backends._flash_attn_varlen_fwd = forward
    G_LEARNER_INSTALLED = True
    logging.getLogger(__name__).info(
        "Aligned decoder: fixed 8K KV partitions; FA2 vision/backward"
    )


def install_rollout() -> None:
    """Share the same forward with vLLM's paged KV and CUDA graphs."""
    global G_ROLLOUT_INSTALLED
    if G_ROLLOUT_INSTALLED:
        return
    _shared_kernel()
    import vllm.v1.attention.backends.flash_attn as fa

    native = fa.flash_attn_varlen_func

    def forward(q, k, v, **kwargs):
        if q.shape[-1] != 256 or not kwargs.get("causal", False):
            return native(q, k, v, **kwargs)
        _validate_options(kwargs)
        out, lse = shared_forward(
            q,
            k,
            v,
            cuq=kwargs["cu_seqlens_q"],
            cuk=kwargs.get("cu_seqlens_k"),
            maxq=kwargs["max_seqlen_q"],
            maxk=kwargs["max_seqlen_k"],
            used=kwargs.get("seqused_k"),
            pages=kwargs.get("block_table"),
            scale=kwargs.get("softmax_scale", q.shape[-1] ** -0.5),
            out=kwargs.get("out"),
        )
        return (out, lse) if kwargs.get("return_softmax_lse", False) else out

    fa.flash_attn_varlen_func = forward
    G_ROLLOUT_INSTALLED = True
