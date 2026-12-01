# SPDX-License-Identifier: Apache-2.0
# Persistent kernel adapted from installed vLLM batch_invariant.py (Apache-2.0).
import torch
import triton
import triton.language as tl


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    tile_id_c = start_pid - NUM_SMS

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(
            tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M
        )
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_cn
            bias = tl.load(bias_ptrs, mask=offs_cn < N, other=0.0).to(tl.float32)
            accumulator += bias
        c = accumulator.to(c_ptr.dtype.element_ty)
        tl.store(c_ptrs, c, mask=c_mask)


@torch.library.custom_op("svg_align::common_linear", mutates_args=())
def common_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    assert x.dtype == weight.dtype and x.dtype in (torch.float16, torch.bfloat16)
    assert weight.ndim == 2 and x.shape[-1] == weight.shape[1]
    a = x.reshape(-1, x.shape[-1])
    b = weight.t()
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=x.device, dtype=x.dtype)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    # Decode has at most 32 rows with eight requests and three MTP proposals.
    # Use more SMs for narrow projections and amortize K-loop overhead.
    # These tiles retain the learner's BF16 dot accumulation order.
    block_m = 16 if M <= 16 else 32 if M <= 32 else 128
    block_n, block_k = 128, 64
    stages = 5 if block_m < 128 and N >= 3840 and K >= 4096 else 3
    if M <= 32 and K >= 1536:
        if N <= 2560:
            block_n, block_k = 32, 256
            stages = 5 if M <= 16 else 3
        elif N <= 3840:
            block_n, block_k = (64 if M <= 16 else 32), 256
            stages = 5 if M <= 16 else 3
        elif N <= 5120:
            block_n = 64
            block_k = 128 if M <= 16 else 256
            stages = 3 if M > 16 and K < 4096 else 5
        elif N <= 8704:
            block_k = 256 if M <= 16 else 128
            stages = 3 if M <= 16 else 5
    grid = (min(sms, triton.cdiv(M, block_m) * triton.cdiv(N, block_n)),)
    matmul_kernel_persistent[grid](
        a,
        b,
        c,
        bias,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=8,
        NUM_SMS=sms,
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        HAS_BIAS=bias is not None,
        num_stages=stages,
        num_warps=4 if block_m < 128 else 8,
    )
    return c.reshape(*x.shape[:-1], N)


@common_linear.register_fake
def fake(x, weight, bias=None):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


TE_COUNTS = {"forward": 0, "fallback": 0}


def install_te():
    import importlib, inspect

    gemm = importlib.import_module("transformer_engine.pytorch.cpp_extensions.gemm")
    original = gemm.general_gemm
    sig = inspect.signature(original)

    def matched(A, B, *args, **kwargs):
        bound = sig.bind(A, B, *args, **kwargs)
        bound.apply_defaults()
        k = bound.arguments
        eligible = (
            not k["grad"]
            and k["layout"] == "TN"
            and A.dtype in (torch.float16, torch.bfloat16)
            and B.dtype == A.dtype
            and k["quantization_params"] is None
            and not k["gelu"]
            and k["gelu_in"] is None
            and k["alpha"] == 1.0
            and k["beta"] in (None, 0.0)
            and not k["accumulate"]
            and k["out"] is None
            and k["ub"] is None
            and k["ub_type"] is None
            and k["extra_output"] is None
            and not k["bulk_overlap"]
            and k["out_dtype"] in (None, A.dtype)
        )
        if not eligible:
            TE_COUNTS["fallback"] += 1
            return original(A, B, *args, **kwargs)
        assert A.ndim == 2 and B.ndim >= 2, (A.shape, B.shape)
        TE_COUNTS["forward"] += 1
        return common_linear(B, A, k["bias"]), None, None, None

    for name in (
        "transformer_engine.pytorch.cpp_extensions.gemm",
        "transformer_engine.pytorch.cpp_extensions",
        "transformer_engine.pytorch.module.linear",
        "transformer_engine.pytorch.module.layernorm_linear",
    ):
        mod = importlib.import_module(name)
        if hasattr(mod, "general_gemm"):
            mod.general_gemm = matched
    return TE_COUNTS


def install_vllm(models):
    from types import MethodType
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    count = 0

    def apply(method, layer, x, bias=None):
        return common_linear(x, layer.weight, bias)

    for model in models:
        for name, module in model.named_modules():
            method = getattr(module, "quant_method", None)
            if (
                isinstance(method, UnquantizedLinearMethod)
                and hasattr(module, "weight")
                and module.weight.ndim == 2
                and module.weight.dtype in (torch.float16, torch.bfloat16)
            ):
                method.apply = MethodType(apply, method)
                count += 1
    return count
