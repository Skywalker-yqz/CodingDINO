from vision2code_agentic_rl.numerics.te_norm import tex, TE_DType
import torch, triton
import triton.language as tl


@triton.jit
def residual_sum_kernel(X, R, Y, S, D: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    m = j < D
    a = tl.load(X + row * D + j, m, 0).to(tl.float32)
    r = tl.load(R + row * D + j, m, 0).to(tl.float32)
    u = a + r
    tl.store(S + row * D + j, u, m)
    tl.store(Y + row * D + j, u.to(Y.dtype.element_ty), m)


@torch.library.custom_op("svg_align::rounded_residual_norm", mutates_args=())
def rounded_residual_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous() and residual.is_contiguous() and x.shape == residual.shape
    y = torch.empty_like(x)
    r = torch.empty_like(x, dtype=torch.float32)
    d = x.shape[-1]
    residual_sum_kernel[(x.numel() // d,)](
        x,
        residual,
        y,
        r,
        d,
        triton.next_power_of_2(d),
        enable_fp_fusion=False,
    )
    y = tex.rmsnorm_fwd(y, weight, eps, None, None, TE_DType[x.dtype], 0, True)[0]
    return y, r


@rounded_residual_norm.register_fake
def fake(x, residual, weight, eps):
    return torch.empty_like(x), torch.empty_like(residual, dtype=torch.float32)


@torch.library.custom_op("svg_align::te_rms", mutates_args=())
def te_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    y, _, _ = tex.rmsnorm_fwd(
        x.contiguous().reshape(-1, shape[-1]).to(w.dtype),
        w,
        eps,
        None,
        None,
        TE_DType[w.dtype],
        0,
        True,
    )
    return y.reshape(shape)


@te_rms.register_fake
def fake_te_rms(x, w, eps):
    return torch.empty_like(x, dtype=w.dtype)


def forward(layer, x, residual=None):

    if residual is None:
        return te_rms(x, layer.weight, layer.variance_epsilon)
    return rounded_residual_norm(x, residual, layer.weight, layer.variance_epsilon)
