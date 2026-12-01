import torch, triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from vision2code_agentic_rl.numerics.te_norm import tex, TE_DType


@triton.jit
def gate_kernel(NORM, GATE, OUT, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < N
    x = tl.load(NORM + i, m, 0).to(tl.float32)
    g = tl.load(GATE + i, m, 0).to(tl.float32)
    y = x * (g / (1.0 + libdevice.exp(-g)))
    tl.store(OUT + i, y, m)


@torch.library.custom_op("svg_align::exact_gdn_norm", mutates_args=())
def exact_gdn(
    x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float
) -> torch.Tensor:
    shape = x.shape
    d = shape[-1]
    x = x.contiguous().reshape(-1, d)
    z = z.contiguous()
    y, _, _ = tex.rmsnorm_fwd(x, w, eps, None, None, TE_DType[x.dtype], 0, True)
    out = torch.empty_like(x)
    gate_kernel[(triton.cdiv(x.numel(), 1024),)](
        y, z, out, x.numel(), 1024, num_warps=4
    )
    return out.reshape(shape)


@exact_gdn.register_fake
def fake(x, z, w, eps):
    return torch.empty_like(x)


def forward(layer, x, z):
    return exact_gdn(x, z, layer.weight, layer.eps)
