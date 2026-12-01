import torch
import triton
import triton.language as tl

_TABLES = {}


@triton.jit
def matched_kernel(
    W, I, C, O, N: tl.constexpr, D: tl.constexpr, B: tl.constexpr, ROUND: tl.constexpr
):
    p = tl.program_id(0)
    d = tl.arange(0, B)
    m = d < D
    i0 = tl.load(I + p)
    i1 = tl.load(I + N + p)
    i2 = tl.load(I + 2 * N + p)
    i3 = tl.load(I + 3 * N + p)
    c0 = tl.load(C + p).to(tl.float32)
    c1 = tl.load(C + N + p).to(tl.float32)
    c2 = tl.load(C + 2 * N + p).to(tl.float32)
    c3 = tl.load(C + 3 * N + p).to(tl.float32)
    a = tl.load(W + i0 * D + d, m, 0).to(tl.float32) * c0
    b = tl.load(W + i1 * D + d, m, 0).to(tl.float32) * c1
    c = tl.load(W + i2 * D + d, m, 0).to(tl.float32) * c2
    e = tl.load(W + i3 * D + d, m, 0).to(tl.float32) * c3
    if ROUND:
        a = a.to(W.dtype.element_ty).to(tl.float32)
        b = b.to(W.dtype.element_ty).to(tl.float32)
        c = c.to(W.dtype.element_ty).to(tl.float32)
        e = e.to(W.dtype.element_ty).to(tl.float32)
        v = (a + b).to(W.dtype.element_ty).to(tl.float32)
        v = (v + c).to(W.dtype.element_ty).to(tl.float32)
        v = (v + e).to(W.dtype.element_ty)
    else:
        v = a + b + c + e
    tl.store(O + p * D + d, v, m)


def tables(weight, h, w, g, m):
    key = (str(weight.device), h, w, g, m)
    if key not in _TABLES:
        hs = torch.linspace(0, g - 1, h)
        ws = torch.linspace(0, g - 1, w)
        hf = hs.int()
        wf = ws.int()
        hc = (hf + 1).clip(max=g - 1)
        wc = (wf + 1).clip(max=g - 1)
        dh = hs - hf
        dw = ws - wf
        indices = torch.stack(
            [
                (hf[:, None] * g + wf[None, :]).flatten(),
                (hf[:, None] * g + wc[None, :]).flatten(),
                (hc[:, None] * g + wf[None, :]).flatten(),
                (hc[:, None] * g + wc[None, :]).flatten(),
            ]
        )
        coef = torch.stack(
            [
                ((1 - dh)[:, None] * (1 - dw)[None, :]).flatten(),
                ((1 - dh)[:, None] * dw[None, :]).flatten(),
                (dh[:, None] * (1 - dw)[None, :]).flatten(),
                (dh[:, None] * dw[None, :]).flatten(),
            ]
        ).to(weight.dtype)
        order = (
            torch.arange(h * w)
            .reshape(h // m, m, w // m, m)
            .permute(0, 2, 1, 3)
            .flatten()
        )
        _TABLES[key] = (
            indices[:, order].contiguous().to(weight.device),
            coef[:, order].contiguous().to(weight.device),
        )
    return _TABLES[key]


def interpolate(weight, t, h, w, g, m, dtype, round_intermediates=True):
    assert dtype == weight.dtype and dtype in (torch.bfloat16, torch.float16) and t == 1
    indices, coef = tables(weight, h, w, g, m)
    out = torch.empty((h * w, weight.shape[1]), device=weight.device, dtype=dtype)
    matched_kernel[(h * w,)](
        weight,
        indices,
        coef,
        out,
        h * w,
        weight.shape[1],
        triton.next_power_of_2(weight.shape[1]),
        round_intermediates,
        enable_fp_fusion=False,
    )
    return out
