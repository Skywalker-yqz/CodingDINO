"""Qualified small-M tile change only; N/K tiles and reduction remain unchanged."""
import img2blender.rl.sdk22.serving.components as components
from img2blender.rl.sdk22.fa3.efficiency_kernels import small_matmul
_original=components.linear_batch_invariant

def linear(x,w):
    if x.numel()//x.shape[-1]<=8:
        return small_matmul(x.reshape(-1,x.shape[-1]),w.t()).reshape(*x.shape[:-1],w.shape[0])
    return _original(x,w)
components.linear_batch_invariant=linear

def audit():
    assert components.linear_batch_invariant is linear
    return dict(enabled=True,max_rows=8,m_tile=16,n_tile=128,k_tile=64,source=__file__)
