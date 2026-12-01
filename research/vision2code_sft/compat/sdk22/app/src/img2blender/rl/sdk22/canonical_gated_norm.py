"""Shared numerical boundary for GDN gated RMS norm; BF16 interface, FP32 math.

Isolated candidate. No installation at import. No output/weight cache.
Fixed per-row reduction and disabled FMA prevent surrounding compiler changes.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _forward(X,G,W,Y, EPS:tl.constexpr, ZERO:tl.constexpr,H:tl.constexpr):
 row=tl.program_id(0);j=tl.arange(0,H)
 x=tl.load(X+row*H+j).to(tl.float32);g=tl.load(G+row*H+j).to(tl.float32)
 ww=tl.load(W+j)
 if ZERO: ww=(ww.to(tl.float32)+1.0).to(ww.dtype)
 w=ww.to(tl.float32)
 inv=tl.rsqrt(tl.sum(x*x,0)/H+EPS)
 z=g*(1.0/(1.0+tl.exp(-g)))
 y=((x*inv)*w)*z
 tl.store(Y+row*H+j,y)

@torch.library.custom_op('gdn_canonical_v1::norm',mutates_args=())
def gated_norm(x:torch.Tensor,gate:torch.Tensor,weight:torch.Tensor,eps:float,zero:bool)->torch.Tensor:
 assert x.shape==gate.shape and x.shape[-1]==weight.numel()==128
 assert x.dtype==gate.dtype==weight.dtype==torch.bfloat16
 xx=x.contiguous();gg=gate.contiguous();ww=weight.contiguous();out=torch.empty_like(xx)
 _forward[(xx.numel()//128,)](xx,gg,ww,out,eps,zero,128,num_warps=4,enable_fp_fusion=False)
 return out

@gated_norm.register_fake
def _fake(x,gate,weight,eps,zero):return torch.empty_like(x.contiguous())

def _setup(ctx,inputs,output):
 x,g,w,eps,zero=inputs;ctx.save_for_backward(x,g,w);ctx.eps=eps;ctx.zero=zero

@triton.jit
def _backward_rows(X,G,W,DY,DX,DG,DW,N:tl.constexpr,EPS:tl.constexpr,ZERO:tl.constexpr,H:tl.constexpr,R:tl.constexpr):
 rows=tl.program_id(0)*R+tl.arange(0,R);cols=tl.arange(0,H)
 offsets=rows[:,None]*H+cols[None,:];mask=rows[:,None]<N
 x=tl.load(X+offsets,mask,0).to(tl.float32);g=tl.load(G+offsets,mask,0).to(tl.float32);dy=tl.load(DY+offsets,mask,0).to(tl.float32)
 ww=tl.load(W+cols)
 if ZERO:ww=(ww.to(tl.float32)+1.).to(ww.dtype)
 w=ww.to(tl.float32);var=tl.sum(x*x,1)/H+EPS;inv=tl.rsqrt(var)
 sig=1./(1.+tl.exp(-g));z=g*sig;dn=dy*z*w[None,:]
 coeff=(tl.sum(dn*x,1)/H)/var
 dx=(dn-x*coeff[:,None])*inv[:,None]
 dg=dy*x*inv[:,None]*w[None,:]*(sig+g*sig*(1.-sig))
 partial=tl.sum(dy*x*inv[:,None]*z,0)
 tl.store(DX+offsets,dx,mask);tl.store(DG+offsets,dg,mask)
 tl.store(DW+tl.program_id(0)*H+cols,partial)

def _backward(ctx,grad):
 x,g,w=ctx.saved_tensors
 xx=x.contiguous();gg=g.contiguous();ww=w.contiguous();dy=grad.contiguous()
 rows=xx.numel()//128;group=8
 dx=torch.empty_like(xx);dg=torch.empty_like(gg)
 partial=torch.empty((triton.cdiv(rows,group),128),device=x.device,dtype=torch.float32)
 _backward_rows[(triton.cdiv(rows,group),)](xx,gg,ww,dy,dx,dg,partial,rows,ctx.eps,ctx.zero,128,group,num_warps=4,enable_fp_fusion=False)
 dw=partial.sum(0).to(w.dtype)
 return dx,dg,dw,None,None

gated_norm.register_autograd(_backward,setup_context=_setup)

def install_native(model):
 import types
 from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
 count=0
 def forward(self,x,gate):return gated_norm(x,gate,self.out_norm.weight,float(self.out_norm.eps),bool(self.out_norm.zero_centered_gamma))
 for module in model.modules():
  if isinstance(module,GatedDeltaNet):module._apply_gated_norm=types.MethodType(forward,module);count+=1
 assert count;return {'canonical_gated_norm':count}

def install_rollout():
 from vllm.model_executor.layers.layernorm import RMSNormGated
 def forward(self,x,z=None):
  assert z is not None and self.norm_before_gate and self.group_size is None and self.activation in ('silu','swish')
  return gated_norm(x,z,self.weight,float(self.eps),False)
 RMSNormGated.forward_native=forward;RMSNormGated.forward_cuda=forward
