"""Opaque BF16 product materialization for the actual compiled MRoPE path."""
import torch
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding,apply_interleaved_rope
@torch.library.custom_op("blender_align::rounded_rope_rotation",mutates_args=())
def rounded_rotation(x:torch.Tensor,cos:torch.Tensor,sin:torch.Tensor)->torch.Tensor:
 assert x.dtype==torch.bfloat16
 c=torch.cat((cos,cos),dim=-1).unsqueeze(-2).to(x.dtype)
 s=torch.cat((sin,sin),dim=-1).unsqueeze(-2).to(x.dtype)
 half=x.shape[-1]//2
 rotated=torch.cat((-x[...,half:],x[...,:half]),dim=-1)
 # Opaque dispatch keeps the two BF16 intermediate products materialized.
 left=x*c
 right=rotated*s
 return left+right
@rounded_rotation.register_fake
def _(x,cos,sin):return torch.empty_like(x)
def rounded_forward(
    self,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """PyTorch-native implementation equivalent to forward().

    Args:
        positions:
            [num_tokens,] (text only) or
            [3, num_tokens] (T/H/W positions with multimodal inputs)
        query: [num_tokens, num_heads * head_size]
        key: [num_tokens, num_kv_heads * head_size]
    """
    assert positions.ndim == 1 or positions.ndim == 2
    assert key is not None

    cos_sin_cache = self._match_cos_sin_cache_dtype(query)
    num_tokens = positions.shape[-1]
    cos_sin = cos_sin_cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        assert self.mrope_section
        if self.mrope_interleaved:
            cos = apply_interleaved_rope(cos, self.mrope_section)
            sin = apply_interleaved_rope(sin, self.mrope_section)
        else:
            cos = torch.cat(
                [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
                dim=-1,
            )
            sin = torch.cat(
                [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
                dim=-1,
            )

    query_shape = query.shape
    query = query.view(num_tokens, -1, self.head_size)
    query_rot = query[..., : self.rotary_dim]
    query_pass = query[..., self.rotary_dim :]
    query_rot = rounded_rotation(
        query_rot,
        cos,
        sin,
    )
    query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)

    key_shape = key.shape
    key = key.view(num_tokens, -1, self.head_size)
    key_rot = key[..., : self.rotary_dim]
    key_pass = key[..., self.rotary_dim :]
    key_rot = rounded_rotation(
        key_rot,
        cos,
        sin,
    )
    key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
    return query, key

MRotaryEmbedding.forward_native=rounded_forward
MRotaryEmbedding.forward_cuda=rounded_forward
