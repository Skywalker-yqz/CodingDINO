import torch, os, sys

sys.path.append(os.environ["SVG_LEARNER_PACKAGES"])
from transformer_engine.pytorch import cpp_extensions as tex
from transformer_engine.pytorch.constants import TE_DType


@torch.library.custom_op("svg_align::vision_te_norm", mutates_args=())
def norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    x = x.contiguous().view(-1, shape[-1])
    y, _, _ = tex.layernorm_fwd(x, w, b, eps, None, None, TE_DType[x.dtype], 0, False)
    return y.reshape(shape)


@norm.register_fake
def fake_norm(x, w, b, eps):
    return torch.empty_like(x)


@torch.library.custom_op("svg_align::native_gelu", mutates_args=())
def gelu(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x, approximate="tanh")


@gelu.register_fake
def fake_gelu(x):
    return torch.empty_like(x)


def install(visual):
    from types import MethodType

    def forward(layer, x):
        return norm(x, layer.weight, layer.bias, layer.eps)

    count = 0
    for name, module in visual.named_modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.forward = MethodType(forward, module)
            count += 1

    # act_fn is registered nn.Module on merger, use a tiny module wrapper.
    class Gelu(torch.nn.Module):
        def forward(self, x):
            return gelu(x)

    for block in visual.blocks:
        block.mlp.act_fn = Gelu()
    visual.merger.act_fn = Gelu()
    for merger in visual.deepstack_merger_list:
        merger.act_fn = Gelu()
    return count
