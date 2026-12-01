import torch, ast, inspect, textwrap
from types import MethodType


@torch.library.custom_op("svg_align::vision_rounded_add", mutates_args=())
def rounded_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.dtype == y.dtype
    return torch.add(x, y)


@rounded_add.register_fake
def fake(x, y):
    return torch.empty_like(x)


def install_block_forward():
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionBlock

    fn = Qwen3_VisionBlock.forward

    class ReplaceAdd(ast.NodeTransformer):
        def visit_BinOp(self, node):
            self.generic_visit(node)
            return (
                ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="rounded_add", ctx=ast.Load()),
                        args=[node.left, node.right],
                        keywords=[],
                    ),
                    node,
                )
                if isinstance(node.op, ast.Add)
                else node
            )

    tree = ReplaceAdd().visit(ast.parse(textwrap.dedent(inspect.getsource(fn))))
    ast.fix_missing_locations(tree)
    ns = dict(fn.__globals__, rounded_add=rounded_add)
    exec(compile(tree, "<vision_rounded_residual>", "exec"), ns)
    Qwen3_VisionBlock.forward = ns["forward"]


def row_forward(layer, x):
    from vllm.distributed import tensor_model_parallel_all_reduce

    assert layer.input_is_parallel and not layer.skip_bias_add
    out = layer.quant_method.apply(layer, x, None)
    if layer.reduce_results and layer.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out)
    if layer.bias is not None:
        out = rounded_add(out, layer.bias)
    return (out, None) if layer.return_bias else out


def col_forward(layer, x):
    assert not layer.gather_output and not layer.skip_bias_add
    out = layer.quant_method.apply(layer, x, None)
    if layer.bias is not None:
        out = rounded_add(out, layer.bias)
    return (out, None) if layer.return_bias else out


def align_linears(visual):
    from vllm.model_executor.layers.linear import (
        RowParallelLinear,
        ColumnParallelLinear,
    )

    count = 0
    for name, module in visual.named_modules():
        if isinstance(module, RowParallelLinear) and module.bias is not None:
            module.forward = MethodType(row_forward, module)
            count += 1
        elif (
            name.startswith("blocks.")
            and name.endswith("mlp.linear_fc1")
            and isinstance(module, ColumnParallelLinear)
        ):
            module.forward = MethodType(col_forward, module)
            count += 1
    return count
