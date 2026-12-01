# SPDX-License-Identifier: Apache-2.0
"""Keep FLA precision and reduction tiles identical across execution shapes."""

import importlib
import inspect
import os
import textwrap


_FORWARD_CONFIGS = (
    (
        "gated_delta_rule.chunk_fwd",
        "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
        {"BK": 64},
        4,
        3,
    ),
    ("gated_delta_rule.wy_fast", "recompute_w_u_fwd_kernel", {}, 4, 3),
    (
        "common.chunk_delta_h",
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        {"BV": 64},
        4,
        3,
    ),
    ("common.chunk_o", "chunk_fwd_kernel_o", {"BK": 64, "BV": 64}, 4, 3),
    ("utils.cumsum", "chunk_local_cumsum_scalar_kernel", {}, 4, 3),
)

_BACKWARD_CONFIGS = (
    ("common.chunk_o", "chunk_bwd_kernel_dqkwg", {}, 4, 2),
    ("common.chunk_o", "chunk_bwd_kernel_dv_local", {}, 4, 2),
    (
        "common.chunk_delta_h",
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
        {"BV": 32},
        4,
        2,
    ),
    ("gated_delta_rule.wy_fast", "prepare_wy_repr_bwd_kernel", {}, 4, 2),
)


def install_fla_math(*, backward=False):
    """Install before the first model forward or Triton compilation."""
    os.environ["TRITON_F32_DEFAULT"] = "tf32x3"
    os.environ["FLA_TILELANG"] = "0"
    from triton import knobs
    from triton.backends.nvidia.compiler import CUDABackend
    import triton.language as tl
    from triton.runtime.autotuner import Autotuner

    knobs.language.fp32_default = "tf32x3"
    # Frontend precision alone does not distinguish compiled kernel cache keys.
    if not getattr(CUDABackend.parse_options, "_svg_aligned", False):
        original = CUDABackend.parse_options

        def parse_options(backend, options):
            return original(
                backend, dict(options, default_dot_input_precision="tf32x3")
            )

        parse_options._svg_aligned = True
        CUDABackend.parse_options = parse_options

    chunk_fwd = importlib.import_module("fla.ops.gated_delta_rule.chunk_fwd")
    chunk_fwd.SOLVE_TRIL_DOT_PRECISION = tl.constexpr("tf32x3")
    selected = []
    configs_to_install = _FORWARD_CONFIGS + (_BACKWARD_CONFIGS if backward else ())
    for module, name, kwargs, warps, stages in configs_to_install:
        kernel = getattr(importlib.import_module("fla.ops." + module), name)
        while not isinstance(kernel, Autotuner):
            kernel = kernel.fn
        configs = [
            config
            for config in kernel.configs
            if config.kwargs == kwargs
            and config.num_warps == warps
            and config.num_stages == stages
        ]
        if len(configs) != 1:
            raise RuntimeError(
                f"FLA no longer provides the qualified configuration: {name}"
            )
        kernel.configs = configs
        kernel.cache.clear()
        selected.append(name)
    _keep_chunk_states_fp32()
    if backward:
        _configure_l2norm_backward()
        _configure_backward_tiles()
        _release_backward_intermediates()
        _reuse_recomputed_values()
    return selected


def _configure_l2norm_backward() -> None:
    """Avoid L2Norm autotune launches while saved activations occupy the GPU."""
    kernel = importlib.import_module("fla.modules.l2norm").l2norm_bwd_kernel
    configs = [
        config
        for config in kernel.configs
        if config.kwargs == {"BT": 16}
        and config.num_warps == 4
        and config.num_stages == 3
    ]
    if len(configs) != 1:
        raise RuntimeError("FLA no longer provides the qualified L2Norm backward tile")
    kernel.configs = configs
    kernel.cache.clear()


def _configure_backward_tiles():
    """Keep FP32 gradient tiles within Hopper shared-memory limits."""
    module = importlib.import_module("fla.ops.common.chunk_o")
    if getattr(module, "_svg_fp32_tile64", False):
        return
    source = textwrap.dedent(inspect.getsource(module.chunk_bwd_dqkwg))
    if source.count("CONST_TILING = 128") != 1:
        raise RuntimeError("FLA gradient tiling implementation changed")
    source = source.replace(
        "CONST_TILING = 128",
        "CONST_TILING = 64 if k.dtype == torch.float32 else 128",
    )
    namespace = dict(inspect.unwrap(module.chunk_bwd_dqkwg).__globals__)
    exec(compile(source, "<svg_fp32_gdn_backward_tiles>", "exec"), namespace)
    module.chunk_bwd_dqkwg = namespace["chunk_bwd_dqkwg"]
    chunk = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    chunk.chunk_bwd_dqkwg = module.chunk_bwd_dqkwg
    module._svg_fp32_tile64 = True


def _release_backward_intermediates() -> None:
    """Release recomputed FP32 states at last use, before WY gradients allocate."""
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    if getattr(module, "_svg_bounded_backward", False):
        return
    source = textwrap.dedent(inspect.getsource(module.chunk_gated_delta_rule_bwd))
    replacements = {
        "    dv = chunk_bwd_dv_local(": "    del u\n    dv = chunk_bwd_dv_local(",
        "    dk2, dv, db, dg2 = prepare_wy_repr_bwd(": (
            "    del h, v_new, w, dh\n    dk2, dv, db, dg2 = prepare_wy_repr_bwd("
        ),
        "    dg = chunk_local_cumsum(": (
            "    del dk2, dg2, dw\n    dg = chunk_local_cumsum("
        ),
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError("FLA backward temporary lifetimes changed")
        source = source.replace(old, new)
    namespace = dict(module.chunk_gated_delta_rule_bwd.__globals__)
    exec(compile(source, "<svg_bounded_gdn_backward>", "exec"), namespace)
    module.chunk_gated_delta_rule_bwd = namespace["chunk_gated_delta_rule_bwd"]
    module._svg_bounded_backward = True


def _reuse_recomputed_values() -> None:
    """Consume private WY storage after its last read; keep the public helper pure."""
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    if getattr(module, "_svg_reused_wy", False):
        return
    original = inspect.unwrap(module.chunk_gated_delta_rule_fwd_h)
    source = textwrap.dedent(inspect.getsource(original))
    source = source[source.index("def chunk_gated_delta_rule_fwd_h(") :]
    allocation = "v_new = torch.empty_like(u) if save_new_value else None"
    if source.count(allocation) != 1:
        raise RuntimeError("FLA WY value allocation changed")
    # Each locked kernel program reads and writes its own disjoint V tile.
    # u is recomputed here, never an input or a tensor saved for autograd.
    source = source.replace(allocation, "v_new = u if save_new_value else None")
    namespace = dict(original.__globals__)
    exec(compile(source, "<svg_consume_wy_values>", "exec"), namespace)
    consume_values = namespace["chunk_gated_delta_rule_fwd_h"]

    forward = module.chunk_gated_delta_rule_fwd
    source = textwrap.dedent(inspect.getsource(forward))
    output_call = "    o = chunk_fwd_o("
    if source.count(output_call) != 1:
        raise RuntimeError("FLA forward temporary lifetimes changed")
    source = source.replace(output_call, "    del w, u\n" + output_call)
    namespace = dict(forward.__globals__)
    namespace["chunk_gated_delta_rule_fwd_h"] = consume_values
    exec(compile(source, "<svg_bounded_gdn_forward>", "exec"), namespace)
    module.chunk_gated_delta_rule_fwd = namespace["chunk_gated_delta_rule_fwd"]

    # The backward lifetime patch above created an isolated globals dictionary.
    backward_globals = module.chunk_gated_delta_rule_bwd.__globals__
    if backward_globals is module.__dict__:
        raise RuntimeError("Expected isolated FLA backward namespace")
    backward_globals["chunk_gated_delta_rule_fwd_h"] = consume_values
    module._svg_reused_wy = True


def _keep_chunk_states_fp32() -> None:
    """Keep full-sequence and resumed BF16 recurrence on the same FP32 state."""
    import linecache

    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    if getattr(module, "_svg_fp32_boundary_states", False):
        return
    original = inspect.unwrap(module.chunk_gated_delta_rule_fwd_h)
    source = textwrap.dedent(inspect.getsource(original))
    source = source[source.index("def chunk_gated_delta_rule_fwd_h(") :]
    for shape in ("V, K", "K, V"):
        old = "h = k.new_empty(B, NT, HV, " + shape + ")"
        assert source.count(old) == 1
        source = source.replace(
            old, "h = k.new_empty(B, NT, HV, " + shape + ", dtype=torch.float32)"
        )
    filename = "<svg_fp32_gdn_chunk_boundaries>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(original.__globals__)
    exec(compile(source, filename, "exec"), namespace)
    module.chunk_gated_delta_rule_fwd_h = namespace["chunk_gated_delta_rule_fwd_h"]
    native_output = module.chunk_fwd_o

    def output(**kwargs):
        kwargs["h"] = kwargs["h"].to(kwargs["q"].dtype)
        return native_output(**kwargs)

    module.chunk_fwd_o = output
    module._svg_fp32_boundary_states = True
