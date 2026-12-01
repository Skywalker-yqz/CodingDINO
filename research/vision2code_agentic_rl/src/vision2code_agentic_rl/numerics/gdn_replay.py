# SPDX-License-Identifier: Apache-2.0
"""Decode the current 64-token GDN block with the learner's chunk arithmetic.

The vLLM-managed cache stores the block-start state and normalized inputs for its
unfinished block. Speculative slots each own a complete snapshot.
"""

import functools
import inspect
import torch
import triton
import triton.language as tl

BLOCK = 64


@functools.cache
def chunk_forward():
    import fla.ops.gated_delta_rule.chunk as chunk

    source = inspect.getsource(chunk.chunk_gated_delta_rule_fwd)
    old = "return g, o, A, final_state, initial_state, g_input"
    assert source.count(old) == 1
    namespace = dict(chunk.chunk_gated_delta_rule_fwd.__globals__)
    exec(
        compile(
            source.replace(old, old + ", h"), "<chunk_with_boundary_states>", "exec"
        ),
        namespace,
    )
    return namespace["chunk_gated_delta_rule_fwd"]


@triton.jit
def prefill_pack_kernel(
    NEW,
    CACHE,
    CU,
    PADCU,
    PACK,
    W: tl.constexpr,
    S: tl.constexpr,
    SLOT: tl.constexpr,
    N: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    seqs = tl.arange(0, NB)
    starts = tl.load(PADCU + seqs, seqs < N, 2147483647)
    seq = tl.sum((row >= starts).to(tl.int32)) - 1
    bos = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    pstart = tl.load(PADCU + seq)
    count = tl.load(CACHE + seq * SLOT + S + 64 * W).to(tl.int32)
    tok = row - pstart
    old = tok < count
    x = tl.load(CACHE + seq * SLOT + S + tok * W + col, (col < W) & old, 0)
    nt = bos + tok - count
    y = tl.load(NEW + nt * W + col, (col < W) & (~old) & (nt >= bos) & (nt < end), 0)
    tl.store(PACK + row * W + col, tl.where(old, x, y), col < W)


@triton.jit
def save_prefill_kernel(
    PACK,
    H,
    OUT,
    INITIAL,
    CACHE,
    RESULT,
    CU,
    PADCU,
    OFFSETS,
    W: tl.constexpr,
    S: tl.constexpr,
    SLOT: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    B: tl.constexpr,
):
    seq = tl.program_id(0)
    i = tl.program_id(1) * B + tl.arange(0, B)
    bos = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    count = tl.load(INITIAL + seq * SLOT + S + 64 * W).to(tl.int32)
    done = end - bos + count
    rem = done % 64
    hc = tl.load(OFFSETS + seq) + done // 64
    head = i // (K * V)
    vv = (i // K) % V
    kk = i % K
    offset = head * K * V + kk * V + vv
    x = tl.load(H + hc * S + offset, i < S, 0)
    tl.store(CACHE + seq * SLOT + i, x, i < S)
    hi = i - S
    tok = hi // W
    col = hi % W
    pstart = tl.load(PADCU + seq)
    hist = tl.load(
        PACK + (pstart + done - rem + tok) * W + col,
        (hi >= 0) & (hi < 64 * W) & (tok < rem),
        0,
    )
    tl.store(CACHE + seq * SLOT + i, hist, (hi >= 0) & (hi < 64 * W))
    if tl.program_id(1) == 0:
        tl.store(CACHE + seq * SLOT + S + 64 * W, rem.to(tl.float32))


@triton.jit
def prefill_output_kernel(
    OUT,
    RESULT,
    CACHE,
    CU,
    PADCU,
    W: tl.constexpr,
    S: tl.constexpr,
    SLOT: tl.constexpr,
    N: tl.constexpr,
    NB: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    seqs = tl.arange(0, NB)
    starts = tl.load(CU + seqs, seqs < N, 2147483647)
    seq = tl.sum((row >= starts).to(tl.int32)) - 1
    count = tl.load(CACHE + seq * SLOT + S + 64 * W).to(tl.int32)
    src = row - tl.load(CU + seq) + tl.load(PADCU + seq) + count
    x = tl.load(OUT + src * D + col, col < D, 0)
    tl.store(RESULT + row * D + col, x, col < D)


@triton.jit
def decode_pack_kernel(
    NEW,
    CACHE,
    CU,
    IDX,
    ACCEPT,
    PACK,
    H0,
    COUNTS,
    W: tl.constexpr,
    S: tl.constexpr,
    SLOT: tl.constexpr,
    IDX_ROW: tl.constexpr,
    IDX_COL: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    HAS_ACCEPT: tl.constexpr,
    B: tl.constexpr,
):
    seq = tl.program_id(0)
    i = tl.program_id(1) * B + tl.arange(0, B)
    chosen = tl.maximum(tl.load(ACCEPT + seq) - 1, 0) if HAS_ACCEPT else 0
    slot = tl.load(IDX + seq * IDX_ROW + chosen * IDX_COL)
    bos = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    valid = (slot > 0) & (end > bos)
    count = tl.load(CACHE + slot * SLOT + S + 64 * W, valid, 0).to(tl.int32)
    tok = i // W
    col = i % W
    old = (tok < count) & valid
    x = tl.load(CACHE + slot * SLOT + S + tok * W + col, (i < 128 * W) & old, 0)
    newtok = bos + tok - count
    y = tl.load(
        NEW + newtok * W + col,
        (i < 128 * W) & (~old) & (newtok >= bos) & (newtok < end) & valid,
        0,
    )
    tl.store(PACK + seq * 128 * W + i, tl.where(old, x, y), i < 128 * W)
    head = i // (K * V)
    kk = (i // V) % K
    vv = i % V
    offset = head * K * V + vv * K + kk
    state = tl.load(CACHE + slot * SLOT + offset, (i < S) & valid, 0)
    tl.store(H0 + seq * S + i, state, i < S)
    if tl.program_id(1) == 0:
        tl.store(COUNTS + seq, count)


@triton.jit
def decode_save_kernel(
    PACK,
    H,
    OUT,
    COUNTS,
    CU,
    IDX,
    CACHE,
    RESULT,
    W: tl.constexpr,
    S: tl.constexpr,
    SLOT: tl.constexpr,
    IDX_ROW: tl.constexpr,
    IDX_COL: tl.constexpr,
    M: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    B: tl.constexpr,
):
    st = tl.program_id(0)
    seq = st // M
    t = st % M
    i = tl.program_id(1) * B + tl.arange(0, B)
    bos = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    slot = tl.load(IDX + seq * IDX_ROW + t * IDX_COL)
    valid = (slot > 0) & (t < end - bos)
    count = tl.load(COUNTS + seq)
    done = count + t + 1
    block = done // 64
    rem = done % 64
    head = i // (K * V)
    vv = (i // K) % V
    kk = i % K
    offset = head * K * V + kk * V + vv
    state = tl.load(H + (seq * 2 + block) * S + offset, (i < S) & valid, 0)
    tl.store(CACHE + slot * SLOT + i, state, (i < S) & valid)
    hi = i - S
    tok = hi // W
    col = hi % W
    hist = tl.load(
        PACK + (seq * 128 + block * 64 + tok) * W + col,
        (hi >= 0) & (hi < 64 * W) & (tok < rem) & valid,
        0,
    )
    tl.store(CACHE + slot * SLOT + i, hist, (hi >= 0) & (hi < 64 * W) & valid)
    oi = i
    out = tl.load(OUT + (seq * 128 + count + t) * HV * V + oi, (oi < HV * V) & valid, 0)
    tl.store(RESULT + (bos + t) * HV * V + oi, out, (oi < HV * V) & valid)
    if tl.program_id(1) == 0:
        tl.store(CACHE + slot * SLOT + S + 64 * W, rem.to(tl.float32), valid)


def pack_inputs(q, k, v, g, beta):
    shape = q.shape[:-2]
    return torch.cat(
        [
            q.reshape(*shape, -1).float(),
            k.reshape(*shape, -1).float(),
            v.reshape(*shape, -1).float(),
            g.float(),
            beta.float(),
        ],
        -1,
    ).contiguous()


def unpack_inputs(p, H, HV, K, V):
    q, k, v, g, beta = p.split([H * K, H * K, HV * V, HV, HV], dim=-1)
    return dict(
        q=q.reshape(*p.shape[:2], H, K).to(torch.bfloat16).contiguous(),
        k=k.reshape(*p.shape[:2], H, K).to(torch.bfloat16).contiguous(),
        v=v.reshape(*p.shape[:2], HV, V).to(torch.bfloat16).contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
    )


def prefill(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_offsets=None,
    use_qk_l2norm_in_kernel=False,
    core_attn_out=None,
):
    from vision2code_agentic_rl.inference.aligned_fla import load_fla

    _, l2norm, prepare_indices = load_fla()
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm(q.contiguous())
        k, _ = l2norm(k.contiguous())
    B, T, H, K = q.shape
    HV, V = v.shape[-2:]
    S = HV * K * V
    W = 2 * H * K + HV * V + 2 * HV
    assert B == 1 and cu_seqlens is not None and initial_state is not None
    N = len(cu_seqlens) - 1
    flat = initial_state.reshape(N, -1)
    assert flat.shape[1] >= S + 64 * W + 1
    counts = flat[:, S + 64 * W]
    torch._assert_async(
        ((counts >= 0) & (counts < 64) & (counts == counts.floor())).all(),
        "Invalid GDN replay cache count",
    )
    h0 = flat[:, :S].reshape(N, HV, V, K).transpose(-1, -2).contiguous()
    if chunk_indices is None:
        chunk_indices = prepare_indices(cu_seqlens, 64)
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    nchunks = (lengths + 63) // 64
    offsets = torch.cat(
        [lengths.new_zeros(1), torch.cumsum(nchunks + 1, 0)]
    ).contiguous()
    padded_cu = (
        cu_seqlens + torch.arange(N + 1, device=q.device, dtype=cu_seqlens.dtype) * 64
    )
    expanded_indices = torch.empty(
        (chunk_indices.shape[0] + N, 2), device=q.device, dtype=chunk_indices.dtype
    )
    expanded_indices[
        torch.arange(chunk_indices.shape[0], device=q.device) + chunk_indices[:, 0]
    ] = chunk_indices
    expanded_indices[offsets[1:] - 1] = torch.stack(
        [torch.arange(N, device=q.device), nchunks], 1
    ).to(expanded_indices.dtype)
    packed = pack_inputs(q, k, v, g, beta)
    padded = torch.empty((1, T + 64 * N, W), device=q.device, dtype=torch.float32)
    prefill_pack_kernel[(T + 64 * N, triton.cdiv(W, 256))](
        packed,
        initial_state,
        cu_seqlens,
        padded_cu,
        padded,
        W,
        S,
        flat.shape[1],
        N,
        triton.next_power_of_2(N),
        256,
    )
    result = chunk_forward()(
        **unpack_inputs(padded, H, HV, K, V),
        scale=K**-0.5 if scale is None else scale,
        initial_state=h0,
        output_final_state=False,
        state_v_first=False,
        cu_seqlens=padded_cu,
        chunk_indices=expanded_indices,
        chunk_size=64,
    )
    cache = torch.empty_like(initial_state)
    out = torch.empty_like(v)
    save_prefill_kernel[(N, triton.cdiv(S + 64 * W, 256))](
        padded,
        result[6],
        result[1],
        initial_state,
        cache,
        out,
        cu_seqlens,
        padded_cu,
        offsets,
        W,
        S,
        flat.shape[1],
        HV,
        K,
        V,
        256,
    )
    prefill_output_kernel[(T, triton.cdiv(HV * V, 256))](
        result[1],
        out,
        initial_state,
        cu_seqlens,
        padded_cu,
        W,
        S,
        flat.shape[1],
        N,
        triton.next_power_of_2(N),
        HV * V,
        256,
    )
    if core_attn_out is not None:
        core_attn_out.view_as(out).copy_(out)
        out = core_attn_out.view_as(out)
    return out, cache if output_final_state else None


def decode(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    beta=1.0,
    threshold=20.0,
    scale=None,
    initial_state=None,
    inplace_final_state=True,
    cu_seqlens=None,
    ssm_state_indices=None,
    num_accepted_tokens=None,
    use_qk_l2norm_in_kernel=False,
    is_kda=False,
):
    from vision2code_agentic_rl.numerics.gdn_prep import fused_post_conv_prep

    assert (
        inplace_final_state
        and not is_kda
        and beta == 1.0
        and threshold == 20.0
        and use_qk_l2norm_in_kernel
    )
    assert q.shape[0] == 1 and cu_seqlens is not None and ssm_state_indices is not None
    _, T, H, K = q.shape
    HV, V = v.shape[-2:]
    S = HV * K * V
    W = 2 * H * K + HV * V + 2 * HV
    N = len(cu_seqlens) - 1
    mixed = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], -1)
    pq, pk, pv, pg, pb = fused_post_conv_prep(
        mixed, a.reshape(T, HV), b.reshape(T, HV), A_log, dt_bias, H, K, V
    )
    new = pack_inputs(pq[None], pk[None], pv[None], pg[None], pb[None])
    pack = torch.empty((N, 128, W), device=q.device, dtype=torch.float32)
    h0 = torch.empty((N, HV, K, V), device=q.device, dtype=torch.float32)
    counts = torch.empty((N,), device=q.device, dtype=torch.int32)
    ix = ssm_state_indices
    if ix.ndim == 1:
        ix = ix[:, None]
    M = ix.shape[-1]
    assert M <= 64
    slot = initial_state.stride(0)
    assert slot >= S + 64 * W + 1
    decode_pack_kernel[(N, triton.cdiv(max(S, 128 * W), 256))](
        new,
        initial_state,
        cu_seqlens,
        ix,
        num_accepted_tokens,
        pack,
        h0,
        counts,
        W,
        S,
        slot,
        ix.stride(0),
        ix.stride(1),
        HV,
        K,
        V,
        num_accepted_tokens is not None,
        256,
    )
    result = chunk_forward()(
        **unpack_inputs(pack, H, HV, K, V),
        scale=K**-0.5 if scale is None else scale,
        initial_state=h0,
        output_final_state=False,
        state_v_first=False,
        chunk_size=64,
    )
    out = torch.zeros_like(v)
    decode_save_kernel[(N * M, triton.cdiv(S + 64 * W, 256))](
        pack,
        result[6],
        result[1],
        counts,
        cu_seqlens,
        ix,
        initial_state,
        out,
        W,
        S,
        slot,
        ix.stride(0),
        ix.stride(1),
        M,
        HV,
        K,
        V,
        256,
    )
    return out, initial_state


def install():
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn

    original = gdn.QwenGatedDeltaNetAttention.get_state_shape

    def state_shape(self):
        shapes = original(self)
        assert len(shapes) == 2, shapes
        conv, state = shapes
        assert state[-1] == 128, state
        return conv, (*state[:-1], state[-1] * 2)

    gdn.QwenGatedDeltaNetAttention.get_state_shape = state_shape
    import textwrap

    warmup = gdn.QwenGatedDeltaNetAttention._warmup_prefill_kernels
    source = textwrap.dedent(inspect.getsource(warmup))
    old = "            self.head_k_dim,\n            device=device,\n            dtype=state_dtype,"
    # dedented class method has eight spaces at argument level.
    old = old.replace("            ", "        ")
    assert source.count(old) == 1
    source = source.replace(
        old, old.replace("self.head_k_dim,", "self.get_state_shape()[1][-1],")
    )
    namespace = dict(warmup.__globals__)
    exec(compile(source, "<replay_prefill_warmup>", "exec"), namespace)
    gdn.QwenGatedDeltaNetAttention._warmup_prefill_kernels = namespace[warmup.__name__]
    gdn.fla_chunk_gated_delta_rule = prefill
    gdn.fused_sigmoid_gating_delta_rule_update = decode
