"""CPU TP2/CP2 golden test: all three depths, masks and exact global objective."""
import json
import os
from pathlib import Path
from types import SimpleNamespace


def main():
    import torch
    import torch.distributed as dist
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer import multi_token_prediction as native
    from efficient_nll import install as install_nll
    import mtp_support
    device = os.environ.get('V2C_MTP_TEST_DEVICE', 'cpu')
    if device == 'cuda':
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        torch.set_default_device('cuda:'+os.environ['LOCAL_RANK'])
    external_group = dist.is_initialized()
    if not external_group:
        dist.init_process_group('nccl' if device == 'cuda' else 'gloo')
    rank = dist.get_rank(); world = dist.get_world_size(); assert world % 4 == 0
    local_rank = rank % 4
    for base in range(0, world, 4):
        groups_tp = [dist.new_group([base, base+1]), dist.new_group([base+2, base+3])]
        groups_cp = [dist.new_group([base, base+2]), dist.new_group([base+1, base+3])]
        if base <= rank < base+4:
            cp = local_rank // 2; tp = local_rank % 2
            tp_group = groups_tp[cp]; cp_group = groups_cp[tp]
    install_nll(); mtp_support.install()
    from mtp_vlm import install as install_vlm, pack_loss_mask
    install_vlm()
    # Ragged rows, internal holes and alignment padding must follow exactly
    # the same row-wise zigzag CP layout as image-containing input tokens.
    keep = torch.tensor([[1]*13+[0]*3, [1]*7+[0]*9], dtype=torch.bool)
    supervision = torch.arange(32).view(2,16).float() / 32
    supervision[0,3:5] = 0; supervision[1,1:3] = 0
    packed_mask = pack_loss_mask(supervision, keep, SimpleNamespace(tp=tp_group,cp=cp_group))
    expected_parts = []
    for row,length in [(0,13),(1,7)]:
        padded = ((length+7)//8)*8
        whole = torch.zeros(padded); whole[:length] = supervision[row,:length]
        pieces = whole.chunk(4)
        expected_parts.extend([pieces[cp],pieces[3-cp]])
    torch.testing.assert_close(packed_mask,torch.cat(expected_parts).unsqueeze(0),rtol=0,atol=0)
    torch.manual_seed(1241)
    length = 16; width = 32; vocab = 64
    all_hidden = torch.randn(4, length, 1, width)
    all_weight = torch.randn(vocab, width)
    labels = torch.arange(length).mul(7).remainder(vocab).view(1, -1)
    mask = torch.tensor([[0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0]], dtype=torch.float)
    valid_input = torch.ones_like(mask, dtype=torch.bool); valid_input[:, 4] = False
    # Megatron's causal CP layout owns a front and a mirrored back chunk.
    cp_indices = torch.tensor([0, 1, 2, 3, 12, 13, 14, 15] if cp == 0 else [4, 5, 6, 7, 8, 9, 10, 11])
    sp_indices = cp_indices.chunk(2)[tp]
    # Exercise native MTP embedding preparation, including embeddings which
    # already scatter SP (last PP stage) and outer-scattered VLM embeddings.
    from megatron.core import tensor_parallel
    for inner_scatter in [False,True]:
        table = torch.randn(vocab,4,requires_grad=True)
        def embedding(input_ids,position_ids):
            value = table[input_ids].transpose(0,1).contiguous()
            return tensor_parallel.scatter_to_sequence_parallel_region(value,group=tp_group) if inner_scatter else value
        embedding.scatter_to_sequence_parallel = inner_scatter
        fake = SimpleNamespace(config=SimpleNamespace(sequence_parallel=True,mtp_detach_heads=False),cp_group=cp_group,tp_group=tp_group)
        actual = native.MultiTokenPredictionLayer._get_embeddings(fake,
            input_ids=labels[:,cp_indices],position_ids=cp_indices.view(1,1,-1),
            embedding=embedding,hidden_states=torch.randn(4,1,4,requires_grad=True),
            packed_seq_params=PackedSeqParams(qkv_format='thd',cu_seqlens_q=torch.tensor([0,length],dtype=torch.int32),cu_seqlens_kv=torch.tensor([0,length],dtype=torch.int32),max_seqlen_q=length,max_seqlen_kv=length),
            mtp_input_mask=valid_input[:,cp_indices])
        ids,_,_,valid,decoder,_ = actual
        assert decoder.shape == (4,1,4)
        decoder.sum().backward()
        expected = torch.zeros_like(table)
        for token in ids[valid].tolist():expected[token] += 1
        torch.testing.assert_close(table.grad,expected,rtol=0,atol=0)
    reports = []
    for use_media_mask, derived in [(False,False),(True,False),(False,True),(True,True)]:
        main_mask = mask.clone()
        if derived:
            main_mask[:,:-1] = mask[:,1:]; main_mask[:,-1] = 0
        for chunk in [3, 64]:
            for bf16 in [False, True]:
                os.environ['V2C_MTP_LOGIT_CHUNK'] = str(chunk)
                # The qualified PPU training profile disables CUDA-only fused
                # weight accumulation. Test its actual FP32 and BF16 paths.
                fusion = False
                dtype = torch.bfloat16 if bf16 else torch.float32
                h = all_hidden[:, sp_indices].to(dtype).clone().reshape(-1, 1, width).requires_grad_()
                w = all_weight.chunk(2, dim=0)[tp].to(dtype).clone().requires_grad_()
                w.main_grad = torch.zeros_like(w, dtype=torch.float32)
                output = SimpleNamespace(weight=w, sequence_parallel=True, gradient_accumulation_fusion=fusion, gather_output=False, bias=None)
                config = SimpleNamespace(mtp_num_layers=3, mtp_detach_heads=False, mtp_loss_scaling_factor=0.1, calculate_per_token_loss=True)
                pack = PackedSeqParams(qkv_format='thd', cu_seqlens_q=torch.tensor([0, length], dtype=torch.int32), cu_seqlens_kv=torch.tensor([0, length], dtype=torch.int32), max_seqlen_q=length, max_seqlen_kv=length)
                global_counts = None
                if chunk == 3:
                    # Simulate a microbatch inside a larger global batch whose
                    # depth-specific target counts differ from this fragment.
                    counts = [main_mask.sum() * 2]
                    cumulative_counts = torch.ones_like(valid_input)
                    for depth in range(1, 4):
                        mm = torch.zeros_like(mask); mm[:, :-depth] = main_mask[:, depth:]
                        if use_media_mask:
                            vi = torch.zeros_like(valid_input); vi[:, :-depth] = valid_input[:, depth:]
                            cumulative_counts &= vi; mm = mm * cumulative_counts
                        counts.append(mm.sum() * (2+depth))
                    global_counts = torch.stack(counts)
                    config._v2c_global_mtp_counts = global_counts
                native.MTPLossAutoScaler.set_loss_scale(1.0 / (global_counts[0] if global_counts is not None else main_mask.sum()))
                result = native.process_mtp_loss(h, None if derived else labels[:, cp_indices], mask[:, cp_indices], output, None, False,
                    False, lambda *_: None, config, cp_group=cp_group, tp_group=tp_group,
                    packed_seq_params=pack, metric_avg_group=cp_group,
                    mtp_input_mask=valid_input[:, cp_indices] if use_media_mask else None,
                    input_ids=labels[:,cp_indices] if derived else None)
                (result.sum() * 0).backward()
                # Reference is the full, unsharded 1+3 loss, averaged independently
                # over eligible targets at each depth; no fabricated boundary token.
                hr = all_hidden.to(dtype).float().clone().requires_grad_(); wr = all_weight.to(dtype).float().clone().requires_grad_()
                total = hr[0].sum() * 0
                cumulative = torch.ones_like(valid_input)
                for depth in range(1, 4):
                    shift = depth + int(derived)
                    y = torch.zeros_like(labels); y[:, :-shift] = labels[:, shift:]
                    mm = torch.zeros_like(mask); mm[:, :-shift] = mask[:, shift:]
                    if use_media_mask:
                        vi = torch.zeros_like(valid_input); vi[:, :-depth] = valid_input[:, depth:]
                        cumulative = cumulative & vi; mm = mm * cumulative
                    logits = torch.nn.functional.linear(hr[depth], wr).squeeze(1)
                    ce = torch.nn.functional.cross_entropy(logits, y.flatten(), reduction='none').view_as(mm)
                    denominator = global_counts[depth] if global_counts is not None else mm.sum()
                    total = total + (0.1 / 3) * (ce * mm).sum() / denominator.clamp(min=1)
                total.backward()
                weight_grad = w.main_grad if fusion else w.grad
                dist.all_reduce(weight_grad, group=cp_group)
                expected_h = hr.grad[:, sp_indices].reshape_as(h)
                expected_w = wr.grad.chunk(2, dim=0)[tp]
                h_error = (h.grad.float()-expected_h.float()).square().mean().sqrt() / expected_h.float().square().mean().sqrt().clamp(min=1e-12)
                w_error = (weight_grad.float()-expected_w.float()).square().mean().sqrt() / expected_w.float().square().mean().sqrt().clamp(min=1e-12)
                if bf16:
                    assert h_error < .03 and w_error < .03, (h_error, w_error)
                else:
                    torch.testing.assert_close(h.grad, expected_h, atol=1e-6, rtol=2e-5)
                    torch.testing.assert_close(weight_grad, expected_w, atol=1e-6, rtol=2e-5)
                reports.append(dict(dtype=str(dtype), hidden_grad_relative_rms=float(h_error), weight_grad_relative_rms=float(w_error), chunk=chunk, fused_fp32_accumulation=fusion, media_mask=use_media_mask, derived_labels=derived, ragged_supervision_packing=True, hidden_grad_max_abs=float((h.grad-expected_h).abs().max()), weight_grad_max_abs=float((weight_grad-expected_w).abs().max()), reference_loss=float(total.detach())))
    output = Path(os.environ.get('V2C_MTP_TEST_OUTPUT', str(Path(os.environ['BLENDER_RUN_ROOT'])/'communication/mtp_golden'))); output.mkdir(parents=True, exist_ok=True)
    (output/f'rank_{rank}.json').write_text(json.dumps(dict(passed=True, rank=rank, results=reports), indent=2))
    dist.barrier()
    if rank == 0:
        (output/'result.json').write_text(json.dumps(dict(passed=True, ranks=world, tests='TP2/CP2; sparse prompt/action/padding/media masks; depth1..3; chunked projection checkpoint gradients vs dense FP32', results=reports), indent=2))
        print('MTP_GOLDEN_PASSED', reports, flush=True)
    if not external_group:
        dist.destroy_process_group()


if __name__ == '__main__': main()
