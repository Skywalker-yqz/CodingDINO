# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate actual TP/CP packed NLL against dense causal cross entropy."""
def validate():
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from nemo_rl.algorithms.loss.loss_input import prepare_packed_loss_input
    from nemo_rl.algorithms.loss.loss_functions import NLLLossFn
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    tp=ps.get_tensor_model_parallel_group(); cp=ps.get_context_parallel_group(); dp=ps.get_data_parallel_group()
    tr, cr, dr=dist.get_rank(tp),dist.get_rank(cp),dist.get_rank(dp)
    tw,cw,dw=dist.get_world_size(tp),dist.get_world_size(cp),dist.get_world_size(dp)
    before=torch.cuda.get_rng_state().clone()
    generator=torch.Generator(device='cuda').manual_seed(984+dr)
    seq=64; vocab=32*tw; length=57
    ids=torch.randint(vocab,(1,seq),device='cuda',generator=generator)
    mask=(torch.arange(seq,device='cuda')%3==0).float().unsqueeze(0)
    mask[:,0]=0;mask[:,length:]=0;mask[:,length-1]=1
    # Include an entirely zero-weight DP shard, like final-batch padding.
    sample=torch.tensor([0. if dr==dw-1 and dw>1 else 1.],device='cuda')
    data=BatchedDataDict(input_ids=ids,token_mask=mask,sample_mask=sample,
                        input_lengths=torch.tensor([length],device='cuda'))
    denominator=(mask[:,1:]*sample[:,None]).sum(); dist.all_reduce(denominator,group=dp)
    quarter=seq//(2*cw)
    indices=torch.cat([torch.arange(cr*quarter,(cr+1)*quarter,device='cuda'),
                       torch.arange((2*cw-1-cr)*quarter,(2*cw-cr)*quarter,device='cuda')])
    reports=[]
    for dtype in (torch.float32,torch.bfloat16):
        raw=torch.randn((1,seq,vocab),device='cuda',generator=generator,dtype=dtype)
        reference=raw.float().detach().requires_grad_()
        dense=torch.log_softmax(reference[:,:-1],-1).gather(-1,ids[:,1:,None]).squeeze(-1)
        dense_loss=-(dense*mask[:,1:]*sample[:,None]).sum()/denominator
        dense_loss.backward()
        sharded=raw[:,indices,tr*32:(tr+1)*32].clone().detach().requires_grad_()
        arguments, prepared=prepare_packed_loss_input(sharded,data,NLLLossFn(),(0,seq),(0,seq),
            vocab_parallel_rank=tr,vocab_parallel_group=tp,context_parallel_group=cp,chunk_size=16)
        actual,metrics=NLLLossFn()(**arguments,data=prepared,global_valid_seqs=sample.sum(),global_valid_toks=denominator)
        # Packed logprobs are CP-allgathered. LossPostProcessor's CP divide
        # cancels allgather backward's CP all-reduce; mcore/MB factors cancel.
        (actual/cw).backward()
        expected_grad=reference.grad[:,indices,tr*32:(tr+1)*32].to(dtype)
        torch.testing.assert_close(actual,dense_loss,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(sharded.grad,expected_grad,rtol=0.01 if dtype==torch.bfloat16 else 1e-5,atol=1e-6)
        # Rows predict token i+1. Prompt, visual/observation and padding masks
        # must zero the corresponding logit gradients, including boundaries.
        logit_mask=torch.cat([mask[:,1:],mask.new_zeros((1,1))],1)[:,indices]*sample[:,None]
        assert not sharded.grad[logit_mask==0].any()
        reports.append(dict(dtype=str(dtype),loss=float(actual),reference=float(dense_loss),
            grad_max_abs=float((sharded.grad.float()-expected_grad.float()).abs().max()),
            zero_mask_gradient_exact=True,token_denominator=float(denominator),sample_weight=float(sample[0])))
    assert torch.equal(before,torch.cuda.get_rng_state())
    return dict(passed=True,tp=tw,cp=cw,dp=dw,rank=dist.get_rank(),tests=reports,
                scope='actual packed TP/CP loss helper + causal label shift + global supervised-token weighting; dense reference')
