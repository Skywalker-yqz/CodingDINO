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

"""Offline native Megatron NLL SFT; no rollout, reference policy, judge or RL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from codec import MODEL, prepare_batch
from all_llm_supervision import POLICY
from prepare import ROOT, atomic

def configuration(out, manifest):
    from nemo_rl.algorithms.sft import MasterConfig
    from recipe import configuration_dict
    return MasterConfig(**configuration_dict(out, manifest))


def main():
    import ray
    import nemo_rl.algorithms.sft as sft
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY
    from sft_data import FrozenSFTDataset
    a=argparse.ArgumentParser();a.add_argument('--ray-address');a.add_argument('--preflight-only',action='store_true');args=a.parse_args()
    mode=os.environ['V2C_SFT_MODE']
    if mode not in ('think','no_think'):raise ValueError('Unknown SFT mode')
    out=Path(os.environ['BLENDER_RUN_ROOT']);out.mkdir(exist_ok=True,parents=True)
    data=FrozenSFTDataset(ROOT/'data'/mode);m=data.manifest
    if m.get('supervision_revision') != POLICY:raise ValueError('Incorrect supervision edition')
    from settings import load_deployment
    if m['unique_samples']!=load_deployment().expected_samples or m['batch_size']!=64:raise ValueError('Unexpected full-data identity')
    if os.environ.get('V2C_RESUME_CHECKPOINT'):raise ValueError('New full-video MTP edition starts from original pretrained weights')
    resume=None
    cfg=configuration(out,m);p=get_tokenizer(cfg.policy['tokenizer'],get_processor=True)
    # Adapter-local normalization preserves the native formatter's explicit
    # binary masks. It does not edit shared NeMo source or relabel tool inputs.
    sft.prepare_sft_batch=prepare_batch
    pause_request=out/'PAUSE_AND_CHECKPOINT'
    original_timeout=sft.TimeoutChecker
    class ControlledTimeout(original_timeout):
        def would_save(self):
            return pause_request.exists() or super().would_save()
    sft.TimeoutChecker=ControlledTimeout
    identity=dict(mode=mode,student=MODEL,initialization='native_checkpoint_with_optimizer'if resume else 'original_pretrained_no_adapter',
        resume=resume,
        config=cfg.model_dump(),source_manifest_sha256=m['source_manifest_sha256'],
        token_manifest_sha256=hashlib.sha256((data.directory/'manifest.json').read_bytes()).hexdigest(),
        unique_samples=m['unique_samples'],selection_identity=m['selection_identity'],full_parameters=True,epochs=1,
        source_harness=m.get('source_harness'),training_sequence_limit=m['max_sequence_length'],
        padded_presentations=m['padding'],padding_loss_weight=0,
        no_target_truncation=True,preflight_only=bool(args.preflight_only),
        original_pretrained_from_scratch=resume is None,
        source_release=str(Path(__file__).resolve().parent),
        shuffle_policy=json.loads((ROOT/'data/READY.json').read_text())['batching'][mode],
        mtp=dict(main_tokens=1,future_tokens=3,physical_layers=1,repeated=True,aux_weight=0.1),
        mask_overlay_revision=POLICY,
        mask_overlay_source_sha256=hashlib.sha256(Path(__file__).with_name('all_llm_supervision.py').read_bytes()).hexdigest(),
        input_ids_unchanged=True,loader_prefetch_batches=1)
    atomic(out/'identity.json',identity)
    if args.preflight_only:
        batch=sft._build_sft_collate_fn(cfg.policy)([data[0],data[len(data)-1]])
        b=prepare_batch(batch,tokenizer=p.tokenizer,only_unmask_final=False,make_sequence_length_divisible_by=16)
        if not b['token_mask'].any()or 'pixel_values'not in b:raise ValueError('Lost native supervision or pixels')
        atomic(out/'data_preflight.json',dict(passed=True,lengths=b['input_lengths'].tolist(),sample_mask=b['sample_mask'].tolist()))
        return
    ACTOR_ENVIRONMENT_REGISTRY[cfg.policy['worker_extension_cls_fqn']]=os.environ['BLENDER_LEARNER_PYTHON']
    ray.init(address=args.ray_address,runtime_env={'env_vars':dict(os.environ)})
    nodes=[n for n in ray.nodes()if n['Alive']]
    if len(nodes)!=8 or sum(n['Resources'].get('GPU',0)for n in nodes)!=128:
        raise ValueError('Must own exactly 8 nodes and 128 PPUs')
    policy=None;train=None;started=time.time()
    try:
        policy,cluster,train,val,loss,logger,checkpointer,state,cfg=sft.setup(cfg,p,data,None)
        from thread_prefetch import PrefetchLoader
        train = PrefetchLoader(train)
        if len(train)!=m['steps_per_epoch']:raise ValueError('Data horizon changed')
        proofs=ray.get(policy.worker_group.run_all_workers_single_data('validate_sft_optimizations'))
        mtp_proofs=ray.get(policy.worker_group.run_all_workers_single_data('validate_mtp_model'))
        if sum(bool(v['owns_mtp'])for v in mtp_proofs)!=64:raise ValueError('MTP must be present on64 post-process ranks')
        atomic(out/'mtp_model_validation.json',dict(passed=True,owners=64,ranks=mtp_proofs))
        if len(proofs)!=128 or not all(x['passed']for x in proofs):
            raise ValueError('Optimization GPU primitive validation failed')
        original=policy.train;completed=[state.total_steps]
        resumed_steps=state.total_steps
        def observed_train(*a,**kw):
            result=original(*a,**kw);completed[0]+=1
            def plain(value):
                if isinstance(value,dict):return {k:plain(v)for k,v in value.items()}
                if isinstance(value,(tuple,list)):return [plain(v)for v in value]
                return value.tolist()if hasattr(value,'tolist')else value
            try:
                progress = dict(at=time.time(),mode=mode,optimizer_steps=completed[0],
                    total_steps=m['steps_per_epoch'],elapsed_seconds=time.time()-started,
                    native_loss=plain(result.get('loss')),native_grad_norm=plain(result.get('grad_norm')),
                    mtp_metrics={k:plain(v)for k,v in result.items()if 'mtp'in k.lower()},
                    global_valid_tokens=sum(result['all_mb_metrics']['global_valid_toks'])/len(result['all_mb_metrics']['global_valid_toks']))
                atomic(out/'training_progress.json',progress)
                with (out/'training_steps.jsonl').open('a') as history:
                    history.write(json.dumps(progress)+'\n')
            except OSError as exc:
                # Auxiliary progress must not turn a completed optimizer update
                # into an apparent failed/retryable update. Native SFT state,
                # training logs and checkpoints remain authoritative.
                print('Auxiliary progress write failed: '+repr(exc),flush=True)
            if completed[0]==1:
                import math
                loss_value=float(plain(result['loss'])[0]);norm_value=float(plain(result['grad_norm'])[0])
                sanity=dict(actual_loss=loss_value,actual_grad_norm=norm_value,global_batch_size=64,
                    finite=math.isfinite(loss_value) and math.isfinite(norm_value) and norm_value>0,
                    reference_comparison='New dataset; prior-dataset scalar values are not a valid reference')
                sanity['passed']=sanity['finite']
                atomic(out/'first_step_sanity.json',sanity)
                if not sanity['passed']:raise ValueError('Nonfinite loss or gradient on the new dataset')
            import math
            if not math.isfinite(float(plain(result['loss'])[0])) or not math.isfinite(float(plain(result['grad_norm'])[0])):
                raise ValueError('Nonfinite training result')
            return result
        policy.train=observed_train
        with checkpointer:sft.sft_train(policy,train,val,p.tokenizer,loss,cfg,logger,checkpointer,state)
        if state.total_steps!=m['steps_per_epoch']:
            if pause_request.exists():
                atomic(out/'paused_checkpoint.json',dict(at=time.time(),steps=state.total_steps,
                    consumed_samples=state.consumed_samples,checkpoint=str(out/'checkpoints'),
                    reason='explicit step-boundary checkpoint request'))
                return
            raise ValueError('Full epoch incomplete')
        # A restored DataLoader has already consumed the checkpointed prefix.
        # Verify the remaining IDs instead of claiming they were re-observed.
        expected=set(m['order'][resumed_steps*m['batch_size']:])
        if {m['order'][i] for i in train.delivered_indices if i<m['real_presentations']}!=expected:raise ValueError('Not all remaining source IDs consumed')
        policy.save_inference_weights(str(out/'hf_final'));p.save_pretrained(out/'hf_final')
        atomic(out/'sft_complete.json',dict(at=time.time(),mode=mode,steps=state.total_steps,
            unique_samples=len(expected),checkpoint=str(out/'checkpoints'),hf_final=str(out/'hf_final')))
    finally:
        if train is not None and hasattr(train,'close'):train.close()
        if policy is not None:policy.shutdown()
        ray.shutdown()


if __name__=='__main__':main()
