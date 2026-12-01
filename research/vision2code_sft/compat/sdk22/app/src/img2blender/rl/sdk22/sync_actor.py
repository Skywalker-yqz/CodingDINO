"""Isolated no-HTTP actor for actual NeMo collective refit qualification."""
import json
from pathlib import Path
import ray
from nemo_rl.models.generation.vllm.vllm_worker_async import VllmAsyncGenerationWorkerImpl

class SDK22SyncActorImpl(VllmAsyncGenerationWorkerImpl):
    def _create_engine(self, llm_kwargs):
        from img2blender.rl.sdk22.replay_tokens import ForceCapturedTokens
        if self.cfg['vllm_cfg'].get('expose_http_server'):
            raise RuntimeError('Qualification actor forbids uncontrolled HTTP admission')
        self._aligned_admission = False
        self._aligned_phase = 'uninitialized'
        self._aligned_pending = None
        self._aligned_active = False
        self._aligned_version = None
        kwargs=dict(llm_kwargs)
        kwargs.update(dtype='bfloat16',enforce_eager=False,
            attention_config={'backend':'FLASH_ATTN','flash_attn_version':2},

            max_model_len=262144,block_size=256,max_num_seqs=8,max_num_batched_tokens=2048,
            enable_prefix_caching=False,enable_chunked_prefill=True,
            logprobs_mode='raw_logprobs',disable_custom_all_reduce=True,
            async_scheduling=False,mamba_ssm_cache_dtype='float32',
            additional_config={'gdn_prefill_backend':'triton'},
            worker_extension_cls='img2blender.rl.sdk22.serving.sync_worker.SDK22RefitWorker',
            logits_processors=[ForceCapturedTokens],
            compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE',
                'max_cudagraph_capture_size':2048,'cudagraph_capture_sizes':[1,2,4,8,2048]})
        return super()._create_engine(kwargs)

    async def aligned_begin(self,version):
        if isinstance(version,bool) or not isinstance(version,int) or version<0:
            raise ValueError('Nonnegative integer weight version required')
        if self._aligned_active or self._aligned_phase not in ('uninitialized','ready','failed'):
            raise RuntimeError('Cannot overlap a probe or pending refit')
        self._aligned_admission=False
        self._aligned_pending=version
        self._aligned_phase='preparing'
        try:
            result=await self.llm.collective_rpc('begin_aligned_refit',args=(version,))
            if len(result)!=4 or not all(r['phase']=='prepared' and r['pending']==version for r in result):
                raise RuntimeError('Not all TP ranks prepared')
            self._aligned_phase='prepared'
            return result
        except BaseException:
            self._aligned_phase='failed'
            raise

    async def aligned_publish(self,version):
        if isinstance(version,bool) or not isinstance(version,int) or version<0:
            raise ValueError('Nonnegative integer weight version required')
        if self._aligned_admission or self._aligned_phase!='prepared' or version!=self._aligned_pending:
            raise RuntimeError('Only the closed pending transaction can publish')
        self._aligned_phase='publishing'
        try:
            result=await self.llm.collective_rpc('publish_aligned_refit',args=(version,))
            if len(result)!=4 or not all(r['phase']=='ready' and r['published']==version for r in result):
                raise RuntimeError('Not all TP ranks published')
            self._aligned_version=version
            self._aligned_phase='published'
            return result
        except BaseException:
            self._aligned_phase='failed'
            raise

    async def aligned_fingerprint(self,output):
        if self._aligned_admission or self._aligned_phase!='published':
            raise RuntimeError('Fingerprint a published version before opening admission')
        result={'weights':await self.llm.collective_rpc('audit_loaded_weights'),
                'runtime':await self.llm.collective_rpc('alignment_runtime_contract'),
                'version':self._aligned_version}
        Path(output).write_text(json.dumps(result,indent=2))
        return {'path':output,'version':self._aligned_version}

    async def aligned_release(self,version):
        if isinstance(version,bool) or not isinstance(version,int) or version<0:
            raise ValueError('Nonnegative integer weight version required')
        if self._aligned_phase!='published' or version!=self._aligned_pending or version!=self._aligned_version:
            raise RuntimeError('Release does not match the acknowledged pending transaction')
        self._rollout_weight_version=version
        self._aligned_phase='ready'
        self._aligned_pending=None
        self._aligned_admission=True
        return version

    async def generate_async(self,*args,**kwargs):
        raise RuntimeError('Use immutable aligned_probe in this qualification actor')

    async def generate_text_async(self,*args,**kwargs):
        raise RuntimeError('Use immutable aligned_probe in this qualification actor')

    async def aligned_probe(self,archive,request_id,turn,output,version):
        if isinstance(version,bool) or not isinstance(version,int) or version<0:
            raise ValueError('Nonnegative integer weight version required')
        if self._aligned_phase!='ready' or not self._aligned_admission or version!=self._aligned_version or self._aligned_active:
            raise RuntimeError('Probe admission/version invalid')
        import torch
        from transformers import AutoProcessor
        from vllm import SamplingParams
        from nemo_rl.environments.nemo_gym_multimodal import _index_per_turn_images
        self._aligned_active=True
        try:
            data=json.loads((Path(archive)/(request_id+'.json')).read_text())
            caps=[x for x in data['response']['output'] if x.get('generation_token_ids')]
            cap=caps[turn];prompt=cap['prompt_token_ids'];tokens=cap['generation_token_ids']
            indexed=_index_per_turn_images(data['response']['output'],data['initial_input'])
            imgs=[im for group in indexed[:turn+1] for im in group]
            processor=AutoProcessor.from_pretrained(self.cfg['model_name'],max_pixels=262144)
            compact=[t for i,t in enumerate(prompt) if t!=processor.image_token_id or i==0 or prompt[i-1]!=t]
            params=SamplingParams(max_tokens=len(tokens),temperature=1.0,top_p=1.0,top_k=-1,
                ignore_eos=True,logprobs=0,extra_args={'forced_tokens':tokens})
            final=None
            async for item in self.llm.generate({'prompt_token_ids':compact,'multi_modal_data':{'image':imgs}},params,request_id=f'aligned-v{version}-{request_id}'):
                final=item
            assert final is not None and final.finished
            assert final.prompt_token_ids==prompt and final.outputs[0].token_ids==tokens
            lp=torch.tensor([d[t].logprob for d,t in zip(final.outputs[0].logprobs,tokens,strict=True)])
            assert torch.isfinite(lp).all()
            mm=processor.image_processor(images=imgs,return_tensors='pt')
            target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'logprobs':lp,'input_ids':torch.tensor(prompt+tokens),
                'pixel_values':mm['pixel_values'],'image_grid_thw':mm['image_grid_thw'],
                'weight_version':version},target)
            return {'path':str(target),'tokens':len(tokens),'weight_version':version,
                'worker_status':await self.llm.collective_rpc('aligned_refit_status')}
        finally:
            self._aligned_active=False

@ray.remote  # pragma: no cover
class SDK22SyncActor(SDK22SyncActorImpl):
    pass
