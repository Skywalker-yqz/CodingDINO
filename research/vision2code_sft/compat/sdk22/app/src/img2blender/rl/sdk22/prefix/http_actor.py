"""V9 HTTP actor with the exact prefix barrier tested by the refit experiment."""
import os
import threading
import ray
from img2blender.rl.sdk22.sdk22_http_actor import SDK22HttpActorImpl, VllmAsyncGenerationWorkerImpl
from img2blender.rl.sdk22.sync_actor import SDK22SyncActorImpl
from img2blender.rl.sdk22.prefix.barrier import invalidate, validate_version


class PrefixHttpActorImpl(SDK22HttpActorImpl):
    def _create_engine(self, llm_kwargs):
        from img2blender.rl.sdk22.compiler_cache import configure
        self._compiler_cache_receipt=configure('http_actor')
        import sys
        if sys.executable != "/usr/local/bin/python" or sys.prefix != "/usr/local":
            raise RuntimeError(f"Serving interpreter isolation failed: {sys.executable}, {sys.prefix}")
        if self.cfg['vllm_cfg']['tensor_parallel_size'] != 4:
            raise ValueError('Qualified HTTP adapter requires TP4')
        self._admission_lock=threading.Lock()
        self._admitted_requests=0
        self._aligned_admission=False
        self._aligned_phase='uninitialized'
        self._aligned_pending=None
        self._aligned_active=False
        self._aligned_version=None
        from img2blender.rl.sdk22.dedicated_rollout import configure
        self._dedicated_resource_contract=configure(self)
        kwargs=dict(llm_kwargs)
        if kwargs.get('logits_processors'):
            raise ValueError('Production qualification forbids diagnostic logits processors')
        fa3 = os.environ.get('IMG2BLENDER_ATTENTION_PROFILE') == 'fa3'
        if not fa3 or os.environ.get('PREFIX_ENABLED') != '1':
            raise ValueError('Prefix candidate requires explicit FA3 and prefix profile')
        if self.cfg['vllm_cfg'].get('enable_prefix_caching') is not True:
            raise ValueError('Prefix must be explicit in the bound training recipe')
        kwargs.update(dtype='bfloat16',enforce_eager=False,
            attention_config={'backend':'FLASH_ATTN','flash_attn_version':3 if fa3 else 2},

            max_model_len=262144,block_size=256,max_num_seqs=8,max_num_batched_tokens=2048,
            enable_prefix_caching=True,mamba_cache_mode='align',enable_chunked_prefill=True,
            logprobs_mode='raw_logprobs',disable_custom_all_reduce=True,
            async_scheduling=False,mamba_ssm_cache_dtype='float32',
            additional_config={'gdn_prefill_backend':'triton'},
            worker_extension_cls='img2blender.rl.sdk22.prefix.worker.PrefixRefitWorker',
            compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE',
                'max_cudagraph_capture_size':2048,'cudagraph_capture_sizes':[1,2,4,8,2048]})
        from img2blender.rl.sdk22.engine_compat import normalize_engine_kwargs
        kwargs,mapped=normalize_engine_kwargs(kwargs)
        self._sdk22_engine_mappings=mapped
        return VllmAsyncGenerationWorkerImpl._create_engine(self, kwargs)

    async def aligned_begin(self, version):
        validate_version(version)
        with self._admission_lock:
            self._aligned_admission = False
            if self._admitted_requests:
                raise RuntimeError('Drain HTTP/direct requests before cache invalidation')
        if self._aligned_active or self._aligned_phase not in ('uninitialized', 'ready', 'failed'):
            raise RuntimeError('Cache reset requires a quiescent refit boundary')
        if self._aligned_version is not None and version <= self._aligned_version:
            raise ValueError('Weight versions must increase')
        try:
            cache = await invalidate(self.llm, version)
            prepared = await SDK22SyncActorImpl.aligned_begin(self, version)
            return dict(cache=cache, prepared=prepared)
        except BaseException:
            self._aligned_phase = 'failed'
            raise


@ray.remote
class PrefixHttpActor(PrefixHttpActorImpl):
    pass
