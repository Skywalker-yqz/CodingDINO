"""Candidate HTTP serving adapter sharing the qualified refit transaction.

No forced-token processor. Admit requests only after all replicas have published
and the controller explicitly releases this replica. Qualification is separate.
"""
import threading
import os
import ray
from img2blender.rl.sdk22.serving_dependencies import install_for_actor_definitions
_dependency_receipt=install_for_actor_definitions()
from nemo_rl.models.generation.vllm.vllm_worker_async import VllmAsyncGenerationWorkerImpl
from img2blender.rl.sdk22.sync_actor import SDK22SyncActorImpl
from img2blender.rl.sdk22.http_protocol_compat import adapt_http_setup
_compatible_http_setup=adapt_http_setup(VllmAsyncGenerationWorkerImpl._setup_vllm_openai_api_server)

class SDK22HttpActorImpl(VllmAsyncGenerationWorkerImpl):
    aligned_publish = SDK22SyncActorImpl.aligned_publish
    aligned_fingerprint = SDK22SyncActorImpl.aligned_fingerprint
    aligned_release = SDK22SyncActorImpl.aligned_release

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
        kwargs.update(dtype='bfloat16',enforce_eager=False,
            attention_config={'backend':'FLASH_ATTN','flash_attn_version':3 if fa3 else 2},

            max_model_len=262144,block_size=256,max_num_seqs=8,max_num_batched_tokens=2048,
            enable_prefix_caching=False,enable_chunked_prefill=True,
            logprobs_mode='raw_logprobs',disable_custom_all_reduce=True,
            async_scheduling=False,mamba_ssm_cache_dtype='float32',
            additional_config={'gdn_prefill_backend':'triton'},
            worker_extension_cls='img2blender.rl.sdk22.fa3.optimized_worker.OptimizedWorker' if fa3 else 'img2blender.rl.sdk22.serving.sync_worker.SDK22RefitWorker',
            compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE',
                'max_cudagraph_capture_size':2048,'cudagraph_capture_sizes':[1,2,4,8,2048]})
        from img2blender.rl.sdk22.engine_compat import normalize_engine_kwargs
        kwargs,mapped=normalize_engine_kwargs(kwargs)
        self._sdk22_engine_mappings=mapped
        return super()._create_engine(kwargs)

    def _admit(self):
        with self._admission_lock:
            if not self._aligned_admission or self._aligned_phase!='ready':
                return False
            self._admitted_requests+=1
            return True

    def _retire(self):
        with self._admission_lock:
            self._admitted_requests-=1
            assert self._admitted_requests>=0

    async def aligned_begin(self,version):
        with self._admission_lock:
            self._aligned_admission=False
            if self._admitted_requests:
                raise RuntimeError('Drain all HTTP and direct requests before refit')
        return await SDK22SyncActorImpl.aligned_begin(self,version)

    def _setup_vllm_openai_api_server(self,app):
        app=_compatible_http_setup(self,app)
        @app.middleware('http')
        async def aligned_admission(request,call_next):
            if not request.url.path.endswith(('/chat/completions','/completions','/responses')):
                return await call_next(request)
            if not self._admit():
                from img2blender.rl.sdk22.shared.http_rejection import reject_uncommitted_request
                return await reject_uncommitted_request(request)
            try:
                response=await call_next(request)
            except BaseException:
                self._retire()
                raise
            body=response.body_iterator
            async def counted_body():
                try:
                    async for chunk in body:
                        yield chunk
                finally:
                    self._retire()
            response.body_iterator=counted_body()
            return response
        return app

    async def generate_async(self,*args,**kwargs):
        if not self._admit():raise RuntimeError('Weights are not committed for generation')
        try:return await super().generate_async(*args,**kwargs)
        finally:self._retire()

    async def generate_text_async(self,*args,**kwargs):
        if not self._admit():raise RuntimeError('Weights are not committed for generation')
        try:return await super().generate_text_async(*args,**kwargs)
        finally:self._retire()

@ray.remote  # pragma: no cover
class SDK22HttpActor(SDK22HttpActorImpl):
    pass
