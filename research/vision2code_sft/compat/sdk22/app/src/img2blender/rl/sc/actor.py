"""Native SC pause/keep/sleep lifecycle with the existing BF16 FA3 kernels.

Candidate only: requires real multimodal partial/refit/Graph qualification.
No drain-only assertions are removed from the synchronous implementation.
"""

import os
import sys
import uuid
from pathlib import Path

import ray

from img2blender.rl.sdk22.serving_dependencies import install_for_actor_definitions

install_for_actor_definitions()
from nemo_rl.models.generation.vllm.vllm_worker_async import VllmAsyncGenerationWorkerImpl
from img2blender.rl.sdk22.http_protocol_compat import adapt_http_setup

_http_setup = adapt_http_setup(VllmAsyncGenerationWorkerImpl._setup_vllm_openai_api_server)


class PartialHttpActorImpl(VllmAsyncGenerationWorkerImpl):
    def _create_engine(self, llm_kwargs):
        from img2blender.rl.sdk22.compiler_cache import configure
        from img2blender.rl.sdk22.engine_compat import normalize_engine_kwargs
        from img2blender.rl.sc.partial_sleep import validate_runtime

        validate_runtime()  # Fail before model loading, not at the first pause.
        configure("sc_http")
        if sys.executable != "/usr/local/bin/python" or sys.prefix != "/usr/local":
            raise RuntimeError("SC serving must use the isolated system PPU interpreter")
        if self.cfg["vllm_cfg"]["tensor_parallel_size"] != 4:
            raise ValueError("SC candidate requires qualified TP4")
        if os.environ.get("PREFIX_ENABLED") != "1" or os.environ.get("IMG2BLENDER_ATTENTION_PROFILE") != "fa3":
            raise ValueError("Explicit FA3/prefix profile required")
        if not self.cfg["colocated"]["enabled"]:
            from img2blender.rl.sdk22.dedicated_rollout import configure as dedicated
            dedicated(self)
        else:
            # NeMo's fraction is already per GPU/bundle. Dividing it by TP a
            # second time lets old Ray pack multiple inner TP ranks on one GPU,
            # which fails PCCL init. Reserve the same half GPU as the learner's
            # complementary group, one inner worker per explicit bundle.
            if self.fraction_of_gpus != 0.5:
                raise ValueError("Colocated GRPO requires two half-GPU worker groups")
            os.environ["VLLM_RAY_PER_WORKER_GPUS"] = str(self.fraction_of_gpus)
        # Colocation keeps the framework's fractional placement and native IPC.
        # Its physical GPU ownership must be checked before qualifying the mode.
        self._sc_transaction = None
        self._sc_published = None
        kwargs = dict(llm_kwargs)
        if kwargs.get("logits_processors"):
            raise ValueError("Diagnostic forced-token processors are not a training mode")
        kwargs.update(dtype="bfloat16", enforce_eager=False,
            attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 3},
            max_model_len=262144, block_size=256, max_num_seqs=8,
            max_num_batched_tokens=2048, enable_prefix_caching=True,
            mamba_cache_mode="align", enable_chunked_prefill=True,
            logprobs_mode="raw_logprobs", disable_custom_all_reduce=True,
            async_scheduling=False, mamba_ssm_cache_dtype="float32",
            additional_config={"gdn_prefill_backend": "triton"},
            worker_extension_cls="img2blender.rl.sc.worker.PartialRefitWorker",
            compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE",
                "max_cudagraph_capture_size": 2048,
                "cudagraph_capture_sizes": [1, 2, 4, 8, 2048]})
        kwargs, self._sc_engine_mappings = normalize_engine_kwargs(kwargs)
        return super()._create_engine(kwargs)

    def _setup_vllm_openai_api_server(self, app):
        return _http_setup(self, app)

    async def sleep_async(self):
        # Initial colocated setup uses ordinary sleep before constructing the
        # learner. Invalidate canonical GDN buffers while their CuMem mappings
        # still exist; the later refit pause must reuse this transaction.
        await self.pause_generation_async(clear_cache=True)
        return await super().sleep_async()

    async def sleep_for_partial_rollout_async(self):
        import gc
        import torch
        from img2blender.rl.sc.partial_sleep import sleep_preserving_requests

        kept = await sleep_preserving_requests(self)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"PARTIAL_ROLLOUT_SLEEP kept_requests={kept}", flush=True)
        return True

    async def pause_generation_async(self, *, clear_cache):
        if not clear_cache:
            raise ValueError("Partial refit must invalidate weight-dependent caches")
        # Colocated finish_generation and refit may pause the same boundary twice.
        if self._sc_transaction is not None:
            return True
        await super().pause_generation_async(clear_cache=True)
        transaction = uuid.uuid4().hex
        rows = await self.llm.collective_rpc("prepare_partial_refit", args=(transaction,))
        if len(rows) != 4 or any(r["transaction"] != transaction or r["phase"] != "prepared" for r in rows):
            raise RuntimeError("Incomplete partial-cache reset acknowledgement")
        self._sc_transaction = transaction
        self._sc_published = None
        return True

    async def prepare_sc_publish(self, version, output):
        from img2blender.storage import write_json

        if self._sc_transaction is None:
            raise RuntimeError("Refit has no completed native keep/reset transaction")
        rows = await self.llm.collective_rpc("publish_partial_refit", args=(self._sc_transaction, version))
        if len(rows) != 4 or any(r["published"] != version or r["phase"] != "ready" for r in rows):
            raise RuntimeError("Incomplete native weight load")
        report = dict(version=version,
            weights=await self.llm.collective_rpc("audit_loaded_weights"),
            runtime=await self.llm.collective_rpc("alignment_runtime_contract"),
            devices=await self.llm.collective_rpc("physical_device_audit"),
            transaction=self._sc_transaction)
        write_json(Path(output), report)
        self._sc_published = version
        return {"path": output, "version": version}

    async def set_rollout_weight_version(self, version):
        if self._sc_published != version:
            raise RuntimeError("Cannot stamp an unverified weight version")
        await super().set_rollout_weight_version(version)

    async def resume_generation_async(self):
        if self._sc_published is None or self._sc_published != self._rollout_weight_version:
            raise RuntimeError("Do not resume before all-replica publication")
        result = await super().resume_generation_async()
        self._sc_transaction = None
        return result


@ray.remote  # pragma: no cover
class PartialHttpActor(PartialHttpActorImpl):
    pass
