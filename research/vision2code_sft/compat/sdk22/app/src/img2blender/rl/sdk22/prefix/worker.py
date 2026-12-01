"""Isolated candidate: native collective refit plus qualified prefix state."""
from img2blender.rl.sdk22.prefix import state as prefix
from img2blender.rl.sdk22.serving.sync_worker import SDK22RefitWorker


class PrefixRefitWorker(prefix.PrefixWorker):
    def authorize_prefix_refit(self, version):
        from img2blender.rl.sdk22.prefix.barrier import validate_version
        validate_version(version)
        assert prefix.ENABLED
        assert not self.model_runner.requests, 'Native requests must be drained'
        assert not self.model_runner.encoder_cache, 'Reset through engine first'
        assert not prefix.PENDING, 'Unrestored cache request remains'
        self._prefix_refit_authorized = version
        prefix.event('engine_cache_invalidated', version=version)
        return dict(version=version, drained=True)

    def begin_aligned_refit(self, version):
        if getattr(self, '_prefix_refit_authorized', None) != version:
            raise RuntimeError('Engine-level prefix/encoder reset required before refit')
        self._prefix_refit_authorized = None
        # Reuse the native transport gate, canonical owner invalidation and
        # positive collective ACK checks; no fake update or alternate transport.
        result = SDK22RefitWorker.begin_aligned_refit(self, version)
        prefix.event('refit_prepared', version=version)
        return result

    def publish_aligned_refit(self, version):
        result = super().publish_aligned_refit(version)
        prefix.event('refit_published', version=version, state_version=prefix.state.VERSION)
        return result

    def prefix_refit_audit(self):
        from vllm.distributed import get_tensor_model_parallel_rank
        return dict(rank=get_tensor_model_parallel_rank(), events=list(prefix.EVENTS),
                    pending=dict(prefix.PENDING), status=self.aligned_refit_status(),
                    enabled=prefix.ENABLED,
                    cache_mode=self.vllm_config.cache_config.mamba_cache_mode)

    def physical_device_audit(self):
        import os
        import socket
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank
        props=torch.cuda.get_device_properties(torch.cuda.current_device())
        return dict(host=socket.gethostname(),uuid=str(props.uuid),
                    rank=get_tensor_model_parallel_rank(),pid=os.getpid())
