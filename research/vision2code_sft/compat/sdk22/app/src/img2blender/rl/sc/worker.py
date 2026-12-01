"""Partial-aware transaction, isolated from the qualified drain-only worker.

Native keep/prefix-reset must complete first. Every retained canonical request
must recompute or reuse a proven same-new-version prefix after a refit.
"""

import torch

from img2blender.rl.sdk22.prefix import state as prefix
from img2blender.rl.sdk22.prefix.worker import PrefixRefitWorker
from img2blender.rl.sdk22.serving import sync_worker
from nemo_rl.models.generation.vllm.vllm_backend import VllmInternalWorkerExtension


from img2blender.rl.sc.cache_epoch import PrefixEpoch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

EPOCH = PrefixEpoch()
RECOMPUTE = set()
_prepare = prefix.PrefixSlots.prepare


def prepare(self, scheduled, finished=(), version=""):
    for request, position in scheduled.items():
        if request in RECOMPUTE:
            EPOCH.verify(prefix.state.RUNNER.requests[request], position, version)
    result = _prepare(self, scheduled, finished, version)
    RECOMPUTE.difference_update(scheduled)
    RECOMPUTE.difference_update(finished)
    return result


prefix.PrefixSlots.prepare = prepare

_execute_model = GPUModelRunner.execute_model

def execute_model(self, scheduler_output, *args, **kwargs):
    result = _execute_model(self, scheduler_output, *args, **kwargs)
    # Record only successful execution, never allocation or scheduling intent.
    # PP1 and async_scheduling=False preserve the native stream ordering.
    if RECOMPUTE:
        for rid, count in scheduler_output.num_scheduled_tokens.items():
            request = self.requests[rid]
            EPOCH.complete(request, int(request.num_computed_tokens) + int(count),
                           prefix.state.VERSION)
    else:
        EPOCH.rows.clear()
    return result

GPUModelRunner.execute_model = execute_model


class PartialRefitWorker(PrefixRefitWorker):
    def _load_weights(self, weights):
        trace = getattr(self, '_sc_ipc_trace', None)
        batch = trace.data['received_batches'] if trace is not None else 0
        observed = trace is not None and trace.milestone(batch)
        prefix = 'first' if batch == 1 else f'batch_{batch}'
        if observed:
            trace.data.setdefault('batch_key_samples', {})[str(batch)] = [name for name, _ in weights]
            trace.event(prefix + '_load_started')
        result = super()._load_weights(weights)
        if observed:
            trace.event(prefix + '_load_returned')
        return result

    def _synchronize_before_ipc_data_ack(self):
        trace = getattr(self, '_sc_ipc_trace', None)
        batch = trace.data['received_batches'] if trace is not None else 0
        observed = trace is not None and trace.milestone(batch)
        prefix = 'first' if batch == 1 else f'batch_{batch}'
        if observed:
            trace.event(prefix + '_fence_started')
        result = super()._synchronize_before_ipc_data_ack()
        if observed:
            trace.event(prefix + '_fence_returned')
        return result

    def prepare_partial_refit(self, transaction):
        gate = sync_worker._GATE
        if gate["phase"] != "ready" or not transaction:
            raise RuntimeError("Duplicate or invalid partial refit transaction")
        if self.model_runner.encoder_cache:
            raise RuntimeError("Native scheduler/encoder invalidation must finish first")
        gate.update(phase="preparing", pending=transaction)
        EPOCH.reset()
        try:
            slots = getattr(self.model_runner, "_request_block_slots", None)
            RECOMPUTE.update(self.model_runner.requests)
            if slots is not None:
                RECOMPUTE.update(slots.entries)
                slots.invalidate_for_weight_update(quiescent=True)
            else:
                for layer in prefix.state.LAYERS.values():
                    for slot in range(layer._request_blocks.capacity):
                        layer._request_blocks.reset(slot)
            prefix.PENDING.clear()
            torch.cuda.synchronize()
            gate["phase"] = "prepared"
        except BaseException:
            gate["phase"] = "failed"
            raise
        return dict(transaction=transaction, phase="prepared",
                    retained_requests=sorted(RECOMPUTE), recompute_from_zero=True)

    def update_weights_via_ipc_zmq(self):
        import os
        from pathlib import Path
        from img2blender.rl.sc.ipc_trace import IPCTrace
        gate = sync_worker._GATE
        if gate["phase"] != "prepared":
            raise RuntimeError("Prepare before IPC transfer")
        gate["phase"] = "loading"
        torch.cuda.set_device(self.device)
        trace = IPCTrace(Path(os.environ["BLENDER_RUN_ROOT"]) / "ipc_progress",
                         "receiver", self.rank, owning_device=self.device.index,
                         address=self.get_zmq_address())
        self.maybe_init_zmq()
        original = self.zmq_socket
        self.zmq_socket = trace.proxy(original)
        self._sc_ipc_trace = trace
        import nemo_rl.models.generation.vllm.vllm_backend as backend
        rebuild = backend.rebuild_cuda_tensor_from_ipc

        def traced_rebuild(*args, **kwargs):
            batch = trace.data['received_batches']
            observed = trace.milestone(batch)
            prefix = 'first' if batch == 1 else f'batch_{batch}'
            if observed:
                trace.event(prefix + '_ipc_open_started')
            result = rebuild(*args, **kwargs)
            if observed:
                trace.event(prefix + '_ipc_open_returned')
            return result

        backend.rebuild_cuda_tensor_from_ipc = traced_rebuild
        try:
            result = VllmInternalWorkerExtension.update_weights_via_ipc_zmq(self)
            if result is not True:
                raise RuntimeError("No positive native IPC load acknowledgement")
            torch.cuda.synchronize()
            gate["phase"] = "loaded"
            trace.event("completed")
            return True
        except BaseException as error:
            gate["phase"] = "failed"
            trace.data["error"] = repr(error)
            trace.event("failed")
            raise
        finally:
            self.zmq_socket = original
            backend.rebuild_cuda_tensor_from_ipc = rebuild
            del self._sc_ipc_trace

    def publish_partial_refit(self, transaction, version):
        from img2blender.rl.sdk22.prefix.barrier import validate_version

        validate_version(version)
        gate = sync_worker._GATE
        if gate["phase"] != "loaded" or gate["pending"] != transaction:
            raise RuntimeError("Publish requires this transaction's positive load ACK")
        if gate["published"] is not None and version <= gate["published"]:
            raise RuntimeError("Weight version must increase")
        prefix.state.VERSION = f"sc-partial-{version}"
        EPOCH.publish(prefix.state.VERSION)
        gate.update(phase="ready", published=version, pending=None)
        return self.aligned_refit_status()
