"""Opt-in bounded, ungrouped FP32 gradient reduce-scatter for PPU.

Preserve MCore's checks, scaling, sharding and lifecycle. Only its gradient
communication transport is replaced; parameter all-gather and model arithmetic
remain unchanged. Each send buffer contains the same slice of every DP shard.
"""
from contextlib import contextmanager
import os
import threading

ACTIVE = threading.local()
MAX_PACKED_ELEMENTS = 16 * 1024 * 1024
HOST_GROUP = None


def phase_fence():
    """Do not let an early rank start another GPU communicator's phase."""
    import torch
    import torch.distributed as dist
    torch.cuda.synchronize()
    if HOST_GROUP is not None:
        dist.barrier(group=HOST_GROUP)


class CompletedWork:
    def wait(self):
        return None


def chunked_reduce_scatter(output, source, *, group, op, max_packed_elements=MAX_PACKED_ELEMENTS):
    import torch
    import torch.distributed as dist
    world = dist.get_world_size(group)
    if source.dtype != torch.float32 or output.dtype != torch.float32:
        raise RuntimeError('Safe gradient transport requires FP32 reduction')
    if not source.is_contiguous() or not output.is_contiguous() or source.numel() != output.numel()*world:
        raise RuntimeError('Unexpected reduce-scatter layout')
    shard = output.numel()
    chunk = max_packed_elements // world
    if chunk < 1: raise RuntimeError('Communication workspace is smaller than world size')
    x, y = source.view(-1), output.view(-1)
    for start in range(0, shard, chunk):
        size = min(chunk, shard-start)
        # Independent workspace also avoids the vendor grouped-RS alias path.
        packed = torch.cat([x[r*shard+start:r*shard+start+size] for r in range(world)])
        received = torch.empty(size, device=source.device, dtype=torch.float32)
        dist.reduce_scatter_tensor(received, packed, op=op, group=group)
        # Complete this DP operation before a different group/next buffer can
        # enter; no asynchronous Work handle or giant workspace is retained.
        torch.cuda.synchronize()
        y[start:start+size].copy_(received)
    return CompletedWork()


def install():
    global HOST_GROUP
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from megatron.core.distributed import param_and_grad_buffer as module
    from megatron.core.distributed import distributed_data_parallel as ddp_module
    from megatron.core.distributed import finalize_model_grads as final_module
    if getattr(module._ParamAndGradBucketGroup.start_grad_sync, '_ppu_bounded_gradient_transport', False):
        return dict(already_installed=True)
    original_start = module._ParamAndGradBucketGroup.start_grad_sync
    original_manager = module._coalescing_manager
    original_reduce = module.dist_reduce_scatter_func
    phase_fences = os.environ.get('BLENDER_GRAD_PHASE_FENCES', '0') == '1'
    HOST_GROUP = dist.new_group(backend='gloo', timeout=timedelta(seconds=600)) if phase_fences else None

    @contextmanager
    def independent_manager(group, async_ops=False, **kwargs):
        if not getattr(ACTIVE, 'gradient_sync', False):
            with original_manager(group, async_ops=async_ops, **kwargs) as cm:
                yield cm
            return
        if kwargs: raise RuntimeError('Unsupported grouped gradient options')
        yield CompletedWork()

    def reduce(output, source, op=None, group=None, async_op=False, **kwargs):
        if not getattr(ACTIVE, 'gradient_sync', False):
            return original_reduce(output, source, op=op, group=group, async_op=async_op, **kwargs)
        if kwargs: raise RuntimeError('Unsupported gradient reduce-scatter arguments')
        return chunked_reduce_scatter(output, source, group=group,
            op=op if op is not None else torch.distributed.ReduceOp.SUM)

    def start(self, *args, **kwargs):
        cfg = self.ddp_config
        if kwargs.get('force_all_reduce', args[0] if args else False):
            raise RuntimeError('Forced all-reduce requires its original transport')
        if not cfg.use_distributed_optimizer or cfg.num_distributed_optimizer_instances != 1:
            raise RuntimeError('This gradient transport requires one distributed optimizer instance')
        if getattr(cfg, 'reduce_scatter_with_fp32_accumulation', False):
            raise RuntimeError('Do not replace a custom FP32-accumulation primitive')
        old = getattr(ACTIVE, 'gradient_sync', False)
        ACTIVE.gradient_sync = True
        try:
            return original_start(self, *args, **kwargs)
        finally:
            ACTIVE.gradient_sync = old

    start._ppu_bounded_gradient_transport = True
    module._coalescing_manager = independent_manager
    module.dist_reduce_scatter_func = reduce
    module._ParamAndGradBucketGroup.start_grad_sync = start
    original_ddp_start = ddp_module.DistributedDataParallel.start_grad_sync
    def ddp_start(self, *args, **kwargs):
        phase_fence()
        result = original_ddp_start(self, *args, **kwargs)
        phase_fence()
        return result
    if phase_fences:
        ddp_module.DistributedDataParallel.start_grad_sync = ddp_start
    # These helpers are called unconditionally on every rank by finalize.
    # Their *internal* GPU communicator membership is conditional, so fence at
    # the helper boundary rather than wrapping conditional individual ops.
    import importlib
    final_module = importlib.import_module('megatron.core.distributed.finalize_model_grads')
    for name in ('_allreduce_non_tensor_model_parallel_grads',
                 '_allreduce_word_embedding_grads', '_allreduce_position_embedding_grads'):
        original = getattr(final_module, name)
        def fenced(*args, _original=original, **kwargs):
            phase_fence()
            result = _original(*args, **kwargs)
            phase_fence()
            return result
        if phase_fences:
            setattr(final_module, name, fenced)
    return dict(installed=True, max_workspace_bytes=MAX_PACKED_ELEMENTS*4,
                reduction_dtype='float32', grouped_gradient_transport=False,
                parameter_all_gather_unchanged=True,
                phase_fence='CPU Gloo all ranks' if phase_fences else 'none',
                independent_output_workspace=True)
