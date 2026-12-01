import torch
from pathlib import Path
"""Uninstrumented native ordered visual reduction control."""
import os
if os.environ.get('BLENDER_REFIT_AUDIT_DIR'):
    from img2blender.rl.sdk22.shared.refit_collective_audit import install as install_refit_audit
    install_refit_audit()
from img2blender.rl.sdk22.shared.fixed_fla_l2 import install as install_fixed_l2
install_fixed_l2()
import ray
from nemo_rl.models.policy.workers.megatron_policy_worker import MegatronPolicyWorkerImpl,get_runtime_env_for_policy_worker
class NativeFixedL2CPWorkerImpl(MegatronPolicyWorkerImpl):
    def stream_weights_via_ipc_zmq(self, buffer_size_bytes=0, kv_scales=None):
        if os.environ.get('IMG2BLENDER_CONTROLLER') != 'single_controller':
            return super().stream_weights_via_ipc_zmq(buffer_size_bytes, kv_scales)
        from img2blender.rl.sc.ipc_trace import IPCTrace
        owner = next(self.model.parameters()).device
        if owner.type != 'cuda':
            raise RuntimeError('IPC source model parameters must remain on their owning GPU')
        before = torch.cuda.current_device()
        torch.cuda.set_device(owner)
        trace = IPCTrace(Path(os.environ['BLENDER_RUN_ROOT']) / 'ipc_progress',
                         'source', self.rank, current_before=before,
                         owning_device=owner.index, address=self.get_zmq_address(),
                         buffer_size_bytes=buffer_size_bytes)
        self.maybe_init_zmq()
        trace.event('socket_bound')
        original = self.zmq_socket
        self.zmq_socket = trace.proxy(original)
        try:
            result = super().stream_weights_via_ipc_zmq(buffer_size_bytes, kv_scales)
            trace.event('completed')
            return result
        except BaseException as error:
            trace.data['error'] = repr(error)
            trace.event('failed')
            raise
        finally:
            self.zmq_socket = original

    def __init__(self,*args,**kwargs):
        from img2blender.rl.sdk22.compiler_cache import configure
        self._compiler_cache_receipt=configure('learner')
        from img2blender.rl.sdk22.reference_initialization import preserve_reference_rng
        parent=super().__init__
        with preserve_reference_rng(parent) as reference_rng:
            parent(*args,**kwargs)
        self._reference_rng_initialization=reference_rng
        self.install_layer_trace([])

    def blender_checkpoint_receipt(self):
        if os.environ.get('BLENDER_FULL_CHECKPOINT_AUDIT') == '1':
            from img2blender.rl.sdk22.shared.checkpoint_full_audit import full_worker_receipt
            from img2blender.rl.sdk22.receipts import normalized_receipt
            return normalized_receipt(self, full_worker_receipt(self))
        return super().blender_checkpoint_receipt()

    def install_layer_trace(self,selected):
        if hasattr(self,'_qualified_alignment_contract'):
            return self._qualified_alignment_contract
        # Configuration is part of the numerical contract, not just the patches.
        # Check actual modules, so a lost/ignored Bridge override cannot silently
        # restore FP32 beta and change the GDN recurrence at every layer.
        from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
        gates = [{"module": name, "gdn_gate_beta_in_fp32": module.config.gdn_gate_beta_in_fp32}
                 for name, module in self.model.named_modules() if isinstance(module, GatedDeltaNet)]
        if not gates or any(row['gdn_gate_beta_in_fp32'] is not False for row in gates):
            raise RuntimeError('Aligned SDK22 requires BF16 GDN write gates: ' + str(gates))
        from img2blender.rl.sdk22.shared.fixed_inductor_reductions import install
        from img2blender.rl.sdk22.shared.aligned_gdn_norm import install_norm_policy
        export_rounding={'enabled':False}
        if os.environ.get('BLENDER_NORM_EXPORT_ROUNDING')=='1':
            from img2blender.rl.sdk22.shared.native_norm_export_rounding import install as install_export_rounding
            export_rounding=install_export_rounding()
        from img2blender.rl.sdk22.shared.native_vision_ordered_tp_v2 import install as install_ordered
        from megatron.core import parallel_state as ps
        install();norm=install_norm_policy(self.model)
        from img2blender.rl.sdk22.canonical_gated_norm import install_native
        norm=install_native(self.model)
        from img2blender.rl.sdk22.shared.native_merger_semantics import install as install_semantics
        semantics=install_semantics(self.model) if ps.get_pipeline_model_parallel_rank()==0 else []
        ordered=install_ordered(self.model) if ps.get_pipeline_model_parallel_rank()==0 else {'skipped':'no visual stage'}
        from img2blender.rl.sdk22.shared.native_language_ordered_tp import install as install_language
        language=install_language(self.model)
        from img2blender.rl.sdk22.shared.native_cp_fullkv import install as install_cp
        cp=install_cp(self.model)
        from img2blender.rl.sdk22.sdk22_vision_gemm import install as install_vision_gemm
        vision_gemm=install_vision_gemm(self.model) if ps.get_pipeline_model_parallel_rank()==0 else {'skipped':'no visual stage'}
        self._qualified_alignment_contract=dict(norm_export_rounding=export_rounding,vision_gemm=vision_gemm,cp_contract=cp,language_contract=language,merger_semantics=semantics,norm_policy=norm,ordered_contract=ordered,scope='no tensor capture hooks',automatic_initialization=True)
        if os.environ.get('IMG2BLENDER_ATTENTION_PROFILE') == 'fa3':
            from img2blender.rl.sdk22.fa3.learner_attention import install as install_fa3
            self._qualified_alignment_contract['unified_fa3']=install_fa3(self.model)
        self._qualified_alignment_contract['configured_logprob_chunk_size']=self.cfg.get('logprob_chunk_size')
        self._qualified_alignment_contract['compiler_cache']=self._compiler_cache_receipt
        self._qualified_alignment_contract['reference_rng_initialization']=self._reference_rng_initialization
        self._qualified_alignment_contract['gdn_write_gates']=gates
        return self._qualified_alignment_contract
    def export_layer_trace(self,output):return {'captured':False,'scope':'uninstrumented control'}

    def init_collective(self,*args,**kwargs):
        # Actor imports may precede runtime environment installation. Check at
        # the actual RPC boundary rather than relying on import-time side effects.
        if not os.environ.get('BLENDER_REFIT_AUDIT_DIR'):
            raise RuntimeError('Aligned CP refit requires an explicit communication audit directory')
        if os.environ.get('BLENDER_REFIT_REQUIRE_UNIFORM_ENV')!='1':
            raise RuntimeError('Aligned CP refit requires uniform communication profile validation')
        from img2blender.rl.sdk22.shared.refit_collective_audit import install
        install()
        return super().init_collective(*args,**kwargs)

    def install_native_trace(self, selected):
        # Resolve custom operators inside the actor. Serializing their registry
        # objects in the remote class captures a thread lock and fails in Ray.
        from megatron.core import parallel_state
        from megatron.core.transformer.transformer_layer import TransformerLayer
        from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
        from megatron.bridge.training.utils.packed_seq_utils import get_packed_seq_cp_partition_indices
        from img2blender.rl.sdk22.shared.alignment_trace_ops import fingerprint_rows, capture_rows
        self.layer_trace_entries = {}
        self.layer_trace_handles = []
        self.layer_trace_raw_gdn = None
        self.layer_trace_selected = torch.tensor(selected, dtype=torch.int64, device='cuda')
        self.layer_trace_ranks = {
            'rank': torch.distributed.get_rank(),
            'tp': parallel_state.get_tensor_model_parallel_rank(),
            'cp': parallel_state.get_context_parallel_rank(),
            'pp': parallel_state.get_pipeline_model_parallel_rank(),
            'tp_size': parallel_state.get_tensor_model_parallel_world_size(),
            'cp_size': parallel_state.get_context_parallel_world_size(),
        }

        def before(module, args, kwargs, *, name):
            x = args[0] if args else kwargs['hidden_states']
            assert x.ndim == 3 and x.shape[1] == 1 and x.dtype == torch.bfloat16
            flat = x[:, 0, :]
            if name not in self.layer_trace_entries:
                packed = kwargs['packed_seq_params']
                assert packed is not None and packed.qkv_format == 'thd'
                physical = packed.cu_seqlens_q_padded
                if physical is None: physical = packed.cu_seqlens_q
                total = int(physical[-1].item())
                r = self.layer_trace_ranks
                ids = get_packed_seq_cp_partition_indices(
                    packed, total_tokens=total, cp_size=r['cp_size'], cp_rank=r['cp'],
                    device=x.device, cp_group=parallel_state.get_context_parallel_group())
                if module.config.sequence_parallel:
                    ids = ids.chunk(r['tp_size'])[r['tp']].contiguous()
                assert ids.numel() == flat.shape[0], (name, ids.numel(), flat.shape)
                self.layer_trace_entries[name] = dict(
                    global_ids=ids, local_ids=torch.arange(flat.shape[0],device=x.device),
                    digest=torch.full((flat.shape[0],3),-1,device=x.device,dtype=torch.int64),
                    selected=torch.full((len(selected),flat.shape[1]),float('nan'),device=x.device,dtype=x.dtype),
                    input_shape=list(x.shape), input_stride=list(x.stride()),
                    global_layer=module.layer_number, total_padded_tokens=total,
                    cu_seqlens=physical.detach().cpu())
            entry = self.layer_trace_entries[name]
            fingerprint_rows(flat, entry['local_ids'], entry['digest'])
            capture_rows(flat, entry['global_ids'], self.layer_trace_selected, entry['selected'])

        for name, module in self.model.named_modules():
            if isinstance(module, TransformerLayer) and 'language_model.decoder.layers.' in name:
                def hook(mod,args,kwargs,name=name): return before(mod,args,kwargs,name=name)
                self.layer_trace_handles.append(module.register_forward_pre_hook(hook,with_kwargs=True))
        assert self.layer_trace_handles
        return dict(**self.layer_trace_ranks, layers=len(self.layer_trace_handles),
                    norm_policy='late_round_export_weight', custom_backward=False)


    def export_native_trace(self, output):
        directory=Path(output);directory.mkdir(parents=True,exist_ok=True)
        rank=self.layer_trace_ranks['rank']
        rows={name:{k:(v.detach().cpu() if torch.is_tensor(v) else v)
                    for k,v in entry.items() if k!='local_ids'}
              for name,entry in self.layer_trace_entries.items()}
        path=directory/f'native_trace_rank_{rank}.pt'
        torch.save(dict(ranks=self.layer_trace_ranks, selected_ids=self.layer_trace_selected.cpu(),
                        layers=rows, scope='fingerprints locate differences, full logits remain gate'),path)
        if self.layer_trace_raw_gdn is not None:
            torch.save({k:(v.detach().cpu() if torch.is_tensor(v) else v)
                        for k,v in self.layer_trace_raw_gdn.items()},directory/'real_gdn_inputs.pt')
        return dict(rank=rank,path=str(path),layers=len(rows),raw_gdn=self.layer_trace_raw_gdn is not None)

    def install_visual_trace(self):
        raise RuntimeError('Diagnostic hooks are excluded from the migrated training entry')

    def export_visual_trace(self, output):
        raise RuntimeError('No diagnostic hooks are installed')


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))  # pragma: no cover
class NativeFixedL2CPWorker(NativeFixedL2CPWorkerImpl):
    pass
