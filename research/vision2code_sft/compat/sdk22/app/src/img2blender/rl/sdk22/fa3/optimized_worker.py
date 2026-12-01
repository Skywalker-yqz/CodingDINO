"""Attention-backend-only comparison; visual encoder also uses FA3."""
import os
from img2blender.rl.sdk22.serving.sync_worker import SDK22RefitWorker
import img2blender.rl.sdk22.fa3.smallm as smallm
class OptimizedWorker(SDK22RefitWorker):
    def backend_audit(self):
        from img2blender.rl.sdk22.fa3.library_audit import audit
        library = audit()
        requested = 3
        rows = []
        for name, module in self.model_runner.model.named_modules():
            impl = getattr(module, 'impl', None)
            if impl is None or 'FlashAttention' not in type(impl).__name__:
                continue
            attrs = {key: value for key, value in vars(impl).items()
                     if ('version' in key or 'split' in key) and isinstance(value, (int, str, bool, type(None)))}
            rows.append(dict(name=name, implementation=type(impl).__name__, attributes=attrs))
        # Verify the actual layer implementation, not just the requested config.
        actual = [r['attributes']['vllm_flash_attn_version'] for r in rows
                  if 'vllm_flash_attn_version' in r['attributes']]
        assert actual and all(x == requested for x in actual), (requested, rows)
        assert not self.vllm_config.model_config.enforce_eager
        visual = [block.attn.attn._fa_version for block in self.model_runner.model.visual.blocks]
        assert visual and all(v == 3 for v in visual)
        return dict(library=library, smallm=smallm.audit(), requested=requested, layers=rows, visual_fa=visual,
                    fa3_adapter=__file__,common_module=__import__('img2blender.rl.sdk22.fa3.common', fromlist=['']).__file__,
                    graph_config=str(self.vllm_config.compilation_config),
                    scope='language AND vision FA3; no cache or MTP')

    def alignment_runtime_contract(self):
        result=super().alignment_runtime_contract()
        result['fa3_combination']=self.backend_audit()
        return result

# Install only inside the already opaque language-attention call boundary.
if os.environ.get('FA3_CONTRACT') == 'absolute128':
    import img2blender.rl.sdk22.serving.complete_contract as complete_contract
    from img2blender.rl.sdk22.fa3.common import serving_forward
    original_attention = complete_contract.original_attention
    def unified_attention(*args, **kw):
        if args or kw.get('fa_version') != 3 or kw.get('block_table') is None:
            return original_attention(*args, **kw)
        kw = dict(kw)
        assert kw.pop('fa_version') == 3
        window = kw.pop('window_size', None)
        assert window is None or tuple(window) == (-1,-1)
        for key in ('alibi_slopes','q_v','s_aux','mask_mod','aux_tensors','output_scale','cp_tot_seqused_k','dynamic_causal'):
            assert kw.pop(key,None) is None, key
        for key in ('dropout_p','softcap','return_attn_probs','return_softmax_lse','cp_rank'):
            assert not kw.pop(key,0), key
        assert kw.pop('cp_world_size',1) == 1
        kw.pop('deterministic',None)
        return serving_forward('absolute128', **kw)
    complete_contract.original_attention = unified_attention
