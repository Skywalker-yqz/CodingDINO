"""Same captured pre-L2 operands: direct/compiled layouts and core replay."""
import inspect
import os
from pathlib import Path


def run(native_directory, rollout_directory):
    import torch
    from img2blender.rl.sdk22.shared.native_gpu_isolation import acquire
    from img2blender.rl.sdk22.shared.fixed_fla_l2 import install
    from img2blender.storage import write_json

    out = Path(os.environ['BLENDER_RUN_ROOT'])
    locks = acquire(1,out/'gpu_isolation.json')
    assert locks is not None
    torch.set_num_threads(2)
    install()
    from fla.modules.l2norm import l2norm
    import importlib
    l2module = importlib.import_module('fla.modules.l2norm')
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    rows = []
    for path in sorted((native_directory/'layer_trace').glob('native_components_*.pt')):
        native = torch.load(path,map_location='cpu',weights_only=True)
        m = native['metadata']
        if not native['tensors']:
            continue
        source = native['tensors']
        reference = torch.load(rollout_directory/'layer_trace'/f"rollout_components_{m['tp']}.pt",
                               map_location='cpu',weights_only=True)['tensors']
        n = 7376
        tensors = {k:v.cuda() for k,v in source.items()}
        cp = m['cp']
        rawq,rawk = tensors['raw_q'],tensors['raw_k']
        h,d = rawq.shape[-2:]
        rq = reference['raw_q'][:n].reshape(1,n,h*2,d).cuda()
        rk = reference['raw_k'][:n].reshape(1,n,h*2,d).cuda()
        assert torch.equal(rawq[:,:n],rq[:,:,cp*h:(cp+1)*h])
        assert torch.equal(rawk[:,:n],rk[:,:,cp*h:(cp+1)*h])
        joined = torch.cat((rawq,rawk),dim=2).contiguous()
        compiled = torch.compile(lambda x:l2norm(x),dynamic=True)
        with torch.no_grad():
            direct = l2norm(joined)
            built = compiled(joined)
            direct_q,direct_k = l2norm(rq),l2norm(rk)
        expected_native = torch.cat((source['q'][:,:,::3],source['k'][:,:,::3]),dim=2).cuda()
        def stats(a,b):
            delta=(a.float()-b.float()).abs()
            return dict(max_abs=float(delta.max()),different_elements=int((a!=b).sum()))
        result = dict(metadata=m,raw_operands_identical=True,
            direct_vs_native=stats(direct,expected_native),
            compiled_vs_native=stats(built,expected_native),
            direct_vs_compiled=stats(direct,built),
            direct_q_vs_rollout=stats(direct_q,reference['q'][:n].reshape_as(rq).cuda()),
            direct_k_vs_rollout=stats(direct_k,reference['k'][:n].reshape_as(rk).cuda()))
        write_json(out/'l2_forward_first.json',dict(scope='forward operator controls only',result=result))
        from img2blender.rl.sdk22.shared.opaque_gdn_l2 import l2norm as opaque_norm
        opaque_compiled=torch.compile(lambda x:opaque_norm(x),dynamic=True)
        with torch.no_grad():
            result['opaque_direct_vs_direct']=stats(opaque_norm(joined),direct)
            result['opaque_compiled_vs_direct']=stats(opaque_compiled(joined),direct)
        x1=joined.detach().clone().requires_grad_()
        x2=joined.detach().clone().requires_grad_()
        dy=torch.ones_like(x1)
        d1=torch.autograd.grad(l2norm(x1),x1,dy)[0]
        d2=torch.autograd.grad(opaque_norm(x2),x2,dy)[0]
        result['opaque_backward_vs_existing']=stats(d1,d2)
        result['opaque_backward_finite']=bool(torch.isfinite(d2).all())
        x3=joined.detach().clone().requires_grad_()
        d3=torch.autograd.grad(opaque_compiled(x3),x3,dy)[0]
        result['opaque_compiled_backward_vs_existing']=stats(d1,d3)
        result['opaque_compiled_backward_finite']=bool(torch.isfinite(d3).all())
        graph_input=joined.clone()
        for _ in range(3):graph_result=l2norm(graph_input)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): graph_result=l2norm(graph_input)
        graph.replay();torch.cuda.synchronize()
        result['graph_vs_direct']=stats(graph_result,direct)
        for _ in range(3):opaque_graph_result=opaque_norm(graph_input)
        torch.cuda.synchronize()
        opaque_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(opaque_graph): opaque_graph_result=opaque_norm(graph_input)
        opaque_graph.replay();torch.cuda.synchronize()
        result['opaque_graph_vs_direct']=stats(opaque_graph_result,direct)
        write_json(out/'l2_boundary_first.json',dict(scope='L2-only controls; core replay pending',
                                                    runtime=os.sys.executable,result=result))

        args={k:tensors[k] for k in ('q','k','v','g','beta','cu_seqlens') if k in tensors}
        with torch.no_grad():
            original,_=chunk_gated_delta_rule(**args,use_qk_l2norm_in_kernel=False)
            result['core_original_replay']=stats(original,tensors['core_output'])
            fixed_q = args['q'].clone();fixed_k=args['k'].clone()
            fixed_q[:,:n] = direct_q[:,:,cp*h:(cp+1)*h].repeat_interleave(3,dim=2)
            fixed_k[:,:n] = direct_k[:,:,cp*h:(cp+1)*h].repeat_interleave(3,dim=2)
            corrected,_=chunk_gated_delta_rule(**dict(args,q=fixed_q,k=fixed_k),use_qk_l2norm_in_kernel=False)
            desired=reference['core_output'][:n].reshape(1,n,-1,d).cuda()
            desired=desired[:,:,cp*corrected.shape[2]:(cp+1)*corrected.shape[2]]
            result['corrected_core_vs_rollout']=stats(corrected[:,:n],desired)
        checks=('opaque_direct_vs_direct','opaque_compiled_vs_direct','opaque_backward_vs_existing',
                'opaque_compiled_backward_vs_existing','graph_vs_direct','opaque_graph_vs_direct',
                'core_original_replay','corrected_core_vs_rollout')
        result['passed']=(result['opaque_backward_finite'] and result['opaque_compiled_backward_finite']
                          and all(result[k]['max_abs']==0 and result[k]['different_elements']==0 for k in checks))
        rows.append(result)
        write_json(out/'l2_operator_replay.json',dict(scope='same captured raw operands; not full-model acceptance',
            passed=len(rows)==8 and all(r['passed'] for r in rows),
            l2_path=inspect.getsourcefile(l2module.l2norm_fwd),runtime=os.sys.executable,rows=rows))
        print(result,flush=True)
        if not result['passed']:
            raise RuntimeError('Same-input L2/compiler/Graph/backward or corrected GDN control failed')
        del tensors,compiled,joined,graph,graph_input,graph_result,opaque_graph,opaque_graph_result
        torch.cuda.empty_cache()
    assert len(rows)==8
