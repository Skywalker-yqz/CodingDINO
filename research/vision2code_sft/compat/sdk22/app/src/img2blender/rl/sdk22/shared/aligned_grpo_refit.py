"""Candidate synchronous two-step closure adapter, not full-training acceptance."""
import functools; import json
from pathlib import Path

def install(module,ray,*,initial_version,output):
    if getattr(module.refit_policy_generation,'_aligned_closure_adapter',False):
        raise RuntimeError('Refit adapter already installed')
    original=module.refit_policy_generation
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    next_version=initial_version
    @functools.wraps(original)
    def refit(policy,generation,colocated,*args,**kwargs):
        nonlocal next_version
        if colocated:raise ValueError('Qualification requires separate learner and rollout')
        version=next_version
        leaders=generation._refit_leader_workers()
        if not leaders:raise RuntimeError('No rollout leaders')
        record={'version':version,'replicas':len(leaders),'completed':False}
        try:
            record['prepared']=ray.get([w.aligned_begin.remote(version) for w in leaders])
            result=original(policy,generation,colocated,*args,**kwargs)
            record['published']=ray.get([w.aligned_publish.remote(version) for w in leaders])
            # No replica admits requests until ALL publish acknowledgements arrive.
            record['fingerprints']=ray.get([w.aligned_fingerprint.remote(str(output/f'v{version}_replica{i}.json')) for i,w in enumerate(leaders)])
            from img2blender.rl.sdk22.shared.refit_fingerprint_guard import verify_replicas
            record['fingerprint_verification']=verify_replicas(record['fingerprints'],version)
            record['released']=ray.get([w.aligned_release.remote(version) for w in leaders])
            if record['released']!=[version]*len(leaders):raise RuntimeError('Inconsistent committed versions')
            record['completed']=True
            next_version+=1
            return result
        except BaseException as error:
            record['error']=repr(error)
            raise
        finally:
            (output/f'refit_v{version}.json').write_text(json.dumps(record,indent=2,default=str))
    refit._aligned_closure_adapter=True
    module.refit_policy_generation=refit
    return original
