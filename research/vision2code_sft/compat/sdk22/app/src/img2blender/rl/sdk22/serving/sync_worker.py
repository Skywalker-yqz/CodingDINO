"""SDK 2.2 transaction guard composed with NeMo's current collective transport."""
import os
from img2blender.rl.sdk22.compiler_cache import configure
_compiler_cache_receipt=configure('rollout_gpu')
if os.environ.get('BLENDER_REFIT_AUDIT_DIR'):
 from img2blender.rl.sdk22.shared.refit_collective_audit import install
 install()
from img2blender.rl.sdk22.serving_dependencies import install as install_dependencies
_dependency_receipt=install_dependencies()
import torch
import img2blender.rl.sdk22.serving.components as components
import img2blender.rl.sdk22.serving.gdn_contract as state
from img2blender.rl.sdk22.serving.worker import WorkerAudit
from nemo_rl.models.generation.vllm.vllm_backend import VllmInternalWorkerExtension
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
_GATE={'phase':'ready','published':None,'pending':None}
_execute=GPUModelRunner.execute_model
def guarded_execute(self,*args,**kwargs):
 if _GATE['phase']!='ready':raise RuntimeError('Incomplete refit forbids model execution: '+_GATE['phase'])
 return _execute(self,*args,**kwargs)
GPUModelRunner.execute_model=guarded_execute
class SDK22RefitWorker(VllmInternalWorkerExtension,WorkerAudit):
 def aligned_refit_status(self):return {**_GATE,'cache_version':state.VERSION}
 def begin_aligned_refit(self,version):
  if isinstance(version,bool) or not isinstance(version,int) or version<0:raise ValueError('Invalid version')
  if _GATE['published'] is not None and version<=_GATE['published']:raise ValueError('Version must increase')
  if _GATE['phase'] not in ('ready','failed'):raise RuntimeError('Refit already active')
  if self.model_runner.requests:raise RuntimeError('Model runner requests must be drained')
  _GATE.update(phase='preparing',pending=version)
  try:
   self.model_runner.reset_encoder_cache()
   slots=getattr(self.model_runner,'_request_block_slots',None)
   if slots is not None:slots.invalidate_for_weight_update(quiescent=True)
   else:
    for layer in state.LAYERS.values():
     for slot in range(layer._request_blocks.capacity):layer._request_blocks.reset(slot)
   torch.cuda.synchronize();_GATE['phase']='prepared'
  except BaseException:_GATE['phase']='failed';raise
  return self.aligned_refit_status()
 def update_weights_from_collective(self,*args,**kwargs):
  if _GATE['phase']!='prepared':raise RuntimeError('Prepare before transfer')
  _GATE['phase']='loading'
  try:
   result=super().update_weights_from_collective(*args,**kwargs)
   if result is not True:raise RuntimeError('No positive transport acknowledgement')
   torch.cuda.synchronize();_GATE['phase']='loaded';return True
  except BaseException:_GATE['phase']='failed';raise
 def publish_aligned_refit(self,version):
  if _GATE['phase']!='loaded' or version!=_GATE['pending']:raise RuntimeError('Publish requires loaded version')
  state.VERSION='sdk22-aligned-'+str(version)
  _GATE.update(phase='ready',published=version,pending=None)
  return self.aligned_refit_status()
 def alignment_runtime_contract(self):
  import hashlib
  from pathlib import Path
  import img2blender.rl.sdk22.canonical_gated_norm as canonical_gated_norm
  return {'version':self.aligned_refit_status(),'source_sha256':hashlib.sha256(Path(canonical_gated_norm.__file__).read_bytes()).hexdigest(),'graph_required':True,'cache_reset':'encoder and all resident/evicted request GDN slots','numeric_stack':'sdk22_candidate_no_old_worker_imports','compiler_cache':_compiler_cache_receipt}
 def audit_loaded_weights(self):
  from img2blender.rl.sdk22.shared.checkpoint_full_audit import full_value_digest
  from vllm.distributed import get_tensor_model_parallel_rank
  params={name:{'sha256':full_value_digest(p),'bytes':p.numel()*p.element_size(),'shape':list(p.shape),'dtype':str(p.dtype)} for name,p in self.model_runner.model.named_parameters()}
  return {'tp_rank':get_tensor_model_parallel_rank(),'parameters':params,'coverage':'every byte of every named parameter','phase':_GATE['phase'],'version':_GATE['published']}
