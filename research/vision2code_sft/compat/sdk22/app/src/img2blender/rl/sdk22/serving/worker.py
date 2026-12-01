import img2blender.rl.sdk22.serving.components as components
if "trace" in components.ENABLED:
 import img2blender.rl.sdk22.serving.layer_capture as layer_capture
import hashlib; import importlib.metadata as md
class WorkerAudit:
 def sdk22_audit(self):
  import torch; import vllm; import triton
  from vllm.vllm_flash_attn import flash_attn_interface as fa
  norm_hash=hashlib.sha256()
  for name,tensor in self.model_runner.model.named_parameters():
   if 'norm' in name:
    norm_hash.update(name.encode());norm_hash.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
  import os; import json
  from pathlib import Path
  from vllm.distributed import get_tensor_model_parallel_rank
  params={}
  for name,tensor in self.model_runner.model.named_parameters():
   params[name]=dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
  out=Path(os.environ['PROBE_OUT']);out.mkdir(parents=True,exist_ok=True)
  (out/f'loaded_weights_rank{get_tensor_model_parallel_rank()}.json').write_text(json.dumps(params,indent=2))
  p=next(self.model_runner.model.parameters());sample=p.detach().reshape(-1)[:256].float().cpu().numpy().tobytes()
  return dict(norm_weights_sha256=norm_hash.hexdigest(),components=components.audit(self.model_runner.model),torch=md.version('torch'),vllm=md.version('vllm'),triton=md.version('triton'),torch_path=torch.__file__,vllm_path=vllm.__file__,triton_path=triton.__file__,parameter_dtype=str(p.dtype),parameter_sample_sha256=hashlib.sha256(sample).hexdigest(),fa3_available=fa.is_fa_version_supported(3),attention_config=str(self.vllm_config.attention_config),cache_config=str(self.vllm_config.cache_config))

 def reset_capture(self, target, selected):
  if 'trace' not in components.ENABLED:return {'enabled':False}
  return layer_capture.reset(target,selected)
 def export_capture(self, label):
  if 'trace' not in components.ENABLED:return {'enabled':False}
  return layer_capture.export(label)
