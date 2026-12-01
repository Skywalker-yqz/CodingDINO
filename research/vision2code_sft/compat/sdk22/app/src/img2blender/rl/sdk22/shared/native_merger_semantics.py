"""Restore HF Qwen3.5 merger GELU semantics independently of vision block activation."""
import torch.nn.functional as F

def install(model):
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import Qwen3VLVisionPatchMerger
    records=[]
    for name,module in model.named_modules():
        if isinstance(module,Qwen3VLVisionPatchMerger):
            before=repr(module.activation_func)
            module.activation_func=F.gelu
            records.append({'module':name,'before':before,'after':'torch.nn.functional.gelu(approximate=none)','reason':'HF Qwen3_5VisionPatchMerger uses nn.GELU(), not vision_config.hidden_act'})
    assert records,'Expected Qwen vision merger on visual pipeline stage'
    return records
