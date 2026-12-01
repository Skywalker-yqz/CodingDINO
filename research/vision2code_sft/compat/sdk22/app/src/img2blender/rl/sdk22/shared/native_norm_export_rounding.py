"""Preserve the BF16 +1 conversion used by Bridge's GDN norm export.

Only the native GDN norm compiled function changes. Forward, backward and CUDA
Graph remain supported; no sample-dependent branch or acceptance threshold change.
"""
def install():
    import torch
    from img2blender.rl.sdk22.shared import aligned_gdn_norm as norm
    if not getattr(norm.late_round_norm,'_export_rounding',False):
        original=norm.late_round_norm._torchdynamo_orig_callable
        norm.late_round_norm=torch.compile(original,dynamic=True,options={'emulate_precision_casts':True})
        norm.late_round_norm._export_rounding=True
    return {'enabled':True,'emulate_precision_casts':True,'scope':'GDN norm only; effective BF16 gamma matches Bridge export; full-model qualification pending'}
