"""Capture restoration receipts at the native save cut for any learner world size.

Preserve the native asynchronous writer/finalization barrier. Neither RNG nor
value receipts may be overwritten later by a different point in the loop.
"""
import json
from pathlib import Path

FIELDS=('weights','optimizer','scheduler_num_steps','scheduler_sha256',
        'native_load_rng','master_parameters_sha256','native_rng_sha256')


def _write_json(path, value):
    pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,indent=2));pending.replace(path)


def validate_receipts(receipts, expected_ranks):
    if expected_ranks<=0 or len(receipts)!=expected_ranks:
        raise RuntimeError('Incomplete native checkpoint receipts')
    ordered=sorted(receipts,key=lambda row:row['rank'])
    if [row['rank'] for row in ordered]!=list(range(expected_ranks)):
        raise RuntimeError('Missing or duplicate native checkpoint rank')
    if not all(all(key in row for key in FIELDS) for row in ordered):
        raise RuntimeError('Missing checkpoint weight/optimizer/RNG state')
    return ordered


def install(checkpointer,policy,ray_api,torch_api,rng_state,*,expected_ranks):
    original=checkpointer.begin_finalization
    def begin(checkpoint_path,wait_fn=None):
        path=Path(checkpoint_path)
        if not (path/'train_dataloader.pt').is_file():
            raise RuntimeError('Refuse finalization without the native dataloader checkpoint')
        receipts=validate_receipts(ray_api.get(policy.worker_group.run_all_workers_single_data(
            'blender_checkpoint_receipt')),expected_ranks)
        _write_json(path/'learner_receipt.json',receipts)
        pending=path/'controller_rng.pt.pending'
        torch_api.save(rng_state(),pending);pending.replace(path/'controller_rng.pt')
        _write_json(path/'receipt_cut.json',dict(expected_ranks=expected_ranks,
            scope='native save cut before async finalization; immutable after publication'))
        return original(checkpoint_path,wait_fn=wait_fn)
    checkpointer.begin_finalization=begin


def verify_quiescent_end(checkpoint_path,after,expected_ranks):
    path=Path(checkpoint_path)
    cut=json.loads((path/'receipt_cut.json').read_text())
    if cut['expected_ranks']!=expected_ranks:
        raise RuntimeError('Checkpoint world size receipt differs from the actual learner')
    saved=validate_receipts(json.loads((path/'learner_receipt.json').read_text()),expected_ranks)
    after=validate_receipts(after,expected_ranks)
    # Logging may advance RNG after saving. Preserve the RNG at the save cut;
    # require all model/optimizer values to remain quiescent at this stop point.
    for before,current in zip(saved,after,strict=True):
        for key in FIELDS:
            if key=='native_rng_sha256':continue
            if before[key]!=current[key]:
                raise RuntimeError(f'Post-save state changed on rank {before["rank"]}: {key}')
    if not (path/'controller_rng.pt').is_file():raise RuntimeError('Controller RNG checkpoint missing')
    return dict(passed=True,expected_ranks=expected_ranks,save_cut_preserved=True)
