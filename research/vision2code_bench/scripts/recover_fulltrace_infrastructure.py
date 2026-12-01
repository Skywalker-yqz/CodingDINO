"""Preserve every normal outcome and rerun only attested infrastructure failures."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BLENDER = 'research/svg_agentic_rl/src/svg_agentic_rl/harness/vision2code_harness_v1/vendor/vision2code/_vendor/blender/'
PATCHES = {'executor.py', 'inspector.py', 'signatures.py'}


def read(path):
    for attempt in range(12):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            if attempt == 11:
                raise
            time.sleep(.25)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def source_tasks(source):
    plan = read(source / 'plan.json')
    run = Path(plan['models'][0]['campaign'])
    ranks = {row['logical_rank']: row['task_id'] for row in read(run / 'inference_submissions.json')}
    for path in (run / 'node_submissions').glob('rank_*.json'):
        if path.name.endswith('.intent.json'):
            raise ValueError('Unresolved source submission intent')
        rank, task = int(path.stem.split('_')[-1]), read(path)['task_id']
        if rank in ranks and ranks[rank] != task:
            raise ValueError('Conflicting source task receipts')
        ranks[rank] = task
    if set(ranks) != set(range(plan['nodes_per_model'])) or len(set(ranks.values())) != len(ranks):
        raise ValueError('Source task coverage is incomplete')
    return set(ranks.values())


def qualified_sources(source, target):
    old, new = read(source / 'plan.json'), read(target / 'plan.json')
    reference = new['renderer_recovery_qualification']
    path = Path(reference['path'])
    if digest(path) != reference['sha256']:
        raise ValueError('Renderer qualification changed')
    proof = read(path)
    if not all(proof.get(key) is True for key in
               ['passed', 'valid_geometry_unchanged', 'valid_render_pixels_unchanged']):
        raise ValueError('Renderer qualification incomplete')
    before, after = (Path(plan['models'][0]['source']) for plan in (old, new))
    maps = [read(path.parent / 'source_manifest.json')['files'] for path in (before, after)]
    if maps[0].keys() != maps[1].keys():
        raise ValueError('Recovery source inventory changed')
    changes = {name for name in maps[0] if maps[0][name] != maps[1][name]}
    if changes != {BLENDER + name for name in PATCHES}:
        raise ValueError('Recovery changed unqualified runtime files')
    for root, files, label in [(before, maps[0], 'baseline'), (after, maps[1], 'candidate')]:
        for name, expected in files.items():
            if digest(root / name) != expected:
                raise ValueError('Frozen runtime changed: ' + name)
        for name in PATCHES:
            if files[BLENDER + name] != proof['sources'][label][name]:
                raise ValueError('Runtime differs from qualified renderer')


def materialize(source, target, states):
    if set(states) != source_tasks(source) or set(states.values()) != {'SUCCEEDED'}:
        raise ValueError('Every source producer must succeed before recovery')
    old, new = read(source / 'plan.json'), read(target / 'plan.json')
    if len(old['models']) != 1 or len(new['models']) != 1:
        raise ValueError('Expected one selected model')
    for key in ['sofy_job', 'sofy_url', 'cohort_sha256', 'required_training_modes']:
        if old[key] != new[key]:
            raise ValueError('Recovery identity changed: ' + key)
    for key in ['weights', 'checkpoint', 'context_tokens', 'thinking', 'training_mode', 'model_id']:
        if old['models'][0][key] != new['models'][0][key]:
            raise ValueError('Recovery model changed: ' + key)
    before, after = (Path(plan['models'][0]['campaign']) for plan in (old, new))
    for root, run in [(source, before), (target, after)]:
        if digest(root / 'cohort.json') != old['cohort_sha256'] or digest(run / 'cohort.json') != old['cohort_sha256']:
            raise ValueError('Frozen cohort changed')
    if read(before / 'harness.json') != read(after / 'harness.json'):
        raise ValueError('Recovery must preserve the complete harness configuration')
    qualified_sources(source, target)
    expected = {row['sample_id'] for row in read(source / 'cohort.json')}
    results = {p.parent.name: p for p in (before / 'results/samples').glob('*/result.json')}
    if set(results) != expected:
        raise ValueError('Source result coverage is incomplete')
    records, retry = [], []
    for sample_id, receipt in sorted(results.items()):
        row = read(receipt)
        if row['sample_id'] != sample_id or Path(sample_id).name != sample_id:
            raise ValueError('Source sample identity mismatch')
        status = row['score']['status']
        if status not in {'scored', 'not_submitted', 'missing_input', 'infrastructure_error'}:
            raise ValueError('Unreconciled source status: ' + status)
        record = dict(sample_id=sample_id, original=str(receipt), original_sha256=digest(receipt))
        if status == 'infrastructure_error':
            diagnostics = row['score'].get('diagnostics', [])
            if not any(d.get('kind') == 'infrastructure' and d.get('code') for d in diagnostics):
                raise ValueError('Infrastructure failure lacks diagnostic evidence')
            record.update(classification='attested_infrastructure_error', diagnostics=diagnostics)
            retry.append(sample_id)
        else:
            record['classification'] = 'reuse_normal_terminal_regardless_of_score'
        records.append(record)
    if not retry:
        raise ValueError('No infrastructure failures require recovery')
    samples = after / 'results/samples'
    # Reconcile the entire destination before creating any link.
    for record in records:
        destination = samples / record['sample_id']
        if destination.exists() or destination.is_symlink():
            if record['sample_id'] in retry:
                raise ValueError('Recovery attempt already exists; reconcile before restarting')
            if not destination.is_symlink() or destination.resolve() != Path(record['original']).parent.resolve():
                raise ValueError('Recovery output must not overwrite an existing attempt')
    samples.mkdir(parents=True, exist_ok=True)
    for record in records:
        destination = samples / record['sample_id']
        if record['sample_id'] not in retry and not destination.is_symlink():
            destination.symlink_to(Path(record['original']).parent.resolve(), target_is_directory=True)
    proof = dict(source=str(source), target=str(target), source_tasks=states, retry_ids=retry,
                 reused=len(records) - len(retry), records=records, time=time.time())
    write(target / 'recovery_reuse_manifest.json', proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source_root.resolve(), args.root.resolve()
    lock = (target / 'recovery.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (target / 'recovery_handoff.json').exists():
        raise ValueError('Existing recovery launch requires reconciliation')
    plan = read(source / 'plan.json')
    ids = source_tasks(source)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        try:
            states = {}
            for task_id in sorted(ids):
                with opener.open(plan['sofy_url'] + f'/v1/tasks/{task_id}', timeout=20) as response:
                    states[task_id] = json.load(response)['state']
            if any(state in {'FAILED', 'CANCELED'} for state in states.values()):
                raise ValueError('Source task requires reconciliation: ' + str(states))
            write(target / 'recovery_status.json', dict(state='WAITING_FOR_SOURCE_INFERENCE', tasks=states, time=time.time()))
            if set(states.values()) == {'SUCCEEDED'}:
                break
        except (OSError, json.JSONDecodeError) as error:
            write(target / 'recovery_status.json', dict(state='OBSERVATION_RETRY', error=str(error), time=time.time()))
        time.sleep(30)
    proof = materialize(source, target, states)
    write(target / 'recovery_status.json', dict(state='RECOVERY_READY', retry=len(proof['retry_ids']), reused=proof['reused'], time=time.time()))
    command = [sys.executable, '-u', str(target / 'ops/launch_fulltrace_evaluation.py'), '--root', str(target)]
    write(target / 'recovery_handoff.json', dict(argv=command, pid=os.getpid(), time=time.time()))
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
