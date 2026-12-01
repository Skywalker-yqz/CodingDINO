# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Freeze scored V3 attempts and retain the prefix through their best render."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TaskKey = Literal['img2html', 'img2svg', 'video2svg', 'img2pythoncode',
                  'img2threejs', 'video2threejs', 'img2blender', 'video2blender']


class CurationConfig(BaseModel):
    """Explicit selection policy, input identity, and immutable output location."""
    model_config = ConfigDict(extra='forbid')
    scoring_root: Path
    output_root: Path
    protocol: str
    thresholds: dict[TaskKey, float]
    harness: str
    max_sequence_tokens: int = Field(gt=0)
    workers: int = Field(gt=0)
    seed: int


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temporary.replace(path)


def read_json(path):
    import errno
    target = Path(path)
    for attempt in range(8):
        try:
            return json.loads(target.read_text())
        except OSError as error:
            if error.errno not in (errno.ESTALE, errno.ENOENT) or attempt == 7:
                raise
            time.sleep(0.1 * 2 ** min(attempt, 4))


def read_object(store, ref):
    digest = ref['sha256']
    if len(digest) != 64 or set(digest) - set('0123456789abcdef'):
        raise ValueError('Invalid content-addressed reference')
    raw = (Path(store) / 'objects' / digest[:2] / digest).read_bytes()
    if len(raw) != ref['size'] or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Store hash or size mismatch')
    return json.loads(raw)


def task_key(task):
    suffix = 'pythoncode' if task['task_type'] == 'chart' else task['task_type']
    return ('video2' if task['input_modality'] == 'video' else 'img2') + suffix


def best_candidate(candidates):
    """Keep the earliest actual render on an exact score tie."""
    return max(candidates, key=lambda c: (c['score']['dino'], -c['ordinal']))


def snapshot_one(item, config, cutoff):
    """A committed result and fully scored valid timeline are required."""
    ident = hashlib.sha256(str(item).encode()).hexdigest()
    destination = config.output_root / 'snapshot' / (ident + '.json')
    if destination.exists():
        previous = read_json(destination)
        if previous.get('reason') != 'validation_unknown':
            return previous
    result = {'id': ident, 'index_file': str(item), 'status': 'rejected'}
    try:
        index = read_json(item)
        sample = Path(index['source_sample'])
        result['source_sample'] = str(sample)
        if not (sample / 'result.json').is_file():
            result['reason'] = 'generation_in_progress'
            atomic(destination, result)
            return result
        source = read_json(sample / 'result.json')
        episode = source.get('episode') or {}
        if episode.get('harness') != config.harness:
            raise ValueError('Source is not the required harness version')
        completed = source.get('generation_completed_unix', (sample / 'result.json').stat().st_mtime)
        if completed > cutoff:
            result['reason'] = 'generation_after_freeze'
            atomic(destination, result)
            return result
        state = read_json(sample / 'episode/tools/tool_state.json')
        store = sample / 'store'
        task = read_object(store, state['task_ref'])
        key = task_key(task)
        result['task_key'] = key
        if key not in config.thresholds:
            result['reason'] = 'task_outside_requested_release'
            atomic(destination, result)
            return result
        if task['split'] != 'train' or source.get('source_split') != 'train':
            raise ValueError('Held-out/non-train input')
        if not source.get('input_sha256'):
            raise ValueError('Missing original input identity')
        checks = {c['render_ref']['sha256']: c for c in index['checks']}
        valid, pending, seen = [], [], set()
        for ordinal, candidate in enumerate(state['candidates']):
            ref = candidate.get('render_ref')
            if not ref or ref['sha256'] in seen:
                continue
            seen.add(ref['sha256'])
            rendered = read_object(store, ref)
            if rendered['status'] != 'ok':
                continue
            if rendered['operation'] != 'render' or rendered['task_type'] != task['task_type']:
                raise ValueError('Render task or operation mismatch')
            if candidate.get('artifact_ref') != rendered['artifact_ref']:
                raise ValueError('Candidate and render source differ')
            targets = {x['observation_id'] for x in task['images'] if x['role'] == 'target'}
            actual = [x['observation_id'] for x in rendered['images']]
            if set(actual) != targets or len(actual) != len(targets):
                continue  # Partial search observations cannot be final targets.
            execution_ref = rendered.get('extensions', {}).get('execution_ref')
            if not execution_ref:
                raise ValueError('Missing version-bound execution')
            execution = read_object(store, execution_ref)
            if execution['status'] != 'ok' or execution['artifact_ref'] != rendered['artifact_ref']:
                raise ValueError('Execution did not validate the rendered code')
            cache_key = hashlib.sha256((config.protocol + state['task_ref']['sha256'] + ref['sha256']).encode()).hexdigest()
            score_file = config.scoring_root / 'renders' / cache_key[:2] / (cache_key + '.json')
            check = checks.get(ref['sha256'])
            if not score_file.is_file():
                pending.append(ref['sha256'])
                continue
            if check and check['status'] == 'scored' and Path(check['score_file']) != score_file:
                raise ValueError('Score cache key differs from sample index')
            measured = read_json(score_file)
            if measured['measured_at'] > cutoff:
                pending.append(ref['sha256'])
                continue
            if (measured['protocol'] != config.protocol or measured['render_ref'] != ref
                    or measured['task_ref'] != state['task_ref']
                    or measured['artifact_ref'] != rendered['artifact_ref']
                    or measured['source_sample'] != str(sample)):
                raise ValueError('DINO evidence identity mismatch')
            score = measured['score']
            if (score['status'] != 'scored' or score['execution_success'] is not True
                    or not math.isfinite(score['dino']) or not -1 <= score['dino'] <= 1):
                raise ValueError('Missing or nonfinite DINO score')
            frames = score['frame_scores']
            if {x['observation_id'] for x in frames} != targets or len(frames) != len(targets):
                raise ValueError('Scored frame set differs from the input timeline')
            if abs(sum(x['dino'] for x in frames) / len(frames) - score['dino']) > 1e-7:
                raise ValueError('DINO timeline reduction differs')
            valid.append(dict(measured, ordinal=ordinal, execution_ref=execution_ref,
                              score_file=str(score_file)))
        if pending:
            result.update(reason='valid_renders_pending_at_freeze', pending=pending)
        elif not valid:
            result['reason'] = 'no_valid_scored_render'
        else:
            selected = best_candidate(valid)
            passed = selected['score']['dino'] >= config.thresholds[key]
            result.update(status='quality_passed' if passed else 'rejected',
                reason='best_render_meets_threshold' if passed else 'best_render_below_threshold',
                selected=selected, threshold=config.thresholds[key], source_result=source,
                task=task, task_ref=state['task_ref'],
                render_logs={k: v for k, v in state['logs'].items() if k.startswith('_logs/render_')},
                valid_scored_renders=len(valid), input_sha256=source['input_sha256'])
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(reason='validation_unknown', diagnostic=repr(error))
    atomic(destination, result)
    return result


def freeze(config):
    config.output_root.mkdir(parents=True, exist_ok=True)
    inventory = config.output_root / 'snapshot_inventory.json'
    if inventory.exists():
        frozen = read_json(inventory)
        if frozen['config'] != config.model_dump(mode='json'):
            raise ValueError('Curation configuration changed during resume')
    else:
        frozen = {'at': time.time(), 'config': config.model_dump(mode='json'),
                  'indexes': sorted(str(p) for p in (config.scoring_root / 'samples').glob('*/*.json'))}
        atomic(inventory, frozen)
    with ThreadPoolExecutor(config.workers) as pool:
        rows = list(pool.map(lambda p: snapshot_one(Path(p), config, frozen['at']), frozen['indexes']))
    groups = {}
    for row in rows:
        if row['status'] != 'quality_passed':
            continue
        key = (row['task_key'], row['input_sha256'])
        previous = groups.get(key)
        if previous is None or row['selected']['score']['dino'] > previous['selected']['score']['dino']:
            groups[key] = row
    selected_ids = {r['id'] for r in groups.values()}
    for row in rows:
        if row['status'] == 'quality_passed' and row['id'] not in selected_ids:
            row.update(status='duplicate', duplicate_of=groups[row['task_key'], row['input_sha256']]['id'])
    atomic(config.output_root / 'snapshot_index.json', {
        'freeze_at': frozen['at'], 'records': [{k: v for k, v in row.items() if k not in
            ('source_result', 'task', 'render_logs')} for row in rows],
        'counts': dict(Counter(r['status'] for r in rows)),
        'reasons': dict(Counter(r.get('reason') for r in rows)),
        'quality_passed_by_task': dict(Counter(r['task_key'] for r in rows if r['status'] == 'quality_passed'))})
    return [r for r in rows if r['status'] == 'quality_passed']


def truncate_messages(messages, call_id):
    """Cut after the chosen real tool result, closing a multi-call batch exactly."""
    end = next(i for i, m in enumerate(messages)
               if m['role'] == 'tool' and m.get('tool_call_id') == call_id)
    result = copy.deepcopy(messages[:end + 1])
    owner = next(m for m in reversed(result) if m['role'] == 'assistant')
    ids = [c['id'] for c in owner['tool_calls']]
    owner['tool_calls'] = owner['tool_calls'][:ids.index(call_id) + 1]
    for message in messages[end + 1:]:
        content = message.get('content')
        texts = ' '.join(b.get('text', '') for b in content if b.get('type') == 'text') if isinstance(content, list) else ''
        if message['role'] != 'user' or f'tool_call_id={call_id}:' not in texts:
            break
        result.append(copy.deepcopy(message))
    return result


def observation_messages(event):
    """Project an actual final observation when there was no next teacher call."""
    metadata = event['tool_call_metadata']
    result = [{'role': 'tool', 'tool_call_id': metadata['tool_call_id'],
               'content': event['content']}]
    urls = event.get('extras', {}).get('image_urls', [])
    if urls:
        content = [{'type': 'text', 'text': f"Image observation from {metadata['function_name']}, tool_call_id={metadata['tool_call_id']}:"}]
        content.extend({'type': 'image_url', 'image_url': {'url': u}} for u in urls)
        result.append({'role': 'user', 'content': content})
    return result


def curate_one(snapshot, config):
    """Export native contexts only; keep original traces and costs untouched."""
    from vision2code_windows import normalize, validate_pairs
    destination = config.output_root / 'records' / (snapshot['id'] + '.json')
    if destination.exists():
        existing = read_json(destination)
        if (existing['quality_checks']['render_ref'] != snapshot['selected']['render_ref']
                or existing['quality_checks']['artifact_ref'] != snapshot['selected']['artifact_ref']):
            raise ValueError('Existing curated record belongs to another selected version')
        return {'id': snapshot['id'], 'task_key': snapshot['task_key'],
                'status': 'curated', 'record': str(destination)}
    try:
        source = Path(snapshot['source_sample'])
        episode = source / 'episode'
        store = source / 'store'
        chosen = snapshot['selected']
        logs = {name for name, ref in snapshot['render_logs'].items()
                if read_object(store, ref).get('result_ref') == chosen['render_ref']}
        if not logs:
            raise ValueError('No render log binds the selected immutable receipt')
        events = [json.loads(line) for line in (episode / 'events.jsonl').read_text().splitlines()]
        event = None
        for candidate in events:
            if candidate.get('source') != 'environment' or candidate.get('tool_call_metadata', {}).get('function_name') != 'render':
                continue
            try:
                feedback = json.loads(candidate['content'])
            except (KeyError, json.JSONDecodeError):
                continue
            if feedback.get('details_file') in logs:
                event = candidate
                break
        if event is None:
            raise ValueError('No actual render observation matches the selected version')
        call_id = event['tool_call_metadata']['tool_call_id']
        completions = sorted((episode / 'completions').glob('*.json'))
        trace_path = completions[-1]
        raw = trace_path.read_bytes()
        trace = json.loads(raw)
        messages = trace['request']['messages']
        if not any(m['role'] == 'tool' and m.get('tool_call_id') == call_id for m in messages):
            response = trace['response']
            if response['id'] != event['tool_call_metadata']['model_response']['id']:
                raise ValueError('Append-only context does not cover the selected render')
            messages = [*messages, response['choices'][0]['message']]
            for observed in events:
                if observed.get('source') != 'environment':
                    continue
                md = observed.get('tool_call_metadata') or {}
                if md.get('model_response', {}).get('id') == response['id']:
                    messages.extend(observation_messages(observed))
                    if md.get('tool_call_id') == call_id:
                        break
        messages = truncate_messages(messages, call_id)
        images = config.output_root / 'images' / snapshot['id']
        images.mkdir(parents=True, exist_ok=True)
        checked = set()
        messages = [normalize(m, episode, images, checked) for m in messages]
        for message in messages:
            if message['role'] == 'assistant':
                message['native_teacher_action'] = True
        artifact = read_object(store, chosen['artifact_ref'])
        messages.append({'role': 'assistant', 'content': '', 'tool_calls': [{
            'id': 'curated_finish_' + snapshot['id'][:20], 'type': 'function',
            'function': {'name': 'finish', 'arguments': {'message': artifact['entrypoint']}}}],
            'native_teacher_action': False, 'supervise': False,
            'sft_origin': 'synthetic_postprocess_finish'})
        validate_pairs(messages)
        record = dict(id=snapshot['id'], source_id=snapshot['source_result']['sample_id'],
            task_type=snapshot['task']['task_type'], task_key=snapshot['task_key'],
            input_modality=snapshot['task']['input_modality'], split='train',
            organization_complete=True, messages=messages, tools=trace['request']['tools'],
            source_split_group_id=snapshot['task']['split_group_id'],
            source=snapshot['source_result'], license=snapshot['task'].get('license'),
            input_sha256=snapshot['input_sha256'],
            quality_checks={'dino': chosen['score']['dino'], 'threshold': snapshot['threshold'],
                'passed': True, 'scoring_protocol': chosen['protocol'],
                'artifact_ref': chosen['artifact_ref'], 'render_ref': chosen['render_ref'],
                'execution_ref': chosen['execution_ref']},
            selected_artifact=artifact,
            curation={'harness': config.harness, 'selected_ordinal': chosen['ordinal'],
                'cutoff_tool_call_id': call_id, 'cutoff_event_id': event['id'],
                'source_completion': str(trace_path), 'source_completion_sha256': hashlib.sha256(raw).hexdigest(),
                'source_sample': str(source), 'selected_code_unchanged': True,
                'finish_origin': 'synthetic_postprocess_finish', 'finish_supervised': False})
        atomic(destination, record)
        return {'id': snapshot['id'], 'task_key': snapshot['task_key'], 'status': 'curated', 'record': str(destination)}
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        return {'id': snapshot['id'], 'task_key': snapshot['task_key'], 'status': 'curation_unknown', 'reason': repr(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', choices=['snapshot', 'curate'], required=True)
    args = parser.parse_args()
    config = CurationConfig.model_validate_json(args.config.read_text())
    selected = freeze(config)
    print(json.dumps({'stage': 'snapshot', 'selected': len(selected)}), flush=True)
    if args.stage == 'snapshot':
        return
    with ThreadPoolExecutor(config.workers) as pool:
        rows = list(pool.map(lambda row: curate_one(row, config), selected))
    summary = {'records': rows, 'counts': dict(Counter(r['status'] for r in rows)),
               'by_task': dict(Counter(r['task_key'] for r in rows if r['status'] == 'curated'))}
    atomic(config.output_root / 'curation_index.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
