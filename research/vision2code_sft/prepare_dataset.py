# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Create immutable loss-mask overlays; never retokenize or rewrite source tensors."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import time

from all_llm_supervision import POLICY, build_mask, spans_from_mask, mask_from_spans
from settings import load_deployment
TOKENIZER = None
DEST = None


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def initialize(destination):
    global TOKENIZER, DEST
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    TOKENIZER = AutoTokenizer.from_pretrained(
        str(load_deployment().student),
        local_files_only=True, trust_remote_code=False)
    DEST = Path(destination)


def process(item):
    import torch
    ident, source, editions = item
    result = {}
    pending = []
    for mode, meta in editions.items():
        target = DEST/'data'/mode/'overlays'/ident[:2]/(ident+'.json')
        if target.exists():
            overlay = json.loads(target.read_text())
            if (overlay['policy'] != POLICY or overlay['base_tensor_sha256'] != meta['sha256']
                    or overlay['source_record_sha256'] != source['source_record_sha256']):
                raise ValueError('Resume identity differs: '+ident)
            pending.append((mode, meta, target, overlay, None))
        else:
            pending.append((mode, meta, target, None, None))
    if any(overlay is None for _, _, _, overlay, _ in pending):
        with open(source['file'], 'rb') as handle:
            handle.seek(source['offset'])
            raw = handle.read(source['bytes'])
        if hashlib.sha256(raw).hexdigest() != source['source_record_sha256']:
            raise ValueError('Source record changed: '+ident)
        row = json.loads(raw)
        assistants = [m for m in row['messages'] if m['role'] == 'assistant']
    for mode, meta, target, overlay, _ in pending:
        if overlay is None:
            raw = Path(meta['file']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta['sha256']:
                raise ValueError('Source tensor changed: '+ident)
            saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
            ids = saved['input_ids'].tolist()
            mask, audit = build_mask(ids, TOKENIZER, assistants, mode)
            previous = saved['token_loss_mask']
            current = torch.tensor(mask, dtype=torch.float32)
            if len(mask) != len(ids) or len(previous) != len(ids):
                raise ValueError('Mask shape differs')
            spans = spans_from_mask(mask)
            assert mask_from_spans(len(ids), spans) == mask
            roles = Counter()
            cursor = 0
            start_token = TOKENIZER.convert_tokens_to_ids('<|im_start|>')
            end_token = TOKENIZER.convert_tokens_to_ids('<|im_end|>')
            while cursor < len(ids):
                try:
                    i = ids.index(start_token, cursor)
                except ValueError:
                    break
                role = TOKENIZER.decode(ids[i+1:i+3]).strip()
                try:
                    right = ids.index(end_token, i+1)
                except ValueError:
                    right = len(ids)
                if role != 'assistant':
                    if any(mask[i:right+1]):
                        raise ValueError('Non-assistant target leaked: '+role)
                    roles[role] += 1
                cursor = right+1
            if int(previous.sum()) != meta['supervised_tokens']:
                raise ValueError('Source supervision denominator differs')
            overlay = dict(id=ident, mode=mode, policy=POLICY,
                source_record_sha256=source['source_record_sha256'],
                base_tensor_sha256=meta['sha256'], sequence_tokens=len(ids),
                supervised_tokens=int(current.sum()), previous_supervised_tokens=int(previous.sum()),
                added_tokens=int(((current == 1) & (previous == 0)).sum()),
                removed_tokens=int(((current == 0) & (previous == 1)).sum()),
                reasoning_tokens_supervised=sum(a['reasoning_tokens_supervised'] for a in audit),
                supervised_reasoning_turns=sum(a['reasoning_tokens_supervised'] > 0 for a in audit),
                spans=spans, assistant_audit=audit, masked_context_turns=dict(roles),
                template_sha256=saved['template_sha256'], input_ids_unchanged=True,
                images_unchanged=True, no_target_truncation=True)
            atomic(target, overlay)
        updated = dict(meta, supervised_tokens=overlay['supervised_tokens'],
            previous_supervised_tokens=overlay['previous_supervised_tokens'],
            added_supervised_tokens=overlay['added_tokens'],
            removed_supervised_tokens=overlay['removed_tokens'],
            supervision_revision=POLICY,
            reasoning_tokens_supervised=overlay.get('reasoning_tokens_supervised',0),
            supervised_reasoning_turns=overlay.get('supervised_reasoning_turns',0),
            loss_mask_overlay=str(target),
            loss_mask_overlay_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        result[mode] = updated
    return ident, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--data-volume', type=Path, required=True,
                   help='Permitted parent volume for the new output')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    destination = args.output_root.resolve()
    base_root = args.source_root.resolve()
    volume = args.data_volume.resolve()
    if (volume == destination or not destination.is_relative_to(volume)
            or destination == load_deployment().data_root.resolve()
            or destination.is_relative_to(base_root) or base_root.is_relative_to(destination)):
        raise ValueError('Choose a new data-volume output, separate from admitted/source data')
    modes = {m: json.loads((base_root/'data'/m/'manifest.json').read_text())
             for m in ('think', 'no_think')}
    catalogue = json.loads((base_root/'inputs/catalogue.json').read_text())
    ids = sorted(catalogue['rows'])
    if args.limit:
        selected = set()
        for task in sorted(catalogue['task_counts']):
            group = [i for i in ids if catalogue['rows'][i]['task_key'] == task]
            selected.add(group[0])
            selected.add(max(group, key=lambda i: modes['think']['rows'][i]['sequence_tokens']))
        ids = sorted(selected)[:max(args.limit, len(selected))]
    if not args.resume and list(destination.glob('data/*/overlays/*/*.json')):
        raise ValueError('Output exists; use --resume')
    items = ((i, catalogue['rows'][i], {m: d['rows'][i] for m, d in modes.items()}) for i in ids)
    rows = {m: {} for m in modes}
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(destination),)) as pool:
        for ident, editions in pool.map(process, items, chunksize=4):
            for mode, meta in editions.items():
                rows[mode][ident] = meta
            done = len(rows['think'])
            if done % 100 == 0 or done == len(ids):
                progress = dict(policy=POLICY, completed=done, total=len(ids),
                    seconds=time.time()-started)
                atomic(destination/'progress.json', progress)
                print(json.dumps(progress), flush=True)
    report = dict(policy=POLICY, inputs=len(ids), modes={}, training_started=False,
                  source_root=str(base_root), output_root=str(destination),
                  seconds=time.time()-started)
    for mode, base in modes.items():
        stats = rows[mode]
        totals = dict(previous_supervised_tokens=sum(v['previous_supervised_tokens'] for v in stats.values()),
            supervised_tokens=sum(v['supervised_tokens'] for v in stats.values()),
            added_tokens=sum(v['added_supervised_tokens'] for v in stats.values()),
            removed_tokens=sum(v['removed_supervised_tokens'] for v in stats.values()))
        totals['by_task'] = {}
        for task in sorted(catalogue['task_counts']):
            group = [v for v in stats.values() if v['task_key'] == task]
            totals['by_task'][task] = dict(samples=len(group),
                previous_supervised_tokens=sum(v['previous_supervised_tokens'] for v in group),
                supervised_tokens=sum(v['supervised_tokens'] for v in group),
                added_tokens=sum(v['added_supervised_tokens'] for v in group),
                removed_tokens=sum(v['removed_supervised_tokens'] for v in group))
        report['modes'][mode] = totals
        if args.limit:
            continue
        assert set(stats) == set(base['rows']) == set(base['order'])
        manifest = dict(base, rows=stats, supervision_revision=POLICY,
            supervised_tokens=totals['supervised_tokens'],
            previous_supervised_tokens=totals['previous_supervised_tokens'],
            loss_policy='All retained native LLM assistant outputs, including failed/unknown actions; prompts, tool responses, synthetic actions and padding masked',
            base_token_manifest_sha256=hashlib.sha256((base_root/'data'/mode/'manifest.json').read_bytes()).hexdigest())
        overlay_identity = hashlib.sha256(json.dumps(
            [(i, stats[i]['loss_mask_overlay_sha256']) for i in sorted(stats)]).encode()).hexdigest()
        manifest['selection_identity'] = hashlib.sha256(
            (base['selection_identity']+POLICY+overlay_identity).encode()).hexdigest()
        path = destination/'data'/mode/'manifest.json'
        atomic(path, manifest)
        denominators = [dict(step=k//64+1, real_samples=max(0, min(64, base['real_presentations']-k)),
            expected_loss_denominator=sum(stats[i]['supervised_tokens'] for i in base['order'][k:min(k+64,base['real_presentations'])]))
            for k in range(0, len(base['order']), 64)]
        atomic(destination/'data'/mode/'expected_batch_statistics.json', denominators)
        atomic(destination/'data'/mode/'COMPLETE.json', dict(records=len(stats),
            manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            policy=POLICY, batching=base['batching'], **totals))
    atomic(destination/'report.json', report)
    if not args.limit:
        atomic(destination/'data/READY.json', dict(records=len(ids), modes=list(modes), policy=POLICY,
            manifest_sha256={m: hashlib.sha256((destination/'data'/m/'manifest.json').read_bytes()).hexdigest() for m in modes},
            batching={m: modes[m]['batching'] for m in modes}))
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
