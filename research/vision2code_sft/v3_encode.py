# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Encode complete selected V3 trajectories with the actual student processor."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

from v3_curate import CurationConfig, atomic, read_json

PROCESSOR = None


def initialize():
    global PROCESSOR
    from codec import processor
    PROCESSOR = processor()


def encode_one(item):
    import torch
    from all_llm_supervision import POLICY, spans_from_mask
    from codec import encode
    path, root, limit, encoder_identity = item
    path, root = Path(path), Path(root)
    raw = path.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    record = json.loads(raw)
    ident = record['id']
    receipt = root / 'encoding' / (ident + '.json')
    if receipt.exists():
        previous = read_json(receipt)
        if previous['source_record_sha256'] != source_sha or previous['encoder_identity'] != encoder_identity:
            raise ValueError('Encoding cache identity changed')
        if previous['status'] != 'encoding_unknown':
            return previous
    outcome = dict(id=ident, task_key=record['task_key'], source_record_sha256=source_sha,
                   encoder_identity=encoder_identity)
    try:
        saved = encode(record, 'no_think', PROCESSOR, max_length=limit)
        if saved['statistics']['supervised_tokens'] <= 0:
            raise ValueError('Empty LLM supervision')
        buffer = io.BytesIO()
        torch.save(saved, buffer)
        payload = buffer.getvalue()
        tensor_path = root / 'data/no_think/rows' / ident[:2] / (ident + '.pt')
        tensor_path.parent.mkdir(parents=True, exist_ok=True)
        pending = tensor_path.with_suffix('.pending')
        pending.write_bytes(payload)
        pending.replace(tensor_path)
        sha = hashlib.sha256(payload).hexdigest()
        overlay = dict(id=ident, mode='no_think', policy=POLICY,
            base_tensor_sha256=sha, sequence_tokens=len(saved['input_ids']),
            spans=spans_from_mask(saved['token_loss_mask'].tolist()))
        overlay_path = root / 'data/no_think/overlays' / ident[:2] / (ident + '.json')
        atomic(overlay_path, overlay)
        metadata = dict(saved['statistics'], file=str(tensor_path), sha256=sha,
            task_key=record['task_key'], input_modality=record['input_modality'],
            source_record=str(path), source_record_sha256=source_sha,
            template_sha256=saved['template_sha256'],
            supervision_revision=POLICY, reasoning_tokens_supervised=0,
            supervised_reasoning_turns=0, previous_supervised_tokens=saved['statistics']['supervised_tokens'],
            added_supervised_tokens=0, removed_supervised_tokens=0,
            loss_mask_overlay=str(overlay_path),
            loss_mask_overlay_sha256=hashlib.sha256(overlay_path.read_bytes()).hexdigest())
        outcome.update(status='train_ready', metadata=metadata)
    except OverflowError as error:
        outcome.update(status='overlong', statistics=json.loads(str(error)))
    except (OSError, ValueError, KeyError, TypeError) as error:
        outcome.update(status='encoding_unknown', reason=repr(error))
    atomic(receipt, outcome)
    return outcome


def shuffled_order(rows, batch_size, seed):
    """Shuffle complete length buckets and members; keep zero-loss padding last."""
    rng = random.Random(seed)
    ids = sorted(rows, key=lambda i: (rows[i]['sequence_tokens'], i))
    full = len(ids) // batch_size * batch_size
    batches = [ids[i:i + batch_size] for i in range(0, full, batch_size)]
    rng.shuffle(batches)
    for batch in batches:
        rng.shuffle(batch)
    order = [i for batch in batches for i in batch]
    tail = ids[full:]
    rng.shuffle(tail)
    order.extend(tail)
    padding = (-len(order)) % batch_size
    if padding:
        order.extend([ids[0]] * padding)
    return order, padding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    config = CurationConfig.model_validate_json(args.config.read_text())
    root = config.output_root
    curated = read_json(root / 'training_admission_index.json')
    paths = [r['record'] for r in curated['records'] if r['status'] == 'admitted']
    if not paths:
        raise ValueError('No curated V3 trajectories')
    from settings import load_deployment
    from all_llm_supervision import POLICY
    import codec
    import transformers
    preparation = load_deployment()
    model = preparation.student
    context = dict(transformers=transformers.__version__, max_sequence_tokens=config.max_sequence_tokens,
        encoder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        codec_sha256=hashlib.sha256(Path(codec.__file__).read_bytes()).hexdigest(),
        mask_policy=POLICY, mask_sha256=hashlib.sha256(Path(__file__).with_name('all_llm_supervision.py').read_bytes()).hexdigest(),
        model=str(model), model_files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for name in ['config.json', 'tokenizer_config.json', 'tokenizer.json',
                         'processor_config.json', 'preprocessor_config.json', 'chat_template.jinja']
            if (p := model / name).is_file()})
    identity = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    atomic(root / 'encoding_identity.json', dict(identity=identity, **context))
    started, outcomes = time.monotonic(), []
    items = [(p, str(root), config.max_sequence_tokens, identity) for p in paths]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for row in pool.map(encode_one, items, chunksize=1):
            outcomes.append(row)
            if len(outcomes) % 100 == 0 or len(outcomes) == len(items):
                progress = dict(completed=len(outcomes), total=len(items), seconds=time.monotonic() - started,
                    status=dict(Counter(r['status'] for r in outcomes)))
                atomic(root / 'encoding_progress.json', progress)
                print(json.dumps(progress), flush=True)
    rows = {r['id']: r['metadata'] for r in outcomes if r['status'] == 'train_ready'}
    if not rows:
        raise ValueError('No train-ready trajectories after native encoding')
    order, padding = shuffled_order(rows, 64, config.seed)
    snapshot_sha = hashlib.sha256((root / 'snapshot_index.json').read_bytes()).hexdigest()
    batching = dict(algorithm='v3_length_buckets_shuffle_batches_and_members_v1', seed=config.seed,
        batch_size=64, padding_only_at_end=True,
        order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest())
    manifest = dict(mode='no_think', complete=True, rows=rows, order=order,
        unique_samples=len(rows), real_presentations=len(rows), padding=padding, batch_size=64,
        steps_per_epoch=len(order) // 64, selection_identity=snapshot_sha,
        source_manifest_sha256=hashlib.sha256((root / 'training_admission_index.json').read_bytes()).hexdigest(),
        max_sequence_length=config.max_sequence_tokens, targets_truncated=False,
        task_counts=dict(Counter(r['task_key'] for r in rows.values())), batching=batching,
        sequence_tokens=sum(r['sequence_tokens'] for r in rows.values()),
        supervised_tokens=sum(r['supervised_tokens'] for r in rows.values()),
        supervision_revision=POLICY, source_harness=config.harness,
        loss_policy='All native LLM actions; no reasoning, prompts, images, observations, synthetic finish or padding loss')
    manifest_path = root / 'data/no_think/manifest.json'
    atomic(manifest_path, manifest)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    denominators = [dict(step=start // 64 + 1, real_samples=max(0, min(64, len(rows) - start)),
        expected_loss_denominator=sum(rows[i]['supervised_tokens']
            for i in order[start:min(start + 64, len(rows))])) for start in range(0, len(order), 64)]
    atomic(root / 'data/no_think/expected_batch_statistics.json', denominators)
    report = dict(records=len(rows), manifest_sha256=digest, policy=POLICY,
        counts=dict(Counter(r['status'] for r in outcomes)), by_task=manifest['task_counts'],
        sequence_tokens=manifest['sequence_tokens'], supervised_tokens=manifest['supervised_tokens'],
        max_sequence_tokens=config.max_sequence_tokens,
        excluded=[r for r in outcomes if r['status'] != 'train_ready'])
    atomic(root / 'encoding_report.json', report)
    atomic(root / 'data/no_think/COMPLETE.json', report)
    atomic(root / 'data/READY.json', dict(records=len(rows), modes=['no_think'], policy=POLICY,
        manifest_sha256={'no_think': digest}, batching={'no_think': batching}))
    print(json.dumps({k: v for k, v in report.items() if k != 'excluded'}), flush=True)


if __name__ == '__main__':
    main()
