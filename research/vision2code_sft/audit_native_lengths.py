# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Count native full-trace tokens without materializing all image pixels."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from codec import (
    image_paths,
    messages_for,
    processor,
    project_raw_tool_arguments,
    template_options,
)
from PIL import Image

G_PROCESSOR = None


def initialize():
    global G_PROCESSOR
    G_PROCESSOR = processor()


@lru_cache(maxsize=8192)
def image_size(path: str) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(274) in (5, 6, 7, 8):
            width, height = height, width
    return height, width


def count_tokens(record: dict, mode: str, native_processor) -> dict:
    messages = messages_for(record, mode)
    paths = image_paths(messages)
    messages, _ = project_raw_tool_arguments(messages, native_processor)
    text = native_processor.apply_chat_template(
        messages, tools=record.get('tools', []), tokenize=False, **template_options(mode))
    ids = native_processor.tokenizer.encode(text, add_special_tokens=False)
    image_id = native_processor.tokenizer.convert_tokens_to_ids(native_processor.image_token)
    if ids.count(image_id) != len(paths):
        raise ValueError('Image placeholder count differs from native images')
    image_processor = native_processor.image_processor
    counts = [image_processor.get_number_of_image_patches(*image_size(path), {})
              // image_processor.merge_size ** 2 for path in paths]
    total = len(ids) - len(paths) + sum(counts)
    return dict(mode=mode, sequence_tokens=total, images=len(paths),
                image_tokens=sum(counts), over_262144=total > 262144,
                template_sha256=hashlib.sha256(text.encode()).hexdigest())


def audit_row(row: dict) -> dict:
    raw = Path(row['source_record']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['source_record_sha256']:
        raise ValueError('Original training record changed: ' + row['id'])
    record = json.loads(raw)
    return dict(id=row['id'], source_record=row['source_record'],
                modes=[count_tokens(record, mode, G_PROCESSOR) for mode in ('no_think', 'think')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = list(manifest['rows'].values())
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.output / 'lengths.jsonl').open('x') as stream:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            for result in pool.map(audit_row, rows, chunksize=8):
                stream.write(json.dumps(result) + '\n')
                stream.flush()
                results.append(result)
                if len(results) % 100 == 0:
                    print(json.dumps(dict(processed=len(results), total=len(rows))), flush=True)
    summary = dict(complete=True, records=len(results), modes={})
    for mode in ('no_think', 'think'):
        values = sorted(m['sequence_tokens'] for row in results for m in row['modes'] if m['mode'] == mode)
        summary['modes'][mode] = dict(min=min(values), max=max(values),
                                    mean=sum(values) / len(values), median=values[len(values)//2],
                                    over_262144=sum(v > 262144 for v in values))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
