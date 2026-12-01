"""Exclude shards with no available Compass inputs, without inventing metric values."""

import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(shard):
    shard = Path(shard)
    index = shard / 'index.json'
    coverage = shard / 'compass/coverage.json'
    rows = [row for row in json.loads(index.read_text())
            if row['benchmark'] == 'code2video_compass_v2v']
    assert all(row['input_available'] is False and row['status'] == 'missing_input'
               and row['submitted'] is False for row in rows)
    records = json.loads(coverage.read_text())
    assert records == [dict(id=row['original_id'], status='input_missing') for row in rows]
    for name in ['inputs', 'generated']:
        folder = shard / 'compass' / name
        assert folder.is_dir() and not list(folder.iterdir()), folder
    assert not list((shard / 'compass_metrics').glob('[0-9][0-9].json'))
    return dict(protocol='compass_no_available_input_v1', available_inputs=0,
                excluded_input_ids=[row['original_id'] for row in rows],
                index_sha256=digest(index), coverage_sha256=digest(coverage),
                agent_generation_calls=0, metric_inference_calls=0,
                assigned_sample_scores=0,
                reason='All Compass inputs in this shard are unavailable; no attempted task or metric domain exists.')


def verify(shard):
    path = Path(shard) / 'compass_metrics/empty_domain.json'
    if not path.exists():
        return False
    assert json.loads(path.read_text()) == evidence(shard)
    return True
