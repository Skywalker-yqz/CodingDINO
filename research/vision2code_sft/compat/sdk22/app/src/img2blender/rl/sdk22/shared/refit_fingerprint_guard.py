"""Check actual tensor hashes across corresponding TP shards before admission."""
import json
from pathlib import Path


def verify_replicas(receipts, version, tp_size=4):
    if not receipts:
        raise RuntimeError('No actual weight fingerprints')
    signatures = []
    for receipt in receipts:
        if receipt.get('version') != version:
            raise RuntimeError('Fingerprint receipt has the wrong weight version')
        report = json.loads(Path(receipt['path']).read_text())
        if report.get('version') != version:
            raise RuntimeError('Stored fingerprint has the wrong weight version')
        ranks = report.get('weights', [])
        if len(ranks) != tp_size or {r.get('tp_rank') for r in ranks} != set(range(tp_size)):
            raise RuntimeError('Incomplete or duplicate TP weight fingerprints')
        signature = {}
        for rank in ranks:
            parameters = rank.get('parameters', {})
            if rank.get('coverage') != 'every byte of every named parameter' or not parameters:
                raise RuntimeError('Fingerprint does not cover actual full parameters')
            for name, value in parameters.items():
                digest = value.get('sha256', '')
                if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                    raise RuntimeError('Invalid parameter digest: ' + name)
                if not isinstance(value.get('bytes'), int) or value['bytes'] <= 0:
                    raise RuntimeError('Empty parameter fingerprint: ' + name)
            signature[rank['tp_rank']] = parameters
        signatures.append(signature)
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise RuntimeError('Actual loaded weights differ between rollout replicas')
    return {'version': version, 'replicas': len(signatures), 'tp_size': tp_size,
            'parameters_per_replica': sum(len(p) for p in signatures[0].values()),
            'all_actual_shards_equal': True}
