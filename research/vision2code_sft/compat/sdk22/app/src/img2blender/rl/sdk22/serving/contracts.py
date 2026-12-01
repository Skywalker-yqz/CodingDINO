"""Immutable experiment contracts; no GPU/runtime imports required."""
from dataclasses import asdict, dataclass
from collections import Counter
import hashlib
import json

@dataclass(frozen=True)
class Case:
    name: str
    pool: str
    tp: int = 4
    batch: int = 1
    fa: int = 2
    prefix: bool = False
    mtp: int = 0
    attention_splits: int = 2
    prefill: int = 2048
    kind: str = "rollout"
    components: str = "native"

    def validate(self):
        assert self.tp in (2, 4, 8)
        assert self.batch in (1, 2, 4, 8)
        assert self.fa in (2, 3) and self.mtp in (0, 1, 2)
        assert self.prefill in (2048, 4096, 8192)
        assert self.pool in "ABCD"
        assert not (self.prefix and self.mtp), "Combined features need separate qualification"
        return asdict(self)

def cases():
    base='gemm+norm+ordered+plaoff+rope+vision+gdn+gnorm+conv+vrotary+attnbound'
    return [Case(f'headfixed-{sample}-b{b}', 'A', batch=b, fa=2, prefill=2048, components=base+'+headfixed') for sample in ('f9','x','y') for b in (1,2)]

def repad(rows):
    unique = {}; duplicates = []
    for row in rows:
        key = row["task_id"]
        if key in unique:
            # Preserve only the original sample identity; semantic payload must agree.
            a = {k: v for k, v in unique[key].items() if k != "sample_id"}
            b = {k: v for k, v in row.items() if k != "sample_id"}
            if a != b: raise ValueError(f"Conflicting duplicate: {key}")
            duplicates.append(row["sample_id"])
        else: unique[key] = row
    if len(unique) != 4595: raise ValueError(f"Expected 4595 tasks, got {len(unique)}")
    output = list(unique.values())
    padding = []
    while len(output) % 4:
        source = output[len(padding)]
        row = dict(source, sample_id=f"eff128:pad:{len(padding)}:{source['task_id']}")
        padding.append({"source_sample_id": source["sample_id"], "sample_id": row["sample_id"], "task_id": row["task_id"]})
        output.append(row)
    assert len(output) == 4596
    assert len({r['sample_id'] for r in output}) == len(output)
    return output, dict(unique_tasks=4595, records=4596, steps=1149,
                        removed_duplicate_sample_ids=duplicates, padding=padding)

def replay_batches(index):
    groups = {}
    for row in index["rows"]: groups.setdefault(row["task_id"], []).append(row)
    assert len(groups) == 8 and all(len(x) == 8 for x in groups.values())
    keys = sorted(groups)
    return [dict(batch=i, groups=keys[i*4:(i+1)*4],
                 rows=[r for k in keys[i*4:(i+1)*4] for r in sorted(groups[k],key=lambda r:r["request_id"])])
            for i in range(2)]

def gate_passes(report):
    return (report.get("passed") is True and report.get("finite") is True
            and report.get("tokens", 0) > 0
            and 0 <= report.get("raw_max", float("inf")) <= 1e-4
            and 0 <= report.get("probability_max", float("inf")) <= 1e-5)

def sha(data):
    return hashlib.sha256(data).hexdigest()
