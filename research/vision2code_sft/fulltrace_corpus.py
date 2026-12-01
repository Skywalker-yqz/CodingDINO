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
"""Seal both training manifests only when every complete trajectory is encoded."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from fulltrace_encode import POLICY, write


def order_rows(rows, seed):
    rng = random.Random(seed)
    ids = sorted(rows, key=lambda i: (rows[i]["sequence_tokens"], i))
    full = len(ids) // 64 * 64
    batches = [ids[i : i + 64] for i in range(0, full, 64)]
    rng.shuffle(batches)
    for batch in batches:
        rng.shuffle(batch)
    order = [ident for batch in batches for ident in batch]
    tail = ids[full:]
    rng.shuffle(tail)
    order += tail
    padding = (-len(order)) % 64
    return order + [ids[0]] * padding, padding


def seal(export_manifest, encoded, output, seed):
    export = json.loads(export_manifest.read_text())
    if not export["complete"]:
        raise ValueError("Export has unresolved original trace exceptions")
    expected = {r["id"]: r for r in export["records"] if r["status"] == "complete"}
    summaries = {}
    tokenizer = None
    for mode in ("no_think", "think"):
        receipts = {
            ident: json.loads(
                (encoded / mode / "encoding" / (ident + ".json")).read_text()
            )
            for ident in expected
        }
        failures = {i: r for i, r in receipts.items() if r["status"] != "encoded"}
        if failures:
            write(output / (mode + "_unresolved.json"), failures)
            raise ValueError(
                f"{mode}: {len(failures)} complete trajectories require encoding recovery"
            )
        identities = {r["encoder_identity"] for r in receipts.values()}
        if len(identities) != 1:
            raise ValueError(
                "Training tensors must share one qualified encoder identity"
            )
        rows = {i: r["metadata"] for i, r in receipts.items()}
        for ident, meta in rows.items():
            source = Path(meta["source_record"]).read_bytes()
            if (
                meta["source_record"] != expected[ident]["record"]
                or meta["source_record_sha256"] != hashlib.sha256(source).hexdigest()
                or meta["supervision_revision"] != POLICY
                or meta["native_finish_turns_supervised"] < 1
                or meta["targets_truncated"]
            ):
                raise ValueError(
                    "Training source, native finish or complete-target identity changed"
                )
            if meta["length_terminated_turns_without_synthetic_eos"]:
                from fulltrace_mask_overlay import attach

                if tokenizer is None:
                    from codec import MODEL
                    from transformers import AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(
                        MODEL,
                        local_files_only=True,
                    )
                rows[ident] = attach(meta, json.loads(source), output, mode, tokenizer)
        order, padding = order_rows(rows, seed)
        manifest = dict(
            mode=mode,
            complete=True,
            rows=rows,
            order=order,
            unique_samples=len(rows),
            real_presentations=len(rows),
            padding=padding,
            batch_size=64,
            steps_per_epoch=len(order) // 64,
            max_sequence_length=262144,
            supervision_revision=POLICY,
            encoder_identity=next(iter(identities)),
            source_harness="vision2code_harness_v3",
            targets_truncated=False,
            source_export_manifest=str(export_manifest),
            source_export_manifest_sha256=hashlib.sha256(
                export_manifest.read_bytes()
            ).hexdigest(),
            task_counts=dict(Counter(r["task_key"] for r in rows.values())),
            sequence_tokens=sum(r["sequence_tokens"] for r in rows.values()),
            supervised_tokens=sum(r["supervised_tokens"] for r in rows.values()),
            batching=dict(
                seed=seed,
                unit="complete_native_trajectory",
                padding_loss=0,
                order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
            ),
        )
        path = output / mode / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise FileExistsError("A sealed training corpus is immutable")
        else:
            write(path, manifest)
        summaries[mode] = dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            records=len(rows),
            padding=padding,
            steps=manifest["steps_per_epoch"],
        )
    write(output / "READY.json", dict(complete=True, modes=summaries, policy=POLICY))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("export-manifest", "encoded", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.export_manifest = args.export_manifest.resolve()
    args.output = args.output.resolve()
    print(
        json.dumps(seal(args.export_manifest, args.encoded, args.output, args.seed)),
        flush=True,
    )


if __name__ == "__main__":
    main()
