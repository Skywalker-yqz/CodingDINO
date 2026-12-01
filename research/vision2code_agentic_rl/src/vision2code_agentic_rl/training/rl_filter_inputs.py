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
"""Filter whole training videos by duration while preserving a fixed validation set."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def filter_training(source: Path, output: Path, ffprobe: Path, max_seconds: float) -> dict:
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Maximum training video duration must be positive and finite")
    original = json.loads((source / "manifest.json").read_text())
    train = source / "train.jsonl"
    if hashlib.sha256(train.read_bytes()).hexdigest() != original["train_sha256"]:
        raise ValueError("Training manifest changed after its media audit")
    rows = read_rows(train)

    def duration(row):
        if row["modality"] != "video":
            return None
        result = subprocess.run(
            [str(ffprobe), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=duration", "-of", "json", row["input_path"]],
            check=True, capture_output=True, text=True, timeout=120,
        )
        seconds = float(json.loads(result.stdout)["streams"][0]["duration"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid video duration for {row['sample_id']}")
        return seconds

    with ThreadPoolExecutor(max_workers=8) as pool:
        durations = list(pool.map(duration, rows))
    keep = [row for row, seconds in zip(rows, durations)
            if seconds is None or seconds <= max_seconds]
    if not keep:
        raise ValueError("Duration filtering removed every training record")
    retained = {row["sample_id"] for row in keep}
    provenance = [row for row in read_rows(source / "provenance.jsonl")
                  if row["sample_id"] in retained]
    if {row["sample_id"] for row in provenance} != retained:
        raise ValueError("Incomplete source provenance")
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "train.jsonl", keep)
    write_rows(output / "provenance.jsonl", provenance)
    decisions = [dict(sample_id=row["sample_id"], duration_seconds=seconds,
                      retained=row["sample_id"] in retained)
                 for row, seconds in zip(rows, durations) if seconds is not None]
    write_rows(output / "video_duration_audit.jsonl", decisions)
    identities = Counter((r["input_sha256"], r["modality"], r["output"]) for r in keep)
    media = {(row["input_path"], row["input_sha256"]) for row in keep}
    media.update((asset["path"], asset["sha256"])
                 for row in keep for asset in row.get("allowed_assets", {}).values())
    manifest = dict(original)
    manifest.update(
        records=len(keep),
        verified_media_objects=len(media),
        source_counts=dict(Counter(row["source"] for row in provenance)),
        task_counts=dict(Counter(row["task_class"] for row in provenance)),
        train_sha256=hashlib.sha256((output / "train.jsonl").read_bytes()).hexdigest(),
        duplicate_media_tasks=[dict(sha256=k[0], modality=k[1], output=k[2], count=v)
                               for k, v in identities.items() if v > 1],
        duration_filter=dict(max_seconds=max_seconds, original_records=len(rows),
                             removed_records=len(rows)-len(keep),
                             parent_data=str(source.resolve()),
                             parent_train_sha256=original["train_sha256"],
                             policy="Keep images and complete videos at or below the limit; never trim clips"),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def preserve_validation(source: Path, original_train: Path, filtered_train: Path, output: Path) -> dict:
    """A strict training subset cannot introduce an overlap into an audited fixed set."""
    manifest = json.loads((source / "manifest.json").read_text())
    old = original_train / "train.jsonl"
    new = filtered_train / "train.jsonl"
    if hashlib.sha256(old.read_bytes()).hexdigest() != manifest["training_sha256"]:
        raise ValueError("Validation overlap audit does not match the original training set")
    originals = {row["sample_id"]: row for row in read_rows(old)}
    retained = read_rows(new)
    if not retained or any(originals.get(row["sample_id"]) != row for row in retained):
        raise ValueError("Filtered training data must be an unchanged subset")
    validation = source / "validation.jsonl"
    if hashlib.sha256(validation.read_bytes()).hexdigest() != manifest["validation_sha256"]:
        raise ValueError("Fixed validation data changed")
    shutil.copytree(source, output)
    manifest["training_sha256"] = hashlib.sha256(new.read_bytes()).hexdigest()
    manifest["training_subset_audit"] = dict(
        parent_validation=str(source.resolve()),
        parent_training_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
        original_training_records=len(originals), retained_training_records=len(retained),
        unchanged_validation=True,
        overlap_proof="Every retained input row is byte-equivalent after JSON parsing to an audited parent row",
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    args = parser.parse_args()
    report = filter_training(args.source, args.output, args.ffprobe, args.max_seconds)
    preserve_validation(args.validation, args.source, args.output, args.validation_output)
    print(json.dumps({key: report[key] for key in ["records", "source_counts", "task_counts", "duration_filter"]}), flush=True)


if __name__ == "__main__":
    main()
