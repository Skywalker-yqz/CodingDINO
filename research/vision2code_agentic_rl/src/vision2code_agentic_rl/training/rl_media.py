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

"""Copy exact input and permitted-asset bytes into an owned RL media snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field

from vision2code_agentic_rl.harness.common.workspace import atomic_write
from vision2code_agentic_rl.harness.vision2code_harness_v1.input_media import media_object_path


class MediaSnapshotSettings(BaseModel, extra="forbid"):
    train: Path
    validation: Path
    fallback_roots: dict[Path, Path] = Field(default_factory=dict)
    verification_workers: int = Field(default=8, ge=1)


def prepare_media_snapshot(settings: MediaSnapshotSettings, output: Path) -> dict:
    """Preserve record identity, using a fallback only when its bytes match."""
    output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    counts = {}
    hashes = {}
    for split, source in [
        ("train", settings.train),
        ("validation", settings.validation),
    ]:
        data = source.read_bytes()
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        counts[split] = len(rows)
        hashes[split] = hashlib.sha256(data).hexdigest()
        for row in rows:
            media = [(Path(row["input_path"]), row["input_sha256"])]
            media.extend(
                (Path(asset["path"]), asset["sha256"])
                for asset in row.get("allowed_assets", {}).values()
            )
            for path, sha in media:
                destination = media_object_path(output, path, sha)
                key = destination.name
                entry = inputs.setdefault(
                    key, dict(sha256=sha, source=path, candidates=[])
                )
                candidates = [path]
                for old, backup in sorted(
                    settings.fallback_roots.items(),
                    key=lambda pair: len(pair[0].parts),
                    reverse=True,
                ):
                    if path.is_relative_to(old):
                        candidates.append(backup / path.relative_to(old))
                entry["candidates"].extend(
                    p for p in candidates if p not in entry["candidates"]
                )

    def copy(entry: dict) -> dict:
        sha = entry["sha256"]
        selected = None
        content = None
        for candidate in entry["candidates"]:
            try:
                candidate_bytes = candidate.read_bytes()
            except FileNotFoundError:
                continue
            if hashlib.sha256(candidate_bytes).hexdigest() == sha:
                selected, content = candidate, candidate_bytes
                break
        if selected is None or content is None:
            raise ValueError(f"No exact input-media copy for {entry['source']} ({sha})")
        destination = media_object_path(output, entry["source"], sha)
        atomic_write(destination, content)
        destination.chmod(0o444)
        return dict(
            sha256=sha,
            path=str(destination.relative_to(output)),
            size=len(content),
            original_path=str(entry["source"]),
            selected_source=str(selected),
        )

    with ThreadPoolExecutor(max_workers=settings.verification_workers) as pool:
        objects = list(pool.map(copy, inputs.values()))
    report = dict(
        schema="vision2code.input_media_snapshot.v1",
        complete=True,
        utc=datetime.now(timezone.utc).isoformat(),
        train_sha256=hashes["train"],
        validation_sha256=hashes["validation"],
        train_records=counts["train"],
        validation_records=counts["validation"],
        media_objects=len(objects),
        copied_bytes=sum(item["size"] for item in objects),
        relocated_objects=sum(
            item["original_path"] != item["selected_source"] for item in objects
        ),
        objects=objects,
    )
    atomic_write(
        output / "manifest.json", (json.dumps(report, indent=2) + "\n").encode()
    )
    return report


def validate_media_snapshot(
    root: Path, *, train_sha256: str, validation_sha256: str
) -> str:
    """Bind a completed snapshot to the unchanged native dataset records."""
    manifest = root / "manifest.json"
    content = manifest.read_bytes()
    report = json.loads(content)
    if (
        report["schema"] != "vision2code.input_media_snapshot.v1"
        or report["complete"] is not True
        or report["train_sha256"] != train_sha256
        or report["validation_sha256"] != validation_sha256
    ):
        raise ValueError("Input-media snapshot belongs to different dataset records")
    if report["media_objects"] != len(report["objects"]):
        raise ValueError("Input-media snapshot object count changed")
    for item in report["objects"]:
        expected = media_object_path(root, Path(item["original_path"]), item["sha256"])
        if (
            expected != root.resolve() / item["path"]
            or expected.stat().st_size != item["size"]
        ):
            raise ValueError("Input-media snapshot object is missing or changed")
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    settings = MediaSnapshotSettings.model_validate_json(args.settings.read_text())
    result = prepare_media_snapshot(settings, args.output)
    print(
        json.dumps({key: value for key, value in result.items() if key != "objects"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
