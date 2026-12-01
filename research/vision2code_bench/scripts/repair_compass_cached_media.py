"""Recover missing official clips from intact cached source containers."""

import argparse
import hashlib
import json
import os
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def probe(path: Path, ffprobe: Path) -> dict:
    result = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    metadata = json.loads(result.stdout)
    if not any(row.get("codec_type") == "video" for row in metadata.get("streams", [])):
        raise ValueError("Cached media has no video stream")
    metadata["duration"] = float(metadata["format"]["duration"])
    return metadata


def repair(record: dict, root: Path, ffmpeg: Path) -> dict:
    folder = root / "materialized" / record["task_id"]
    output = folder / "target.mp4"
    receipt = dict(
        task_id=record["task_id"],
        reference_url=record["reference_url"],
        start_s=record["keyclip_start_s"],
        end_s=record["keyclip_end_s"],
    )
    if output.exists():
        return dict(receipt, status="already_present")
    saved = json.loads((folder / "official_record.json").read_text())
    keys = ["task_id", "reference_url", "keyclip_start_s", "keyclip_end_s"]
    if any(saved.get(key) != record.get(key) for key in keys):
        raise ValueError("Cached source provenance differs from the official record")
    start, end = float(receipt["start_s"]), float(receipt["end_s"])
    if not 0 <= start < end:
        raise ValueError("Invalid official clip interval")
    ffprobe = ffmpeg.with_name("ffprobe")
    candidates = []
    for path in sorted(folder.glob("source.*")):
        if path.suffix not in {".mp4", ".webm", ".ogv", ".ogg", ".mkv", ".mov", ".avi"}:
            continue
        if path.stat().st_size < 1024:
            continue
        try:
            metadata = probe(path, ffprobe)
        except (ValueError, subprocess.SubprocessError):
            continue
        if metadata["duration"] + 0.25 >= end:
            candidates.append((path, metadata))
    if not candidates:
        return dict(receipt, status="no_cached_source_covering_official_interval")
    source, metadata = candidates[0]
    temporary = folder / f"target.recovery-{uuid.uuid4().hex}.mp4"
    command = [
        str(ffmpeg),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source),
        "-ss",
        str(start),
        "-t",
        str(end - start),
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(temporary),
    ]
    try:
        subprocess.run(command, capture_output=True, text=True, timeout=300, check=True)
        result = probe(temporary, ffprobe)
        if abs(result["duration"] - (end - start)) > 0.25:
            raise ValueError("Recovered clip differs from the official interval")
        subprocess.run(
            [
                str(ffmpeg),
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(temporary),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        source_hash, target_hash = sha256(source), sha256(temporary)
        os.link(temporary, output)  # Never replace an existing benchmark target.
        completed = dict(
            receipt,
            status="recovered",
            source=str(source),
            source_sha256=source_hash,
            source_duration=metadata["duration"],
            output=str(output),
            sha256=target_hash,
            duration=result["duration"],
            command=command,
            original_container_preserved=True,
            official_timestamps_preserved=True,
            full_video_decode_passed=True,
        )
        (folder / "media_recovery.json").write_text(
            json.dumps(completed, indent=2) + "\n"
        )
        return completed
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.data / "raw/all/v2v/records.jsonl").read_text().splitlines()
    ]
    rows = [
        row
        for row in rows
        if not (args.data / "materialized" / row["task_id"] / "target.mp4").is_file()
    ]

    def one(record: dict) -> dict:
        try:
            return repair(record, args.data, args.ffmpeg)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return dict(task_id=record["task_id"], status="error", error=str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.output.open("x") as stream,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for result in pool.map(one, rows):
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            if result["status"] == "recovered":
                print(result["task_id"], result["status"], flush=True)


if __name__ == "__main__":
    main()
