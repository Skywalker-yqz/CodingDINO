"""Decode the frozen available benchmark inputs without changing any media."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(row, ffmpeg):
    path = Path(row["input_path"])
    result = dict(
        sample_id=row["sample_id"], benchmark=row["benchmark"], path=str(path)
    )
    if not row["input_available"]:
        if path.is_file():
            raise ValueError("Availability changed after cohort freeze")
        return dict(result, status="expected_missing_input")
    before = path.stat()
    actual = sha256(path)
    if actual != row["input_sha256"]:
        raise ValueError("Input bytes differ from the frozen cohort")
    if row["modality"] == "image":
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        details = dict(width=width, height=height)
    elif row["modality"] == "video":
        probe = subprocess.run(
            [
                str(ffmpeg.with_name("ffprobe")),
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        metadata = json.loads(probe.stdout)
        stream = next(
            item for item in metadata["streams"] if item["codec_type"] == "video"
        )
        width, height = stream["width"], stream["height"]
        duration = float(metadata["format"]["duration"])
        if duration <= 0:
            raise ValueError("Non-positive video duration")
        expected = None
        if row["benchmark"] == "code2video_compass_v2v":
            official = json.loads((path.parent / "official_record.json").read_text())
            if official["task_id"] != row["original_id"]:
                raise ValueError("Compass provenance does not match the frozen task")
            expected = float(official["keyclip_end_s"]) - float(
                official["keyclip_start_s"]
            )
            if expected <= 0 or abs(duration - expected) > 0.25:
                raise ValueError(
                    "Video duration differs from the official clip interval"
                )
        decoded = subprocess.run(
            [
                str(ffmpeg),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "1",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-an",
                "-progress",
                "pipe:1",
                "-nostats",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        frames = [
            int(line.removeprefix("frame="))
            for line in decoded.stdout.splitlines()
            if line.startswith("frame=")
        ]
        if not frames or frames[-1] <= 0:
            raise ValueError("Full decode produced no video frames")
        details = dict(
            width=width,
            height=height,
            duration=duration,
            decoded_frames=frames[-1],
            official_clip_duration=expected,
        )
    else:
        raise ValueError("Unsupported frozen input modality")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Input changed during validation")
    if width <= 0 or height <= 0:
        raise ValueError("Invalid decoded image dimensions")
    return dict(result, status="valid", sha256=actual, full_decode=True, **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("Use between one and sixteen CPU media workers")
    raw = args.cohort.read_bytes()
    rows = json.loads(raw)
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Frozen cohort must contain unique, nonempty sample IDs")
    started = time.time()
    totals = Counter()
    by_benchmark = {}

    def one(row):
        try:
            return verify(row, args.ffmpeg)
        except (
            OSError,
            ValueError,
            KeyError,
            StopIteration,
            subprocess.SubprocessError,
        ) as error:
            return dict(
                sample_id=row["sample_id"],
                benchmark=row["benchmark"],
                status="invalid",
                error=str(error),
                stderr=str(getattr(error, "stderr", None) or "")[-2000:],
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.output.open("x") as log,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for index, result in enumerate(pool.map(one, rows), 1):
            log.write(json.dumps(result) + "\n")
            log.flush()
            totals[result["status"]] += 1
            by_benchmark.setdefault(result["benchmark"], Counter())[
                result["status"]
            ] += 1
            if index % 100 == 0 or result["status"] == "invalid":
                print(
                    json.dumps(
                        dict(processed=index, total=len(rows), statuses=dict(totals))
                    ),
                    flush=True,
                )
    summary = dict(
        scope="SHA256 and full decode of the frozen available inputs",
        available_inputs_decode_passed=totals["invalid"] == 0,
        full_cohort_available=totals["expected_missing_input"] == 0,
        records=len(rows),
        statuses=dict(totals),
        by_benchmark=by_benchmark,
        cohort_sha256=hashlib.sha256(raw).hexdigest(),
        auditor_sha256=sha256(Path(__file__)),
        elapsed_seconds=time.time() - started,
        media_modified=False,
    )
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary), flush=True)
    if totals["invalid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
