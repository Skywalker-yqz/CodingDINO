"""Acquire exact official Compass intervals; record failures without replacing tasks."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

from settings import load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--workers", type=int, default=12)
a = p.parse_args()
c = load(a.config)
D = c["data_root"]
root = D / "video2code/compass_official_full"
old = D / "video2code/code2video_compass_v2v"
runtime = c["ffmpeg"].parent
rows = [
    json.loads(x) for x in (root / "raw/all/v2v/records.jsonl").read_text().splitlines()
]
env = {**os.environ, "PATH": str(runtime) + os.pathsep + os.environ["PATH"]}


def probe(p):
    r = subprocess.run(
        [
            str(runtime / "ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(p),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return float(json.loads(r.stdout)["format"]["duration"])


def one(r):
    ident = r["task_id"]
    p = root / "materialized" / ident
    p.mkdir(parents=True, exist_ok=True)
    (p / "official_record.json").write_text(json.dumps(r, indent=2) + "\n")
    (p / "prompt.txt").write_text(r["prompt"])
    out = p / "target.mp4"
    log = p / "media_download.log"
    try:
        start, end = r.get("keyclip_start_s"), r.get("keyclip_end_s")
        if start is None or end is None or end <= start:
            raise ValueError("Invalid official interval")
        prev = old / "materialized" / ident
        record = prev / "official_record.json"
        same = False
        if record.exists():
            before = json.loads(record.read_text())
            same = all(
                before.get(k) == r.get(k)
                for k in ("reference_url", "keyclip_start_s", "keyclip_end_s")
            )
        if not out.exists() and same and (prev / "target.mp4").exists():
            out.symlink_to(prev / "target.mp4")
        if not out.exists():
            source = p / "source.mp4"
            with log.open("a") as f:
                if not source.exists():
                    subprocess.run(
                        [
                            str(runtime / "python"),
                            "-m",
                            "yt_dlp",
                            "--no-playlist",
                            "--socket-timeout",
                            "20",
                            "--retries",
                            "1",
                            "--fragment-retries",
                            "1",
                            "--merge-output-format",
                            "mp4",
                            "--remux-video",
                            "mp4",
                            "-f",
                            "bv*+ba/b",
                            "-o",
                            str(p / "source.%(ext)s"),
                            r["reference_url"],
                        ],
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        timeout=240,
                        check=True,
                    )
                if probe(source) + 0.25 < end:
                    raise ValueError("Source too short")
                partial = p / "target.partial.mp4"
                subprocess.run(
                    [
                        str(runtime / "ffmpeg"),
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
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
                        str(partial),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    check=True,
                )
                if abs(probe(partial) - (end - start)) > 0.25:
                    raise ValueError("Wrong extracted duration")
                partial.replace(out)
        duration = probe(out)
        if abs(duration - (end - start)) > 0.25:
            raise ValueError("Wrong saved duration")
        return {
            "id": ident,
            "status": "ok",
            "path": str(out),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "duration": duration,
            "reused": out.is_symlink(),
        }
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return {"id": ident, "status": "error", "error": str(e), "log": str(log)}


with (
    (root / "media-receipts.jsonl").open("w") as log,
    concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool,
):
    for receipt in pool.map(one, rows):
        log.write(json.dumps(receipt) + "\n")
        log.flush()
        print(receipt["id"], receipt["status"], flush=True)
