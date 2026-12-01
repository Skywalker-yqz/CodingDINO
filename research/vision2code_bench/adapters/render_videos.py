from paths import FFMPEG
"""Render submitted time-hook programs at 30FPS in the isolated Vision2Code Harness v1 runtime."""

import argparse
import base64
import fcntl
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

try:
    import vision2code_agentic_rl.harness.vision2code_harness_v1  # noqa: F401
    from vision2code_agentic_rl.harness.vision2code_harness_v1.runtime import prepare
except ImportError:
    import svg_agentic_rl.harness.vision2code_harness_v1  # noqa: F401
    from svg_agentic_rl.harness.vision2code_harness_v1.runtime import prepare

from export_submissions import read_blob
from vision2code.runtime import jail_runtime


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--harness", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--pool-size", type=int, default=8)
    p.add_argument("--frame-chunk", type=int, default=32)
    a = p.parse_args()

    a.output.mkdir(parents=True, exist_ok=True)
    h = json.loads(a.harness.read_text())
    profile = h["runtime_profiles"]["video_html"]
    origin = Path(profile["base"])
    fp = hashlib.sha256((origin / "manifest.json").read_bytes()).hexdigest()
    ident = hashlib.sha256(
        (str(origin.resolve()) + fp).encode()
        + ((origin / "render_policy.json").read_bytes() if (origin / "render_policy.json").exists() else b"")
    ).hexdigest()[:16]
    runtime = None
    for parent in sorted(Path("/tmp").glob("v2c-*")) + sorted(Path("/tmp").glob("official-video-*")):
        cand = parent / ident
        ready = cand / "READY.json"
        if ready.is_file() and (cand / "rootfs/dev/null").exists():
            try:
                if json.loads(ready.read_text()).get("source_manifest_sha256") == fp:
                    runtime = str(cand)
                    break
            except Exception:
                continue
    if runtime is None:
        lock_f = Path("/tmp/official-video-shared.lock").open("w")
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            minimal = a.output / f"runtime_source_{a.rank}.json"
            minimal.write_text(
                json.dumps({"shell_base": profile["base"], "runtime_profiles": {"video_html": profile}})
            )
            config = prepare(
                minimal,
                Path("/tmp/official-video-shared"),
                a.output / f"runtime_{a.rank}.json",
            )
            runtime = json.loads(config.read_text())["runtime_profiles"]["video_html"]["base"]
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
    worker = a.output / "temporal_png_worker.py"
    code = Path(jail_runtime.__file__).with_name("temporal_worker.py").read_text()
    old = "direct_capture = kind == 'threejs' and cfg.get('capture_surface', False)"
    assert old in code
    code = code.replace(old, "direct_capture = True")
    worker.write_text(code)
    ffmpeg = FFMPEG

    rows = [
        r
        for r in json.loads(a.index.read_text())
        if r["submitted"]
        and r["benchmark"]
        in ("animweb_bench_official", "animation2web", "code2video_compass_v2v")
    ]
    rows = rows[: a.limit] if a.limit else rows
    rows = rows[a.rank :: a.world_size]

    for r in rows:
        dest = a.output / r["benchmark"] / r["original_id"]
        dest.mkdir(parents=True, exist_ok=True)
        video = dest / "render.mp4"
        audit = dest / "render_receipt.json"
        if video.is_file() and audit.is_file():
            saved = json.loads(audit.read_text())
            if saved["artifact_sha256"] != r["artifact_sha256"] or saved["fps"] != a.fps:
                raise ValueError("Existing render provenance mismatch")
            continue
        started = time.monotonic()
        receipt = json.loads(Path(r["receipt"]).read_text())
        episode = receipt["episode"]
        store = Path(r["receipt"]).parent / "store"
        task = json.loads(read_blob(store, episode["task_ref"]))
        artifact = json.loads(read_blob(store, episode["submitted_ref"]))
        duration = task["video"]["duration_seconds"]
        count = math.ceil(duration * a.fps)
        obs = task["observations"][0]
        files = {
            name: base64.b64encode(read_blob(store, blob)).decode()
            for name, blob in {**artifact.get("assets", {}), **artifact["files"]}.items()
        }
        tmp = video.with_suffix(".partial.mp4")
        cmd = [
            str(ffmpeg),
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(a.fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        try:
            with (dest / "ffmpeg.log").open("w") as log:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
                try:
                    chunk = max(16, a.frame_chunk)
                    for start in range(0, count, chunk):
                        observations = [
                            dict(obs, id=f"official_frame_{i:06d}", time_seconds=i / a.fps)
                            for i in range(start, min(start + chunk, count))
                        ]
                        payload = dict(
                            task_type=artifact["task_type"],
                            entrypoint=artifact["entrypoint"],
                            files=files,
                            observations=observations,
                            temporal=dict(
                                max_frames_per_render=len(observations),
                                software_canvas=True,
                                validate_webgl_uniforms=True,
                                independent_frames=True,
                            ),
                        )
                        cfg = dict(
                            base=runtime,
                            trusted_worker_source=str(worker),
                            timeout_sec=600,
                            cpu_seconds=600,
                            jail_memory_bytes=6 * 1024**3,
                            jail_pool_size=max(2, a.pool_size),
                        )
                        result = jail_runtime.execute(payload, cfg)
                        if result.get("status") != "ok":
                            raise RuntimeError(
                                json.dumps({k: v for k, v in result.items() if k != "observations"})[:6000]
                            )
                        if len(result["observations"]) != len(observations):
                            raise ValueError("Missing rendered frames")
                        for frame in result["observations"]:
                            proc.stdin.write(base64.b64decode(frame["png"]))
                    proc.stdin.close()
                    if proc.wait(timeout=120):
                        raise RuntimeError("ffmpeg failed")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            tmp.replace(video)
            audit.write_text(
                json.dumps(
                    dict(
                        status="ok",
                        artifact_sha256=r["artifact_sha256"],
                        fps=a.fps,
                        frames=count,
                        duration_seconds=duration,
                        viewport=[obs["width"], obs["height"]],
                        seconds=time.monotonic() - started,
                        render_contract="Exact submitted source; fresh paused page at every timestamp; native time hook; PNGframes to H264CRF18; no reference pixels in generated video",
                        worker_sha256=hashlib.sha256(code.encode()).hexdigest(),
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(r["sample_id"], "rendered", count, flush=True)
        except Exception as e:
            (dest / "render_error.json").write_text(
                json.dumps(dict(error=str(e), artifact_sha256=r["artifact_sha256"]), indent=2)
                + "\n"
            )
            print(r["sample_id"], "render_error", str(e), flush=True)


if __name__ == "__main__":
    main()
