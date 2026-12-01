"""The only host-side Blender execution path, used by data and RL."""

import asyncio
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from vision2code._vendor.blender.compat import (
    BlenderConfig,
    InfrastructureError,
    file_hash,
    read_json,
    write_json,
)

WORKER_FILES = (
    "worker.py",
    "inspector.py",
    "tracing.py",
    "camera.py",
    "sandbox.py",
    "failures.py",
    "signatures.py",
)
ARTIFACT_FILES = ("color.png", "white.png", "alternate.png", "silhouette.png", "scene.blend")


@contextmanager
def execution_slot(slots, cancelled):
    """Let cancelled work leave the queue without waiting for another render."""
    acquired = False
    while not cancelled.is_set():
        if slots.acquire(timeout=0.1):
            acquired = True
            break
    try:
        yield acquired and not cancelled.is_set()
    finally:
        if acquired:
            slots.release()


def stop_process(proc):
    """Kill and reap only the process group created for this execution."""
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # It exited between poll and kill; wait still reaps it.
        proc.wait()


def remove_job(job):
    """Retry transient shared-storage directory visibility after reaping Blender."""
    for attempt in range(5):
        try:
            shutil.rmtree(job)
            return
        except OSError as exc:
            if exc.errno != errno.ENOTEMPTY or attempt == 4:
                raise
            time.sleep(0.1 * 2**attempt)


def stage_workspace(job, files, assets, entrypoint, uid):
    """Stage untrusted paths below a separate read-only source root, never worker.py."""
    if entrypoint not in files or set(files) & set(assets):
        raise ValueError('Missing entrypoint or overlapping source/asset paths')
    paths = {**files, **assets}
    for name, contents in paths.items():
        p = PurePosixPath(name)
        if (not name or str(p) != name or p.is_absolute() or '..' in p.parts
                or '\\' in name or ':' in name or '\x00' in name):
            raise ValueError('Unsafe Blender workspace path')
        if not isinstance(contents, (str, bytes)):
            raise TypeError('Workspace files must be text or bytes')
    root = job / 'workspace'
    root.mkdir()
    for name, contents in paths.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents.encode() if isinstance(contents, str) else contents)
        os.chown(target, uid, uid)
        target.chmod(0o444)
    for path in sorted([root, *[p for p in root.rglob('*') if p.is_dir()]], key=lambda x: len(x.parts), reverse=True):
        os.chown(path, uid, uid)
        path.chmod(0o555)


def process_outcome(report, returncode, timed_out):
    """An unfinished worker report cannot attribute a native crash to model code."""
    result = dict(report)
    if timed_out or returncode == -signal.SIGXCPU:
        kind = (
            "model" if report.get("execution_stage") in ("source", "render") else "infrastructure"
        )
        result.update(
            status="failed", error_kind=kind, error="Blender execution time budget exceeded"
        )
    elif returncode < 0 or (
        returncode and (not report.get("error") or report.get("status") in ("ok", "diagnostic"))
    ):
        result.update(
            status="failed",
            error_kind="infrastructure",
            error=f"Blender exited {returncode} without a completed failure report; inspect execution.log and blender.crash.txt",
        )
    return result


class BlenderExecutor:
    def __init__(self, config: BlenderConfig):
        self.config = config
        self.slots = threading.BoundedSemaphore(config.workers)
        self.directory = Path(__file__).parent
        self.sources = {
            name: file_hash(self.directory / name) for name in (*WORKER_FILES, "launcher.py")
        }

    def identity(self):
        # Host-only lease manager; isolated workers omit host Python packages.
        from nemo_rl_runtime.uid_gid_pool import get_identity_pool
        return {
            "config": self.config.model_dump(mode="json"),
            "sources": self.sources,
            "identity_pool": get_identity_pool().identity(),
        }

    async def execute(self, task, source, output, mode="build", scene=None, view=None, workspace=None, assets=None, entrypoint='scene.py'):
        cancelled = threading.Event()
        worker = asyncio.create_task(asyncio.to_thread(self._execute, task, source, output, mode,
            scene, view, workspace, assets, entrypoint, cancelled=cancelled))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled.set()
            # A cancelled to_thread await does not stop its subprocess. Keep the
            # worker alive until its finally block has killed/reaped and cleaned it.
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue  # Repeated cancellation must not abandon cleanup.
            worker.result()  # Surface a cleanup failure instead of hiding a leak.
            raise

    def _execute(self, task, source, output, mode, scene, view, workspace=None, assets=None, entrypoint='scene.py', *, cancelled):
        queued = time.monotonic()
        with execution_slot(self.slots, cancelled) as acquired:
            if not acquired:
                return None
            if any(file_hash(self.directory / name) != sha for name, sha in self.sources.items()):
                raise InfrastructureError(
                    "Execution code changed during this run; use the pinned release"
                )
            wait = time.monotonic() - queued
            output.mkdir(parents=True, exist_ok=True)
            job_id = "img2blender_" + uuid.uuid4().hex
            job = self.config.jail / "jobs" / job_id
            job.mkdir(mode=0o700)
            proc = None
            lease = None
            try:
                # Host-only lease manager; isolated workers omit host Python packages.
                from nemo_rl_runtime.uid_gid_pool import acquire_identity
                lease = acquire_identity(job, purpose='vision2code_blender', cancelled=cancelled)
                if lease is None:return None
                uid = lease.uid
                for name in WORKER_FILES:
                    shutil.copyfile(self.directory / name, job / name)
                    if file_hash(job / name) != self.sources[name]:
                        raise InfrastructureError("Execution source changed while staging the job")
                (job / "source.py").write_text(source)
                if workspace is not None:
                    stage_workspace(job, workspace, assets or {}, entrypoint, uid)
                if scene is not None:
                    shutil.copyfile(scene, job / "input.blend")
                write_json(
                    job / "request.json",
                    {
                        "task": task,
                        "mode": mode,
                        "view": view,
                        "render": self.config.model_dump(mode="json"),
                        "workspace_entrypoint": entrypoint if workspace is not None else None,
                        "workspace_assets": sorted(assets or {}),
                    },
                )
                os.chown(job, uid, uid)
                for path in job.iterdir():
                    os.chown(path, uid, uid)
                    if path.is_file():path.chmod(0o600)
                limits = {
                    "jail": str(self.config.jail),
                    "job": job_id,
                    "uid": uid,
                    "cpu_seconds": min(30, self.config.cpu_seconds)
                    if mode == "probe"
                    else self.config.cpu_seconds,
                    "memory_mb": self.config.memory_mb,
                    "threads": self.config.threads,
                }
                started = time.monotonic()
                timed_out = False
                if cancelled.is_set():
                    return None
                with (output / "execution.log").open("wb") as log:
                    proc = subprocess.Popen(
                        [sys.executable, str(self.directory / "launcher.py"), json.dumps(limits)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        timeout = min(60, self.config.timeout_seconds) if mode == "probe" else self.config.timeout_seconds
                        deadline = time.monotonic() + timeout
                        while True:
                            if cancelled.is_set():
                                return None
                            remaining = deadline - time.monotonic()
                            try:
                                proc.wait(timeout=max(0, min(0.1, remaining)))
                                break
                            except subprocess.TimeoutExpired:
                                if remaining <= 0:
                                    raise
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        stop_process(proc)
                if cancelled.is_set():
                    return None
                # Preserve diagnostic files even when the worker crashes before a receipt.
                for name in (*ARTIFACT_FILES, "blender.crash.txt"):
                    path = job / name
                    if path.is_file() and not path.is_symlink():
                        shutil.copyfile(path, output / name)
                if not (job / "report.json").is_file():
                    raise InfrastructureError(
                        f"Blender exited {proc.returncode} without a report: {output / 'execution.log'}"
                    )
                else:
                    try:
                        report = read_json(job / "report.json")
                    except (ValueError, OSError) as exc:
                        raise InfrastructureError("Blender execution report is unreadable") from exc
                report.update(
                    returncode=proc.returncode,
                    queue_seconds=wait,
                    seconds=time.monotonic() - started,
                    mode=mode,
                )
                report = process_outcome(report, proc.returncode, timed_out)
                write_json(output / "execution.json", report)
                if report.get("error_kind") == "infrastructure":
                    raise InfrastructureError(report.get("error", "Blender setup failed"))
                return report
            except OSError as exc:
                raise InfrastructureError(f"Blender host/storage failure: {exc}") from exc
            finally:
                try:
                    stop_process(proc)
                except BaseException as error:
                    if lease is not None:lease.quarantine(error)
                    raise
                if lease is not None:lease.release(remove=remove_job)
                else:remove_job(job)
                if cancelled.is_set():
                    write_json(output / 'cancellation.json', {
                        'cancelled': True, 'process_reaped': proc is None or proc.poll() is not None,
                        'pid': None if proc is None else proc.pid,
                        'seconds': time.monotonic() - queued,
                    })
