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

"""Owned trajectory cleanup after consumption, with asynchronous verified archives.

The registry is shared storage, not process-local state: Gym actors register physical
workspaces by the controller's reserved training group. Only the controller releases consumed groups.
Token-capture ledgers and DataPlane/recovery files are deliberately outside this tree.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import logging
import os
import shutil
import stat
import tarfile
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

from pydantic import BaseModel, Field

G_LOG = logging.getLogger(__name__)


class TrajectoryRetentionConfig(BaseModel, extra="allow"):
    """Agentic run policy; paths must refer to the shared run filesystem."""

    workspace_root: Path
    enabled: bool = True
    delete_consumed_training: bool = True
    archive_evaluation: bool = True
    workers: int = Field(default=2, ge=1, le=32)
    gzip_level: int = Field(default=1, ge=1, le=9)


def configure_trajectory_retention(config: dict, run_dir: Path) -> None:
    """Install recipe defaults while preserving explicit policy overrides."""
    gym = config["env"]["nemo_gym"]
    if "trajectory_retention" not in gym:
        gym["trajectory_retention"] = TrajectoryRetentionConfig(
            workspace_root=(run_dir / "rollouts").resolve()
        ).model_dump(mode="json")
    policy = TrajectoryRetentionConfig.model_validate(gym["trajectory_retention"])
    if not policy.workspace_root.is_absolute():
        raise ValueError("Trajectory retention requires an absolute shared path")
    if policy.workspace_root.resolve() != (run_dir / "rollouts").resolve():
        raise ValueError("Trajectory retention must own this run's rollouts directory")


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class _Readable(Protocol):
    def read(self, size: int, /) -> bytes: ...


def _digest(stream: _Readable) -> str:
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


class TrajectoryRetention:
    def __init__(self, config: TrajectoryRetentionConfig) -> None:
        self.config = config
        self.root = config.workspace_root.absolute()
        if self.root.is_symlink() or self.root.resolve() != self.root:
            raise ValueError(
                "Trajectory root must be a canonical directory, not a symlink"
            )
        self.state = self.root.parent / "trajectory_retention"
        self.pool = ThreadPoolExecutor(
            max_workers=config.workers, thread_name_prefix="trajectory-retention"
        )
        self.io_pool = ThreadPoolExecutor(
            max_workers=config.workers, thread_name_prefix="trajectory-files"
        )
        self._futures: list[Future] = []
        self._lock = threading.Lock()
        # Pending jobs survive a normal process restart. flock is released by the
        # kernel on crashes; another process never steals an active operation.
        for path in sorted((self.state / "jobs").glob("*.json")):
            if json.loads(path.read_text())["status"] == "pending":
                self._dispatch(path)

    def workspace(self, value: str | Path) -> Path:
        path = Path(value).absolute()
        relative = path.relative_to(self.root)
        if not relative.parts or ".." in relative.parts:
            raise ValueError("Expected a trajectory below the owned rollouts root")
        candidate = self.root / relative.parts[0]
        if candidate.is_symlink() or path.resolve() != path:
            raise ValueError("Refusing a symlinked trajectory or workspace")
        return candidate

    def register(self, group_id: str, value: str | Path) -> None:
        """Called after Gym postprocessing; never called for unfinished episodes."""
        candidate = self.workspace(value)
        info = candidate.stat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("Trajectory workspace is not a directory")
        # Shared mount clients may expose different inode numbers and delayed
        # ctimes for the same directory. Persist a capability with the workspace
        # instead of comparing node-local filesystem metadata at consumption.
        token = uuid.uuid4().hex
        marker_name = ".nemo_rl_trajectory_owner_" + token
        descriptor = os.open(
            candidate / marker_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(descriptor, "w") as stream:
            stream.write(token)
            stream.flush()
            os.fsync(stream.fileno())
        _atomic(
            self.state / "groups" / _key(group_id) / (_key(str(candidate)) + ".json"),
            dict(path=str(candidate), owner_marker=marker_name, owner_token=token),
        )

    def register_result(self, group_id: str | None, result: dict) -> None:
        if (
            not self.config.enabled
            or not self.config.delete_consumed_training
            or not group_id
        ):
            return
        value = result.get("workspace")
        if value is None and isinstance(result.get("episode"), dict):
            value = result["episode"].get("workspace")
        if value is not None:
            try:
                self.register(group_id, value)
            except OSError:
                G_LOG.exception("Cannot register trajectory; keeping source: %s", value)

    def _submit(self, action: str, values: list[str]) -> Future | None:
        path = self.state / "jobs" / (uuid.uuid4().hex + ".json")
        try:
            _atomic(path, dict(action=action, values=values, status="pending"))
        except OSError:
            G_LOG.exception("Cannot queue trajectory retention; keeping sources")
            return None
        return self._dispatch(path)

    def _dispatch(self, path: Path) -> Future:
        future = self.pool.submit(self._run_job, path)
        with self._lock:
            self._futures = [item for item in self._futures if not item.done()]
            self._futures.append(future)
        return future

    def consumed(self, groups: list[str]) -> Future | None:
        if self.config.enabled and self.config.delete_consumed_training and groups:
            return self._submit("delete", sorted(set(groups)))
        return None

    def evaluation(self, report: dict | None) -> Future | None:
        if (
            not self.config.enabled
            or not self.config.archive_evaluation
            or report is None
        ):
            return None
        values = sorted(
            {str(self.workspace(row["workspace"])) for row in report["results"]}
        )
        return self._submit("archive", values) if values else None

    def _run_job(self, path: Path) -> None:
        try:
            self._execute_job(path)
        except (OSError, ValueError, tarfile.TarError, EOFError):
            # Even the receipt/lock filesystem may be full or unavailable. Do not
            # turn optional artifact maintenance into a failed optimizer run.
            G_LOG.exception("Trajectory retention metadata failure: %s", path)

    def _execute_job(self, path: Path) -> None:
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            job = json.loads(path.read_text())
            if job["status"] != "pending":
                return
            try:
                if job["action"] == "delete":
                    tasks = [
                        self.io_pool.submit(self._delete_group, group)
                        for group in job["values"]
                    ]
                elif job["action"] == "archive":
                    tasks = [
                        self.io_pool.submit(self._archive, self.workspace(value))
                        for value in job["values"]
                    ]
                else:
                    raise ValueError("Unknown trajectory retention action")
                wait(tasks)
                for task in tasks:
                    task.result()
            except (OSError, ValueError, tarfile.TarError, EOFError) as error:
                job.update(status="failed", error=f"{type(error).__name__}: {error}")
                _atomic(path, job)
                G_LOG.exception(
                    "Trajectory retention failed; unprocessed sources retained: %s",
                    path,
                )
            else:
                job["status"] = "done"
                _atomic(path, job)

    @contextmanager
    def _locked(self, identity: str) -> Iterator[None]:
        path = self.state / "locks" / (_key(identity) + ".lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _delete_group(self, group: str) -> None:
        with self._locked("group:" + group):
            self._delete_group_unlocked(group)

    def _delete_group_unlocked(self, group: str) -> None:
        folder = self.state / "groups" / _key(group)
        receipt = self.state / "deleted_groups" / (_key(group) + ".json")
        if not folder.exists():
            if receipt.is_file():
                return
            raise ValueError(f"Consumed trajectory group was never registered: {group}")
        for record in folder.glob("*.json"):
            value = json.loads(record.read_text())
            candidate = self.workspace(value["path"])
            if candidate.exists():
                if "owner_marker" not in value:
                    raise ValueError(
                        "Legacy trajectory record requires explicit ownership migration"
                    )
                marker = candidate / value["owner_marker"]
                if (
                    marker.parent != candidate
                    or marker.is_symlink()
                    or not marker.is_file()
                    or marker.read_text() != value["owner_token"]
                ):
                    raise ValueError(
                        "Trajectory directory was replaced since registration"
                    )
                shutil.rmtree(candidate)
            record.unlink()
        _atomic(receipt, dict(group_id=group, status="deleted"))
        if folder.exists():
            folder.rmdir()

    @staticmethod
    def _inventory(root: Path) -> dict:
        inventory = {}
        for path in [root, *sorted(root.rglob("*"))]:
            info = path.lstat()
            relative = str(path.relative_to(root.parent))
            if stat.S_ISREG(info.st_mode):
                with path.open("rb") as stream:
                    value = ["file", info.st_size, _digest(stream)]
            elif stat.S_ISDIR(info.st_mode):
                value = ["directory"]
            elif stat.S_ISLNK(info.st_mode):
                value = ["symlink", os.readlink(path)]
            else:
                raise ValueError(f"Cannot archive special trajectory file: {path}")
            inventory[relative] = value
        return inventory

    @staticmethod
    def _verify(archive: Path, expected: dict) -> None:
        actual = {}
        with tarfile.open(archive, "r:gz") as stream:
            for member in stream:
                if member.name in actual:
                    raise ValueError("Duplicate archive member")
                if member.isfile():
                    data = stream.extractfile(member)
                    if data is None:
                        raise ValueError("Missing archived file payload")
                    with data:
                        value = ["file", member.size, _digest(data)]
                elif member.isdir():
                    value = ["directory"]
                elif member.issym():
                    value = ["symlink", member.linkname]
                else:
                    raise ValueError("Unexpected archive entry type")
                actual[member.name] = value
        # Also consume the gzip footer (CRC/truncation), even beyond tar EOF.
        with gzip.open(archive, "rb") as stream:
            _digest(stream)
        if actual != expected:
            raise ValueError("Trajectory archive content verification failed")

    def _archive(self, candidate: Path) -> None:
        with self._locked(str(candidate)):
            self._archive_unlocked(candidate)

    def _archive_unlocked(self, candidate: Path) -> None:
        directory = self.state / "evaluation_archives"
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / (_key(str(candidate)) + ".tar.gz")
        receipt = archive.with_suffix(".json")
        if not candidate.exists():
            if not receipt.exists():
                raise ValueError("Missing evaluation source without verified archive")
            self._verify(archive, json.loads(receipt.read_text())["inventory"])
            return
        expected = self._inventory(candidate)
        pending = archive.with_suffix(".pending")
        try:
            with tarfile.open(
                pending, "w:gz", compresslevel=self.config.gzip_level, dereference=False
            ) as stream:
                # Individual entries avoid implicit hardlink members; every file
                # is verified independently and symlinks are never dereferenced.
                for name in expected:
                    stream.inodes.clear()
                    stream.add(self.root / name, arcname=name, recursive=False)
            self._verify(pending, expected)
            if self._inventory(candidate) != expected:
                raise ValueError("Evaluation workspace changed during archival")
            with pending.open("rb") as stream:
                os.fsync(stream.fileno())
            pending.replace(archive)
            _atomic(
                receipt,
                dict(source=str(candidate), archive=str(archive), inventory=expected),
            )
            shutil.rmtree(candidate)
        finally:
            pending.unlink(missing_ok=True)

    def drain(self) -> None:
        """Wait only at final shutdown/tests, never at an optimizer/validation boundary."""
        with self._lock:
            pending = list(self._futures)
        for future in pending:
            future.result()


G_MANAGERS: dict[str, TrajectoryRetention] = {}
G_MANAGERS_LOCK = threading.Lock()


def retention_from_env(env: dict) -> TrajectoryRetention | None:
    gym = env.get("nemo_gym")
    raw = gym.get("trajectory_retention") if gym is not None else None
    if raw is None:
        return None
    config = TrajectoryRetentionConfig.model_validate(raw)
    if not config.enabled:
        return None
    key = config.model_dump_json()
    with G_MANAGERS_LOCK:
        if key not in G_MANAGERS:
            G_MANAGERS[key] = TrajectoryRetention(config)
        return G_MANAGERS[key]


class RetainingValidation:
    """Archive only after the complete callback (including model export) returns."""

    def __init__(
        self, callback: Callable[..., dict | None], retention: TrajectoryRetention
    ) -> None:
        self.callback = callback
        self.retention = retention

    def __call__(self, *args: Any, **kwargs: Any) -> dict | None:
        report = self.callback(*args, **kwargs)
        self.retention.evaluation(report)
        return report
