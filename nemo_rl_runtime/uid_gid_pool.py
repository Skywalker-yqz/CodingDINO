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
"""Exclusive, cross-node leases of previously recorded Linux identities.

Atomic directory creation on the shared filesystem is the admission primitive.
A dead owner never makes a lease reusable: descendants and old writable files
may remain. Such leases require explicit reconciliation, without TTL stealing.
"""

import atexit
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import pwd
import grp
import secrets
import shutil
import signal
import socket
import stat
import threading
import time
import uuid
from types import TracebackType
from typing import Self

from pydantic import BaseModel, Field, field_validator

LOG = logging.getLogger(__name__)
CONFIG_ENV = "NEMO_RL_UID_GID_POOL_CONFIG"
DEFAULT_CONFIG = Path(__file__).with_name("fixed_uid_gid_pool.json")


class IdentityPoolConfig(BaseModel, extra="forbid"):
    """Site-owned historical manifest and shared admission settings."""

    manifest_path: Path
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    lease_root: Path
    allowed_sources: frozenset[str] = Field(min_length=1)
    minimum_uid: int = Field(default=1, ge=1)
    acquire_timeout_seconds: float = Field(default=180, gt=0)
    poll_interval_seconds: float = Field(default=0.1, gt=0)
    cleanup_timeout_seconds: float = Field(default=15, gt=0)

    @field_validator("manifest_path", "lease_root")
    @classmethod
    def absolute_path(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("Identity pool paths must be absolute")
        return value


class IdentityPoolError(RuntimeError):
    """Identity setup or cleanup cannot be certified."""


class IdentityPoolExhausted(TimeoutError):
    """All eligible historical identities are leased, blocked or quarantined."""


def _owned_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    value = path.lstat()
    if not stat.S_ISDIR(value.st_mode) or value.st_uid != 0 or value.st_mode & 0o077:
        raise IdentityPoolError(f"Unsafe identity lease directory: {path}")


def _process_rows() -> list[tuple[int, set[int], set[int]]]:
    rows = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdecimal():
            continue
        try:
            fields = dict(
                line.split(":", 1)
                for line in (Path(entry.path) / "status").read_text().splitlines()
                if ":" in line
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
        # An incomplete census cannot justify killing or reassigning an identity.
        if fields["State"].strip().startswith("Z"):
            continue
        uids = {int(value) for value in fields["Uid"].split()}
        gids = {
            int(value) for value in (fields["Gid"] + " " + fields["Groups"]).split()
        }
        rows.append((int(entry.name), uids, gids))
    return rows


def _terminate(uid: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    empty = 0
    while time.monotonic() < deadline:
        processes = [pid for pid, uids, _ in _process_rows() if uid in uids]
        if not processes:
            empty += 1
            if empty == 2:
                return
        else:
            empty = 0
            for pid in processes:
                # Revalidate after the census, since host PIDs can be reused.
                try:
                    status = (Path("/proc") / str(pid) / "status").read_text()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                uid_line = next(
                    line for line in status.splitlines() if line.startswith("Uid:")
                )
                if uid in {int(value) for value in uid_line.split()[1:]}:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        time.sleep(0.03)
    raise IdentityPoolError(
        f"UID {uid} descendants did not terminate; lease quarantined"
    )


def _protect(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fchown(fd, 0, 0)
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


@dataclass
class IdentityLease:
    """One exclusive identity, with a workspace that must be cleaned on release."""

    pool: "IdentityPool"
    uid: int
    gid: int
    directory: Path
    workspace: Path
    preserve_workspace: bool
    token: str
    owner_pid: int
    released: bool

    def _record(self) -> dict[str, object]:
        if self.owner_pid != os.getpid():
            raise IdentityPoolError(
                "A forked child cannot release its parent's identity"
            )
        record = json.loads((self.directory / "owner.json").read_text())
        if record["token"] != self.token or record["pid"] != self.owner_pid:
            raise IdentityPoolError("Identity lease ownership changed")
        return record

    def quarantine(self, reason: object) -> None:
        """Keep the global reservation when cleanup or ownership is uncertain."""
        record = self._record()
        record.update(
            state="quarantined", reason=str(reason), quarantine_time=time.time()
        )
        self.pool._write_owner(self.directory, record)
        self.pool._audit("quarantine", self, reason=str(reason))

    def release(self, *, remove: Callable[[Path], None] | None = None) -> None:
        """Stop descendants and remove/protect evidence before freeing the pair."""
        if self.released:
            return
        record = self._record()
        if record["state"] == "quarantined":
            raise IdentityPoolError(f"Identity {self.uid} is quarantined")
        try:
            _terminate(self.uid, self.pool.config.cleanup_timeout_seconds)
            if self.workspace.exists() or self.workspace.is_symlink():
                _protect(self.workspace)
                if not self.preserve_workspace:
                    if remove is None:
                        shutil.rmtree(self.workspace)
                    else:
                        remove(self.workspace)
                    if self.workspace.exists() or self.workspace.is_symlink():
                        raise IdentityPoolError("Workspace removal did not complete")
            # Do not free the global lease until processes and visible evidence
            # have both been cleaned/protected. Never reuse an uncertain UID.
            if any(self.uid in uids for _, uids, _ in _process_rows()):
                raise IdentityPoolError("UID became active during cleanup")
        except BaseException as error:
            self.quarantine(error)
            raise
        self._record()
        (self.directory / "owner.json").unlink()
        self.directory.rmdir()
        self.released = True
        self.pool._forget(self)
        self.pool._audit("release", self)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


class IdentityPool:
    """Coordinate historical identities across all hosts sharing a lease root."""

    def __init__(self, config: IdentityPoolConfig) -> None:
        self.config = config
        if os.getuid() != 0:
            raise IdentityPoolError(
                "Sandbox identity leases require trusted root setup"
            )
        data = config.manifest_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != config.manifest_sha256:
            raise IdentityPoolError("Historical UID/GID manifest checksum changed")
        manifest = json.loads(data)
        pairs = manifest["pairs"]
        ids = [(row["uid"], row["gid"]) for row in pairs]
        if (
            any(
                type(uid) is not int or type(gid) is not int or uid <= 0 or uid != gid
                for uid, gid in ids
            )
            or len({uid for uid, _ in ids}) != len(ids)
            or len({gid for _, gid in ids}) != len(ids)
        ):
            raise IdentityPoolError(
                "Historical pool must contain distinct, non-root UID=GID pairs"
            )
        accounts = {row.pw_uid for row in pwd.getpwall()}
        groups = {row.gr_gid for row in grp.getgrall()}
        self.identities = tuple(
            (row["uid"], row["gid"])
            for row in pairs
            if row["source"] in config.allowed_sources
            and row["uid"] >= config.minimum_uid
            and row["uid"] not in accounts
            and row["gid"] not in groups
        )
        if not self.identities:
            raise IdentityPoolError(
                "No eligible historical identities; refusing to allocate new IDs"
            )
        _owned_directory(config.lease_root)
        self.lock = threading.RLock()
        self.live: dict[str, IdentityLease] = {}
        self.pid = os.getpid()
        self.host = socket.gethostname()
        self.process_token = uuid.uuid4().hex
        self.visible_owners: dict[Path, set[int]] = {}
        audit = config.lease_root.parent / "audit"
        _owned_directory(audit)
        self.audit_path = audit / f"{self.host}-{self.pid}-{self.process_token}.jsonl"
        atexit.register(self.close)

    def identity(self) -> dict[str, object]:
        """Return the exact policy and eligible-set fingerprints for run receipts."""
        return dict(
            policy="historical_uid_gid_exclusive_v1",
            manifest_sha256=self.config.manifest_sha256,
            eligible_pairs=len(self.identities),
            lease_root=str(self.config.lease_root),
            eligible_uid_gid_sha256=hashlib.sha256(
                json.dumps(self.identities).encode()
            ).hexdigest(),
            allowed_sources=sorted(self.config.allowed_sources),
            minimum_uid=self.config.minimum_uid,
            policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            random_expansion=False,
        )

    def _write_owner(self, directory: Path, record: dict[str, object]) -> None:
        temporary = directory / ("owner." + self.process_token + ".pending")
        with temporary.open("x") as stream:
            json.dump(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / "owner.json")

    def _audit(self, operation: str, lease: IdentityLease, **details: object) -> None:
        row = dict(
            operation=operation,
            uid=lease.uid,
            gid=lease.gid,
            time=time.time(),
            token=lease.token,
            workspace=str(lease.workspace),
            **details,
        )
        with self.lock, self.audit_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def _forget(self, lease: IdentityLease) -> None:
        with self.lock:
            self.live.pop(lease.token)

    def _old_visible_owners(self, parent: Path) -> set[int]:
        # All new callers protect/remove evidence before freeing an identity.
        # Old shared-jail jobs remain untouched and their owners are excluded.
        with self.lock:
            if parent not in self.visible_owners:
                owners = set()
                for entry in os.scandir(parent):
                    try:
                        uid = entry.stat(follow_symlinks=False).st_uid
                    except FileNotFoundError:
                        continue
                    if uid == 0:
                        continue
                    try:
                        current = json.loads(
                            (
                                self.config.lease_root / str(uid) / "owner.json"
                            ).read_text()
                        )
                    except FileNotFoundError:
                        owners.add(uid)
                    else:
                        if current["workspace"] != entry.path:
                            owners.add(uid)
                self.visible_owners[parent] = owners
            return self.visible_owners[parent]

    def acquire(
        self,
        workspace: Path,
        *,
        purpose: str,
        preserve_workspace: bool = False,
        cancelled: threading.Event | None = None,
    ) -> IdentityLease | None:
        """Lease an eligible pair, or return None if queue admission is cancelled."""
        if self.pid != os.getpid():
            raise IdentityPoolError("Create a new identity pool instance after fork")
        workspace = Path(workspace).absolute()
        value = workspace.lstat()
        parent = workspace.parent.lstat()
        if (
            not stat.S_ISDIR(value.st_mode)
            or value.st_uid != 0
            or value.st_mode & 0o022
            or not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != 0
            or parent.st_mode & 0o022
        ):
            raise IdentityPoolError(
                "Identity workspace and parent must be trusted root-owned directories"
            )
        blocked = self._old_visible_owners(workspace.parent)
        candidates = [pair for pair in self.identities if pair[0] not in blocked]
        if not candidates:
            raise IdentityPoolExhausted(
                "All historical identities expose old shared-jail evidence"
            )
        deadline = time.monotonic() + self.config.acquire_timeout_seconds
        while True:
            if cancelled is not None and cancelled.is_set():
                return None
            secrets.SystemRandom().shuffle(candidates)
            active = _process_rows()
            active_uids = set().union(*(uids for _, uids, _ in active))
            active_gids = set().union(*(gids for _, _, gids in active))
            for uid, gid in candidates:
                if cancelled is not None and cancelled.is_set():
                    return None
                if uid in active_uids or gid in active_gids:
                    continue
                directory = self.config.lease_root / str(uid)
                try:
                    directory.mkdir(mode=0o700)
                except FileExistsError:
                    continue
                token = uuid.uuid4().hex
                lease = IdentityLease(
                    self,
                    uid,
                    gid,
                    directory,
                    workspace,
                    preserve_workspace,
                    token,
                    self.pid,
                    False,
                )
                record: dict[str, object] = dict(
                    uid=uid,
                    gid=gid,
                    token=token,
                    pid=self.pid,
                    host=self.host,
                    process_token=self.process_token,
                    state="leased",
                    purpose=purpose,
                    workspace=str(workspace),
                    preserve_workspace=preserve_workspace,
                    acquired_at=time.time(),
                    manifest_sha256=self.config.manifest_sha256,
                )
                # A failure here leaves a blocked reservation, never a reusable
                # unrecorded identity. There is no stale/TTL stealing path.
                self._write_owner(directory, record)
                with self.lock:
                    self.live[token] = lease
                self._audit("acquire", lease, purpose=purpose)
                return lease
            if time.monotonic() >= deadline:
                raise IdentityPoolExhausted(
                    "Historical identity pool exhausted; no new UID/GID fallback"
                )
            time.sleep(self.config.poll_interval_seconds)

    def close(self) -> None:
        """Release this process's leases; leave uncertain reservations quarantined."""
        if self.pid != os.getpid():
            return
        for lease in list(self.live.values()):
            try:
                lease.release()
            except (OSError, IdentityPoolError, ValueError):
                LOG.exception("Identity lease remains quarantined: %s", lease.directory)


_lock = threading.Lock()
_pools: dict[tuple[int, str, str], IdentityPool] = {}


def get_identity_pool() -> IdentityPool:
    """Load the pinned site policy once per process and configuration digest."""
    path = Path(os.environ[CONFIG_ENV]) if CONFIG_ENV in os.environ else DEFAULT_CONFIG
    data = path.read_bytes()
    key = (os.getpid(), str(path), hashlib.sha256(data).hexdigest())
    with _lock:
        if key not in _pools:
            _pools[key] = IdentityPool(IdentityPoolConfig.model_validate_json(data))
        return _pools[key]


def acquire_identity(
    workspace: Path,
    *,
    purpose: str,
    preserve_workspace: bool = False,
    cancelled: threading.Event | None = None,
) -> IdentityLease | None:
    """Acquire from the fixed site pool without allocating new Linux identities."""
    return get_identity_pool().acquire(
        workspace,
        purpose=purpose,
        preserve_workspace=preserve_workspace,
        cancelled=cancelled,
    )
