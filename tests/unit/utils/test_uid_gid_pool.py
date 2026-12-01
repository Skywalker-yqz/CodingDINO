"""Identity values in these tests are data only; no setuid/chown to test IDs."""

import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import threading

import pytest

from nemo_rl_runtime.uid_gid_pool import (
    IdentityPool,
    IdentityPoolConfig,
    IdentityPoolError,
    IdentityPoolExhausted,
)

pytestmark = pytest.mark.skipif(
    os.getuid() != 0, reason="Trusted filesystem setup requires root"
)


def config_at(path, count=2, timeout=0.2):
    path.mkdir(exist_ok=True)
    manifest = path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                pairs=[
                    dict(uid=12345000 + i, gid=12345000 + i, source="history")
                    for i in range(count)
                ]
            )
        )
    )
    return dict(
        manifest_path=str(manifest),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        lease_root=str(path / "leases"),
        allowed_sources=["history"],
        acquire_timeout_seconds=timeout,
        poll_interval_seconds=0.01,
    )


def test_reuse_without_expansion_and_cleanup(tmp_path):
    pool = IdentityPool(IdentityPoolConfig.model_validate(config_at(tmp_path)))
    a = tmp_path / "a"
    a.mkdir()
    b = tmp_path / "b"
    b.mkdir()
    c = tmp_path / "c"
    c.mkdir()
    first = pool.acquire(a, purpose="first")
    second = pool.acquire(b, purpose="second")
    assert first.uid != second.uid
    with pytest.raises(IdentityPoolExhausted):
        pool.acquire(c, purpose="exhausted")
    old_uid = first.uid
    first.release()
    assert not a.exists()
    again = pool.acquire(c, purpose="reuse")
    assert again.uid == old_uid
    assert set(p.name for p in pool.config.lease_root.iterdir()) == {
        str(first.uid),
        str(second.uid),
    }
    again.release()
    second.release()
    assert not list(pool.config.lease_root.iterdir())


def test_quarantine_never_recycled_and_evidence_preserved(tmp_path):
    pool = IdentityPool(IdentityPoolConfig.model_validate(config_at(tmp_path, count=1)))
    a = tmp_path / "evidence"
    a.mkdir()
    (a / "secret.txt").write_text("old output")
    lease = pool.acquire(a, purpose="failed_cleanup", preserve_workspace=True)
    lease.quarantine("uncertain descendants")
    with pytest.raises(IdentityPoolError, match="quarantined"):
        lease.release()
    b = tmp_path / "b"
    b.mkdir()
    with pytest.raises(IdentityPoolExhausted):
        pool.acquire(b, purpose="cannot_steal")
    assert (a / "secret.txt").read_text() == "old output"
    assert (
        json.loads((lease.directory / "owner.json").read_text())["state"]
        == "quarantined"
    )


def test_preserved_evidence_root_barrier_before_reuse(tmp_path):
    pool = IdentityPool(IdentityPoolConfig.model_validate(config_at(tmp_path, count=1)))
    a = tmp_path / "evidence"
    a.mkdir()
    (a / "result").write_text("kept")
    lease = pool.acquire(a, purpose="scoring", preserve_workspace=True)
    uid = lease.uid
    lease.release()
    assert a.stat().st_uid == 0 and a.stat().st_mode & 0o777 == 0o700
    assert (a / "result").read_text() == "kept"
    b = tmp_path / "next"
    b.mkdir()
    with pool.acquire(b, purpose="reuse") as lease:
        assert lease.uid == uid


def test_changed_manifest_and_duplicate_values_rejected(tmp_path):
    cfg = config_at(tmp_path)
    Path(cfg["manifest_path"]).write_text("{}")
    with pytest.raises(IdentityPoolError, match="checksum"):
        IdentityPool(IdentityPoolConfig.model_validate(cfg))
    raw = json.dumps(
        dict(pairs=[dict(uid=12345000, gid=12345000, source="history")] * 2)
    ).encode()
    Path(cfg["manifest_path"]).write_bytes(raw)
    cfg["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(IdentityPoolError, match="distinct"):
        IdentityPool(IdentityPoolConfig.model_validate(cfg))


def hold_one(cfg, workspace, ready):
    pool = IdentityPool(IdentityPoolConfig.model_validate(cfg))
    lease = pool.acquire(workspace, purpose="crashing_owner")
    ready.send(lease.uid)
    ready.close()
    os._exit(0)  # Simulates death before cleanup; deliberately bypasses atexit.


def test_dead_owner_does_not_free_lease(tmp_path):
    cfg = config_at(tmp_path, count=1)
    workspace = tmp_path / "a"
    workspace.mkdir()
    receiver, sender = multiprocessing.Pipe(duplex=False)
    process = multiprocessing.get_context("spawn").Process(
        target=hold_one, args=(cfg, str(workspace), sender)
    )
    process.start()
    assert receiver.poll(10)
    uid = receiver.recv()
    process.join(10)
    assert process.exitcode == 0
    pool = IdentityPool(IdentityPoolConfig.model_validate(cfg))
    b = tmp_path / "b"
    b.mkdir()
    with pytest.raises(IdentityPoolExhausted):
        pool.acquire(b, purpose="no_ttl_steal")
    assert (pool.config.lease_root / str(uid) / "owner.json").exists()


def contend(cfg, workspace, ready, go):
    pool = IdentityPool(IdentityPoolConfig.model_validate(cfg))
    ready.put("ready")
    go.wait(10)
    try:
        lease = pool.acquire(workspace, purpose="concurrent")
    except IdentityPoolExhausted:
        ready.put("exhausted")
    else:
        ready.put(lease.uid)
        time.sleep(1)
        lease.release()


def test_processes_share_one_exclusive_pool(tmp_path):
    cfg = config_at(tmp_path, count=1)
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    go = ctx.Event()
    processes = []
    for i in range(4):
        workspace = tmp_path / str(i)
        workspace.mkdir()
        process = ctx.Process(target=contend, args=(cfg, str(workspace), queue, go))
        process.start()
        processes.append(process)
    assert [queue.get(timeout=10) for _ in processes] == ["ready"] * 4
    go.set()
    results = [queue.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(10)
        assert process.exitcode == 0
    assert results.count("exhausted") == 3
    assert sum(isinstance(value, int) for value in results) == 1


def test_cancelled_admission_does_not_wait_for_pool_timeout(tmp_path):
    pool = IdentityPool(
        IdentityPoolConfig.model_validate(config_at(tmp_path, count=1, timeout=30))
    )
    first = tmp_path / "first"
    first.mkdir()
    queued = tmp_path / "queued"
    queued.mkdir()
    lease = pool.acquire(first, purpose="occupy")
    cancelled = threading.Event()
    timer = threading.Timer(0.05, cancelled.set)
    timer.start()
    started = time.monotonic()
    assert pool.acquire(queued, purpose="cancelled", cancelled=cancelled) is None
    assert time.monotonic() - started < 1
    assert len(pool.live) == 1
    lease.release()
    timer.join()
