# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Process-local journals avoid cross-node append races on shared storage."""

import fcntl
import json
import os
import socket
import time
from pathlib import Path


def append_episode_metrics(directory: Path, metrics: dict) -> Path:
    """Append to one writer's journal, preserving global collection order."""
    path = directory / f"episode_metrics.{socket.gethostname()}.{os.getpid()}.jsonl"
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(
            json.dumps({**metrics, "metrics_recorded_ns": time.time_ns()}) + "\n"
        )
    return path


def _read_journal(path: Path) -> list[dict]:
    """Read one snapshot while excluding writers that hold the append lock."""
    rows = []
    with path.open() as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        lines = stream.read().splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                break
            raise ValueError(
                f"Invalid completed episode journal record: {path}:{index + 1}"
            ) from None
    return rows


def read_episode_metrics(directory: Path) -> list[dict]:
    """Merge journals; retry transient NAS snapshots, preserving corruption errors."""
    rows = []
    for path in sorted(directory.glob("episode_metrics*.jsonl")):
        for attempt in range(3):
            try:
                journal = _read_journal(path)
            except ValueError:
                if attempt == 2:
                    raise
                time.sleep(0.05)
            else:
                rows.extend(journal)
                break
    # Legacy single-file logs retain their original order before timed journals.
    return sorted(rows, key=lambda row: row.get("metrics_recorded_ns", 0))
