# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only progress observations; no CUDA calls from timer threads."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import traceback


@contextmanager
def pulse(worker):
    if worker.rank % 4:
        yield
        return
    root = Path(os.environ["BLENDER_RUN_ROOT"]) / "progress_pulse"
    root.mkdir(exist_ok=True)
    stop = threading.Event()
    caller = threading.get_ident()
    started = time.monotonic()
    call_index = worker._efficiency_calls + 1

    def observe():
        previous = None
        last_change = started
        while not stop.is_set():
            try:
                frame = sys._current_frames().get(caller)
                stack = [dict(file=f.filename, line=f.lineno, function=f.name)
                         for f in traceback.extract_stack(frame, limit=16)] if frame else []
                counts = dict(worker._collective_profile.counts)
                signature = (tuple(sorted(counts.items())),
                             tuple((f["file"], f["line"]) for f in stack[-3:]))
                if signature != previous:
                    previous, last_change = signature, time.monotonic()
                value = dict(at=time.time(), rank=worker.rank, pid=os.getpid(),
                             host=socket.gethostname(), training_call=call_index,
                             elapsed_seconds=time.monotonic()-started,
                             observed_state_unchanged_seconds=time.monotonic()-last_change,
                             collective_calls_started=counts, python_stack=stack,
                             no_gpu_calls_from_observer=True)
                target = root / f"rank_{worker.rank}_call_{call_index}.json"
                temporary = target.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(json.dumps(value, indent=2))
                temporary.replace(target)
            except (OSError, ValueError, RuntimeError) as error:
                # A diagnostic must not fail an optimizer update.
                print(f"Progress observer rank {worker.rank}: {error!r}", flush=True)
            stop.wait(15)

    thread = threading.Thread(target=observe, name="sft-progress-observer", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)
