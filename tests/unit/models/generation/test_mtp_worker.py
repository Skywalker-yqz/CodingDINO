# SPDX-License-Identifier: Apache-2.0
"""Compatibility hooks must run in the GPU worker before its model is created."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from nemo_rl.models.generation.vllm import async_mtp_counts_fix, mrope_slot_fix


def test_hooks_precede_gpu_worker_initialization(monkeypatch):
    events = []

    class Worker:
        def __init__(self):
            assert events == ["mrope", "counts"]
            self.rank = 1
            self.model_runner = SimpleNamespace(
                drafter=SimpleNamespace(uses_mrope=True, positions=object())
            )

    native = ModuleType("vllm.v1.worker.gpu_worker")
    native.Worker = Worker
    monkeypatch.setitem(sys.modules, native.__name__, native)
    monkeypatch.setattr(
        mrope_slot_fix, "enable_mrope_slot_fix", lambda: events.append("mrope")
    )
    monkeypatch.setattr(
        async_mtp_counts_fix,
        "enable_async_mtp_counts_fix",
        lambda: events.append("counts"),
    )
    monkeypatch.setattr(mrope_slot_fix, "G_ENABLED", True)
    monkeypatch.setattr(async_mtp_counts_fix, "G_ENABLED", True)
    path = Path(mrope_slot_fix.__file__).with_name("mtp_worker.py")
    spec = importlib.util.spec_from_file_location("mtp_worker_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    worker = module.MtpWorker()
    custom = ModuleType("custom_mtp_worker_test")
    custom.Compatible = type("Compatible", (module.MtpWorker,), {})
    custom.Incompatible = Worker
    monkeypatch.setitem(sys.modules, custom.__name__, custom)
    assert module.resolve_mtp_worker("auto").endswith(".MtpWorker")
    assert module.resolve_mtp_worker("custom_mtp_worker_test.Compatible") == (
        "custom_mtp_worker_test.Compatible"
    )
    with pytest.raises(ValueError, match="MtpWorker subclass"):
        module.resolve_mtp_worker("custom_mtp_worker_test.Incompatible")
    assert worker.mtp_compatibility_status()["rank"] == 1
    worker.model_runner.drafter.positions = None
    with pytest.raises(RuntimeError, match="absolute-position buffer"):
        worker.mtp_compatibility_status()
