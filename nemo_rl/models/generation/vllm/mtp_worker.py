# SPDX-License-Identifier: Apache-2.0
"""Install MTP compatibility fixes inside every GPU worker before model creation."""

import importlib
import os

from vllm.v1.worker.gpu_worker import Worker

from nemo_rl.models.generation.vllm import async_mtp_counts_fix, mrope_slot_fix


def resolve_mtp_worker(worker_cls: str) -> str:
    """Permit extensions only when they retain both MTP compatibility hooks."""
    if worker_cls == "auto":
        return "nemo_rl.models.generation.vllm.mtp_worker.MtpWorker"
    module, name = worker_cls.rsplit(".", 1)
    candidate = getattr(importlib.import_module(module), name)
    if not isinstance(candidate, type) or not issubclass(candidate, MtpWorker):
        raise ValueError("MTP compatibility requires an MtpWorker subclass")
    return worker_cls


class MtpWorker(Worker):
    def __init__(self, *args, **kwargs):
        mrope_slot_fix.enable_mrope_slot_fix()
        async_mtp_counts_fix.enable_async_mtp_counts_fix()
        super().__init__(*args, **kwargs)

    def mtp_compatibility_status(self) -> dict:
        drafter = self.model_runner.drafter
        if not (mrope_slot_fix.G_ENABLED and async_mtp_counts_fix.G_ENABLED):
            raise RuntimeError("MTP compatibility hooks missing in GPU worker")
        if drafter.uses_mrope and drafter.positions is None:
            raise RuntimeError(
                "M-RoPE absolute-position buffer missing before inference"
            )
        return dict(pid=os.getpid(), rank=self.rank, mrope=True, async_counts=True)
