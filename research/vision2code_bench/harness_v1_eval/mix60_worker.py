# SPDX-License-Identifier: Apache-2.0
"""Reload native BF16 GDN norm deltas onto PrecisionWorker for RL-exported checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
from pathlib import Path

from vision2code_agentic_rl.inference.precision_worker import PrecisionWorker


class Mix60BenchWorker(PrecisionWorker):
    """Exact BF16 aligned worker restoring Megatron native GDN RMSNorm deltas."""

    def align_modules(self) -> None:
        super().align_modules()
        export_env = os.environ.get("V2C_MIX60_EXPORT_ROOT")
        if not export_env:
            return

        import torch
        from safetensors.torch import load_file
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )

        root = Path(export_env)
        receipt = json.loads((root / "export_completed.json").read_text())
        expected_step = int(os.environ.get("V2C_EXPECTED_CHECKPOINT_STEP", "60"))
        assert (
            receipt["checkpoint_step"] == expected_step
            and receipt["optimizer_updates"] == 0
        ), f"Unexpected export receipt: {receipt}"

        source = load_file(str(root / "native_gdn_norm_delta.safetensors"))
        expected = json.loads((root / "gdn_worker_checks/rank_000.json").read_text())[
            "fingerprints"
        ]
        matched: dict[str, str] = {}
        for name, module in self.model_runner.model.named_modules():
            if not isinstance(module, QwenGatedDeltaNetAttention) or "mtp" in name:
                continue
            layer = re.search(r"(?:^|\.)layers\.(\d+)\.linear_attn$", name)
            if layer is None:
                raise ValueError(f"Unrecognized GDN module name: {name}")
            key = f"model.language_model.layers.{layer[1]}.linear_attn.norm.weight"
            raw = source[key]
            assert (
                raw.shape == module.norm.weight.shape
                and raw.dtype == module.norm.weight.dtype
            )
            with torch.no_grad():
                module.norm.weight.copy_(raw.to(module.norm.weight.device))
            actual = module.norm.weight.detach().contiguous().cpu()
            fingerprint = hashlib.sha256(
                actual.view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            assert fingerprint == expected[key]["sha256"], f"GDN SHA mismatch on {key}"
            matched[key] = fingerprint

        assert set(matched) == set(source) and len(matched) == 48
        eval_root = Path(os.environ["V2C_EVALUATION_ROOT"])
        replica = os.environ.get("V2C_REPLICA_NAME", "default")
        folder = eval_root / "inference_weight_checks" / replica
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{socket.gethostname()}_{os.getpid()}.json").write_text(
            json.dumps(
                {
                    "checkpoint_step": expected_step,
                    "exact_native_gdn_delta": True,
                    "matched_layers": len(matched),
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                },
                indent=2,
            )
            + "\n"
        )
