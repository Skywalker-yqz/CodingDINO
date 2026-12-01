"""Aligned native checkpoint exporter with preserved zero-centered GDN deltas."""

import hashlib
import json
import socket
from pathlib import Path
from typing import Any

import ray
import torch
from safetensors.torch import save_file

from vision2code_agentic_rl.training.worker import AlignedMegatronWorkerImpl


@ray.remote  # pragma: no cover
class SelectedCheckpointExportWorker(AlignedMegatronWorkerImpl):
    def capture_gdn_delta(self, destination: Path | str) -> dict[str, Any]:
        tasks = self._build_refit_conversion_tasks()
        tensors = {
            t.mapping.hf_param: t.param_weight.detach().contiguous().cpu()
            for t in tasks
            if isinstance(t.mapping.hf_param, str)
            and t.mapping.hf_param.endswith(".linear_attn.norm.weight")
            and t.param_weight is not None
        }
        assert len(tensors) == 48, len(tensors)
        fingerprint = {
            name: dict(
                shape=list(value.shape),
                dtype=str(value.dtype),
                sha256=hashlib.sha256(
                    value.view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            )
            for name, value in tensors.items()
        }
        root = Path(destination)
        (root / "gdn_worker_checks").mkdir(parents=True, exist_ok=True)
        record = dict(
            rank=self.rank,
            host=socket.gethostname(),
            fingerprints=fingerprint,
            optimizer_absent=self.optimizer is None,
        )
        (root / "gdn_worker_checks" / f"rank_{self.rank:03d}.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        if self.rank == 0:
            save_file(tensors, root / "native_gdn_norm_delta.safetensors")
        return record
