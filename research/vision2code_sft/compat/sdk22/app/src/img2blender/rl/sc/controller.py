"""Native SingleController with the existing full-state checkpoint audit.

The training, partial scheduler and checkpoint writer remain upstream. The
observer records native tensor state at the save boundary and verifies it in
the new process before dispatching any restored rollout.
"""
import os
from pathlib import Path

import ray

from nemo_rl.algorithms.single_controller import SingleControllerActor as NativeActor


class AuditedControllerImpl(NativeActor.__ray_metadata__.modified_class):
    def _learner_receipts(self):
        rows = ray.get(self._trainer.worker_group.run_all_workers_single_data("blender_checkpoint_receipt"))
        return sorted(rows, key=lambda row: row["rank"])

    async def _run_pumps(self):
        import torch
        from img2blender.rl.checkpoint_audit import CheckpointAudit, fingerprint, restore_controller_rng
        from img2blender.rl.qualification import checkpoint_files
        from img2blender.storage import read_json, write_json

        root = Path(os.environ["BLENDER_SC_AUDIT_ROOT"])
        rows = self._learner_receipts()
        expected = self._train_cluster.world_size()
        if len(rows) != expected or [r["rank"] for r in rows] != list(range(expected)):
            raise RuntimeError("Missing learner rank in checkpoint audit")
        write_json(root / f"learner_before_{self._train_steps}.json", rows)
        receipt = dict(step=self._train_steps, trainer_version=self._trainer_version,
                       ranks=expected, restored=False)
        if self._train_steps:
            checkpoint = Path(self._last_checkpoint_path)
            if read_json(checkpoint / "checkpoint_files.json") != checkpoint_files(checkpoint):
                raise RuntimeError("Checkpoint file bytes changed after completed save")
            saved = read_json(checkpoint / "learner_receipt.json")
            for actual, previous in zip(rows, saved, strict=True):
                for field in ("rank", "weights", "optimizer", "scheduler", "scheduler_num_steps",
                              "worker_rng", "native_load_rng"):
                    if actual[field] != previous[field]:
                        raise RuntimeError(f"Restored rank {actual['rank']} differs in {field}")
            loader = torch.load(checkpoint / "train_dataloader.pt", weights_only=False)
            if fingerprint(self._dataloader.state_dict()) != fingerprint(loader):
                raise RuntimeError("Dataloader cursor was not restored exactly")
            restore_controller_rng(torch.load(checkpoint / "controller_rng.pt", weights_only=False))
            if self._data_plane_checkpoint_metadata is None:
                raise RuntimeError("Partial rollout requires authoritative data-plane recovery")
            receipt.update(restored=True, optimizer=True, weights=True, worker_rng=True,
                           controller_rng=True, scheduler=True, dataloader=True,
                           data_plane=self._data_plane_checkpoint_metadata,
                           dataloader_sha256=fingerprint(loader)["sha256"])
        write_json(root / f"restore_audit_{self._train_steps}.json", receipt)
        # _run_pumps flushes pending native writes before this observer exits.
        with CheckpointAudit(self._checkpointer, self._learner_receipts, expected_ranks=expected):
            return await super()._run_pumps()


@ray.remote(num_cpus=1, num_gpus=0)  # pragma: no cover
class AuditedController(AuditedControllerImpl):
    pass
