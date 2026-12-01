"""SC callback, before any replica resumes generation."""

from pathlib import Path

import ray

from img2blender.storage import read_json, write_json
from img2blender.rl.sdk22.shared.refit_fingerprint_guard import verify_replicas


class RefitAudit:
    def __init__(self, directory):
        self.directory = Path(directory)

    def __call__(self, generation, trainer, version):
        del trainer
        leaders = generation._refit_leader_workers()
        self.directory.mkdir(parents=True, exist_ok=True)
        receipts = ray.get([worker.prepare_sc_publish.remote(version,
            str(self.directory / f"v{version}_replica{i}.json"))
            for i, worker in enumerate(leaders)])
        verified = verify_replicas(receipts, version)
        devices = [d for receipt in receipts for d in read_json(Path(receipt["path"]))["devices"]]
        if len({(d["host"], d["uuid"]) for d in devices}) != len(devices):
            raise RuntimeError("Two serving TP workers share a physical GPU")
        verified.update(physical_rollout_gpus=len(devices),
                        source_vs_receiver_requires_same_version_logprob_gate=True,
                        cpu_only=False)
        write_json(self.directory / f"version_{version}.json", verified)
