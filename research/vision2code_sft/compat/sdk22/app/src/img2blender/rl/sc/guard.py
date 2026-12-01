"""Same-policy numerical gate, separate from legitimate async policy staleness."""

from pathlib import Path

from img2blender.rl.guard import StrictLogprobGuard
from img2blender.storage import write_json


class AsyncLogprobGuard:
    def __init__(self, directory, expected_rows):
        self.directory = Path(directory)
        self.expected_rows = expected_rows

    def __call__(self, trainer, meta, step, version):
        import torch

        fields = ["input_ids", "input_lengths", "generation_logprobs", "prev_logprobs",
                  "token_mask", "sample_mask"]
        data = trainer.read_from_dataplane(meta, select_fields=fields)
        if len(meta.sample_ids) != self.expected_rows or len(meta.tags) != self.expected_rows:
            raise RuntimeError("Incomplete configured batch: require 6 complete groups × 8")
        if len(set(meta.sample_ids)) != self.expected_rows:
            raise RuntimeError("Duplicate trajectory in learner batch")
        versions = [tag["weight_version"] for tag in meta.tags]
        if any(type(v) is not int or not 0 <= v <= version for v in versions):
            raise RuntimeError("Missing, invalid or future behavior version")
        groups = {}
        for tag in meta.tags:
            groups[tag["group_id"]] = groups.get(tag["group_id"], 0) + 1
        if sorted(groups.values()) != [8] * 6:
            raise RuntimeError("Partial or mixed prompt group reached optimizer")
        mask = data["token_mask"][:, 1:].bool()
        if not (data["sample_mask"] == 1).all() or not mask.any(dim=-1).all():
            raise RuntimeError("Invalid trajectories must not be hidden by masking")
        for key in ("generation_logprobs", "prev_logprobs"):
            values = data[key][:, 1:]
            if values.shape != mask.shape or not torch.isfinite(values[mask]).all():
                raise RuntimeError("Missing or nonfinite raw logprob")
        # A group is stamped at dispatch, before any of its calls. With strict
        # monotonic refits this is a conservative lower bound for partial calls.
        # Do not label stale-vs-current policy changes as numerical parity.
        fresh = [i for i, v in enumerate(versions) if v == version]
        if step == 1 and len(fresh) != self.expected_rows:
            raise RuntimeError("First update must qualify every row at the same weight version")
        report = dict(step=step, learner_version=version, rows=len(versions),
                      same_version_rows=len(fresh), stale_rows=len(versions)-len(fresh),
                      behavior_dispatch_versions=versions, groups=groups,
                      stale_rows_numerically_qualified=False,
                      threshold_raw=1e-4, threshold_probability=1e-5,
                      mask_anomalies=False, sample_ids=list(meta.sample_ids),
                      row_group_ids=[tag['group_id'] for tag in meta.tags],
                      numerical_gate_passed=None)
        # Preserve association/version evidence even when StrictLogprobGuard
        # raises. Previously the most important failed batches lost this file.
        write_json(self.directory / f"step_{step}_versions.json", report)
        if fresh:
            try:
                StrictLogprobGuard(self.directory / "same_version", expected_trajectories=len(fresh))(
                    data.select_indices(fresh), None, step
                )
            except RuntimeError:
                report['numerical_gate_passed']=False
                write_json(self.directory / f"step_{step}_versions.json", report)
                raise
            report['numerical_gate_passed']=True
        write_json(self.directory / f"step_{step}_versions.json", report)
        return {"alignment/same_version_rows": len(fresh),
                "alignment/stale_rows": len(versions)-len(fresh)}
