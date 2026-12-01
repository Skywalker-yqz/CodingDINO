"""Strict raw probability comparison for the NeMo GRPO callback."""

import json
from pathlib import Path


class StrictLogprobGuard:
    def __init__(self, directory: Path, *, expected_trajectories=None):
        self.directory = directory
        self.expected_trajectories = expected_trajectories

    def __call__(self, data, batch, step):
        import torch

        sampled = data["generation_logprobs"][:, 1:].double()
        learner = data["prev_logprobs"][:, 1:].double()
        mask = data["token_mask"][:, 1:].bool()
        if not (data["sample_mask"] == 1).all():
            raise RuntimeError(
                "Strict gate forbids hiding invalid trajectories with sample masking"
            )
        if sampled.shape != learner.shape or mask.shape != sampled.shape or not mask.any():
            raise RuntimeError("Invalid comparison shape or empty generated-token mask")
        if mask.ndim != 2 or not mask.any(dim=-1).all():
            raise RuntimeError("Every trajectory must contribute generated tokens")
        if self.expected_trajectories is not None and (
            mask.shape[0] != self.expected_trajectories
            or data["sample_mask"].numel() != self.expected_trajectories
        ):
            raise RuntimeError("Incomplete configured rollout batch")
        self.directory.mkdir(parents=True, exist_ok=True)
        evidence = {
            key: data[key].detach().cpu()
            for key in (
                "input_ids",
                "input_lengths",
                "position_ids",
                "generation_logprobs",
                "prev_logprobs",
                "token_mask",
                "sample_mask",
            )
            if key in data and torch.is_tensor(data[key])
        }
        torch.save(evidence, self.directory / f"step_{step}_complete_comparison.pt")
        a, b = sampled[mask], learner[mask]
        finite = bool((torch.isfinite(a) & torch.isfinite(b)).all())
        max_abs = float((a - b).abs().max()) if finite else None
        max_prob = float((a.exp() - b.exp()).abs().max()) if finite else None
        passed = finite and max_abs <= 1e-4 and max_prob <= 1e-5
        report = {
            "step": step,
            "tokens": int(mask.sum()),
            "finite": finite,
            "max_abs": max_abs,
            "max_probability_error": max_prob,
            "passed": passed,
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / f"step_{step}.json").write_text(json.dumps(report, allow_nan=False))
        if not passed:
            error = torch.where(mask, (sampled - learner).abs(), 0.0)
            error = torch.nan_to_num(error, nan=float("inf"), posinf=float("inf"))
            row = int(error.max(dim=-1).values.argmax())
            evidence = {
                "row": row,
                "rollout_logprobs": sampled[row].cpu(),
                "learner_logprobs": learner[row].cpu(),
                "mask": mask[row].cpu(),
            }
            for key in ("input_ids", "position_ids", "input_lengths"):
                if key in data and hasattr(data[key], "shape"):
                    evidence[key] = data[key][row].detach().cpu()
            torch.save(evidence, self.directory / f"step_{step}_worst_token_evidence.pt")
            raise RuntimeError(f"Raw logprob gate failed: {report}")
