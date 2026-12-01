# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Version-aware native SC gates with bounded, reported anomaly quarantine."""

from vision2code_agentic_rl.paths import PROJECT_ROOT

import json
import hashlib
import os
import subprocess
import time
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import ray

from nemo_rl.algorithms.grpo import validate
from nemo_rl.data.multimodal_utils import present_multimodal_fields
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from vision2code_agentic_rl.config import LogprobGuardConfig
from vision2code_agentic_rl.gym.metrics import read_episode_metrics
from vision2code_agentic_rl.training.logprobs import LogprobGuard, write_input_capture
from vision2code_agentic_rl.harness.common.workspace import atomic_write


@contextmanager
def exclusive_validation(environments: dict, audit_path: Path) -> Iterator[None]:
    """Drain training model calls on every Gym replica and resume in all cases."""
    handles = environments["nemo_gym"].all_handles
    started = time.monotonic()
    audit = dict(phase="draining", replicas=len(handles))
    try:
        paused = ray.get(
            [handle.set_model_evaluation_priority.remote(True) for handle in handles]
        )
        if not paused or any(
            not row["enabled"] or row["active_training"] != 0 for row in paused
        ):
            raise RuntimeError("Validation must own inference before it starts")
        audit.update(
            phase="validation", paused=paused, drain_seconds=time.monotonic() - started
        )
        atomic_write(audit_path, json.dumps(audit, indent=2).encode())
        yield
    finally:
        resumed = ray.get(
            [handle.set_model_evaluation_priority.remote(False) for handle in handles]
        )
        audit.update(
            phase="resumed", resumed=resumed, total_seconds=time.monotonic() - started
        )
        atomic_write(audit_path, json.dumps(audit, indent=2).encode())


@dataclass
class AsyncLogprobGuard:
    """TIS handles stale policies; only rare finite fresh-row failures are masked.

    Transport, version, shape, NaN/Inf and widespread failures remain
    fatal. Original raw diagnostics are written before any loss-input changes.
    Quarantine never uses reward or evaluation results and never resamples.
    ``None`` retains the legacy strict gate for the existing CPU qualification.
    """

    directory: Path
    config: LogprobGuardConfig
    tokenizer: Any
    anomaly_policy: dict[str, Any] | None = None
    expected_rows: int = 512
    consecutive_anomalous_steps: int = field(default=0, init=False)

    def __call__(
        self,
        trainer: Any,
        meta: Any,
        step: int,
        version: int,
        *,
        expected_episodes: int | None = None,
        chunk_index: int | None = None,
    ) -> dict[str, float]:
        expected = (
            self.expected_rows if expected_episodes is None else expected_episodes
        )
        if not 0 < expected <= self.expected_rows:
            raise ValueError("Invalid expected episode count for the logprob guard")
        directory = (
            self.directory
            if chunk_index is None
            else self.directory / f"chunk_{chunk_index:02d}"
        )
        fields = [
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "prev_logprobs",
            "token_mask",
            "sample_mask",
        ]
        # Parity needs only numeric columns. Fetch original images lazily for
        # a first-step/failure capture instead of moving every row to the driver.
        data = trainer.read_from_dataplane(meta, select_fields=fields)
        multimodal_fields = present_multimodal_fields(meta)

        def read_original_row(index: int) -> BatchedDataDict:
            selected = data.select_indices([index])
            if multimodal_fields:
                multimodal = trainer.read_from_dataplane(
                    meta.subset([index]), select_fields=multimodal_fields
                )
                selected.update(multimodal)
            return selected

        generated = data["generation_logprobs"]
        previous = data["prev_logprobs"]
        mask = data["token_mask"].bool() & data["sample_mask"].bool()[:, None]
        if generated.shape != previous.shape or generated.shape != mask.shape:
            raise ValueError("Async raw token/logprob/mask shapes disagree")
        if (
            not torch.isfinite(generated[mask]).all()
            or not torch.isfinite(previous[mask]).all()
        ):
            raise ValueError(
                "Nonfinite async raw logprobs; do not hide a numerical failure"
            )
        if (generated[mask] > 1e-5).any() or (previous[mask] > 1e-5).any():
            raise ValueError("Raw logprobs cannot exceed zero")
        if len(meta.tags) != len(meta.sample_ids) or len(meta.sample_ids) != len(mask):
            raise ValueError("Async row/version identities disagree")
        versions = [int(tag["weight_version"]) for tag in meta.tags]
        if any(value < 0 or value > version for value in versions):
            raise ValueError("Invalid/future async behavior-policy version")
        same = [i for i, value in enumerate(versions) if value == version]
        if step == 1 and len(same) != len(versions):
            raise ValueError(
                "First async update must be an entirely same-version batch"
            )
        policy = self.anomaly_policy
        logical_rows = (
            len({tag["episode_id"] for tag in meta.tags})
            if all(tag.get("episode_id") is not None for tag in meta.tags)
            else len(versions)
        )
        if (
            policy is not None or expected_episodes is not None
        ) and logical_rows != expected:
            raise ValueError(
                f"The training batch requires {expected} complete episodes, "
                f"got {logical_rows}"
            )
        bad = torch.zeros(len(versions), dtype=torch.bool)
        if same:
            fresh = data.select_indices(same)
            identities = [
                dict(meta.tags[i], sample_id=meta.sample_ids[i]) for i in same
            ]
            batch = BatchedDataDict(
                {"message_log": [[] for _ in same], "extra_env_info": identities}
            )
            try:
                LogprobGuard(directory / "same_version", self.config, self.tokenizer)(
                    fresh,
                    batch,
                    step,
                    capture_input_loader=lambda row: read_original_row(same[row]),
                )
            except RuntimeError as error:
                if not str(error).startswith(
                    "Raw logprob parity failed before policy update"
                ):
                    raise
                if policy is None:
                    raise
                fresh_mask = (
                    fresh["token_mask"][:, 1:].bool()
                    & fresh["sample_mask"].bool()[:, None]
                )
                delta = torch.where(
                    fresh_mask,
                    (
                        fresh["generation_logprobs"][:, 1:].double()
                        - fresh["prev_logprobs"][:, 1:].double()
                    ).abs(),
                    0.0,
                )
                counts = fresh_mask.sum(-1)
                seq_error = torch.where(
                    counts > 0,
                    (torch.exp(delta) * fresh_mask).sum(-1) / counts.clamp_min(1),
                    1.0,
                )
                fresh_bad = (delta.amax(-1) > self.config.max_abs_error) | (
                    seq_error > self.config.max_sequence_mult_prob_error
                )
                bad[torch.tensor(same)] = fresh_bad.cpu()
                count = int(bad.sum())
                self.consecutive_anomalous_steps += 1
                if (
                    not count
                    or count > policy["max_quarantined_rows"]
                    or count / len(versions) > policy["max_quarantined_fraction"]
                    or (
                        policy["max_consecutive_anomalous_steps"] is not None
                        and self.consecutive_anomalous_steps
                        > policy["max_consecutive_anomalous_steps"]
                    )
                ):
                    raise RuntimeError(
                        "Logprob anomalies exceed the predeclared quarantine budget"
                    ) from error
        count = int(bad.sum())
        if not count:
            self.consecutive_anomalous_steps = 0
        summary = {
            "step": step,
            "learner_version": version,
            "rows": len(versions),
            "same_version_rows": len(same),
            "stale_rows": len(versions) - len(same),
            "max_lag": version - min(versions),
            "raw_generated_token_count": int(mask.sum()),
            "raw_finite_passed": True,
            "sample_mask_modified": bool(count),
            "stale_correction": "configured_native_TIS_cap2",
            "same_version_parity_checked": bool(same),
            "quarantined_rows": count,
            "quarantined_fraction": count / len(versions),
            "physical_rows_preserved": len(versions),
            "quarantined_sample_ids": [
                meta.sample_ids[i] for i in bad.nonzero().flatten().tolist()
            ],
            "quarantined_group_ids": [
                meta.tags[i]["group_id"] for i in bad.nonzero().flatten().tolist()
            ],
            "resampled_rows": 0,
            "rewards_modified": False,
            "consecutive_anomalous_steps": self.consecutive_anomalous_steps,
        }
        if count:
            indices = bad.nonzero().flatten().tolist()
            archive_bytes = 0
            captures = []
            for index in indices:
                quarantined = read_original_row(index)
                raw_inputs = {key: quarantined[key] for key in fields}
                raw_inputs.update(quarantined.get_multimodal_dict(as_tensors=False))
                capture = write_input_capture(
                    directory / f"quarantine_step_{step:04d}_row_{index:03d}.npz",
                    {
                        "summary": summary,
                        "input_data": raw_inputs,
                        "identities": [meta.tags[index]],
                    },
                    self.config.max_capture_bytes,
                )
                captures.append(capture)
                archive_bytes += capture["bytes"]
            summary["quarantine_captures"] = captures
            summary["all_quarantined_original_inputs_captured"] = True
            summary["quarantine_archive_bytes"] = archive_bytes
            # Native survivor normalization uses sample_mask. Finite placeholders
            # keep exponentials on quarantined rows from overflowing before the
            # zero mask is applied; retained rows and token masks stay untouched.
            survivors = data["sample_mask"].clone()
            survivors[bad.to(survivors.device)] = 0
            loss_generated = generated.clone()
            loss_previous = previous.clone()
            loss_generated[bad.to(generated.device)] = 0
            loss_previous[bad.to(previous.device)] = 0
            trainer.write_to_dataplane(
                meta,
                {
                    "sample_mask": survivors,
                    "generation_logprobs": loss_generated,
                    "prev_logprobs": loss_previous,
                },
            )
            summary["loss_placeholders_only_on_quarantined_rows"] = True
            summary["effective_rows"] = int((survivors > 0).sum())
        else:
            summary["effective_rows"] = int((data["sample_mask"] > 0).sum())
        atomic_write(
            directory / f"async_step_{step:04d}.json",
            (json.dumps(summary, indent=2) + "\n").encode(),
        )
        print("SVG_ASYNC_RAW_LOGPROB_GUARD " + json.dumps(summary), flush=True)
        return {
            "raw_lp_quarantined_rows": float(count),
            "raw_lp_quarantined_fraction": count / len(versions),
            "raw_lp_effective_rows": float(summary["effective_rows"]),
            "raw_lp_stale_rows": float(summary["stale_rows"]),
            "raw_lp_same_version_rows": float(len(same)),
            "raw_lp_max_lag": float(summary["max_lag"]),
        }
