# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quarantine rare finite synchronous logprob anomalies before native GRPO."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from vision2code_agentic_rl.config import LogprobGuardConfig
from vision2code_agentic_rl.training.logprobs import LogprobGuard, write_input_capture
from vision2code_agentic_rl.harness.common.workspace import atomic_write


class LogprobAnomalyPolicy(BaseModel, extra="forbid"):
    """Keep the previously qualified asynchronous experiment's hard ceilings."""

    expected_rows: Literal[512] = 512
    max_quarantined_rows: int = Field(default=4, ge=1, le=4)
    max_quarantined_fraction: float = Field(default=0.01, gt=0, le=0.01)
    max_consecutive_anomalous_steps: int | None = Field(default=None, ge=1, le=2)


@dataclass
class BoundedLogprobGuard:
    """Archive original inputs, then mask only rare finite same-policy failures.

    This callback runs before advantage computation and the optimizer update.
    It never resamples or changes rewards, tokens, observations or surviving
    logprobs. Shape, nonfinite, positive and widespread errors abort.
    Native GRPO normalizes over the remaining sample_mask; zero placeholders
    on quarantined rows prevent masked exponentials from overflowing.
    """

    directory: Path
    config: LogprobGuardConfig
    tokenizer: Any
    anomaly_policy: LogprobAnomalyPolicy
    consecutive_anomalous_steps: int = field(default=0, init=False)

    def __call__(
        self, data: BatchedDataDict, batch: BatchedDataDict, step: int
    ) -> None:
        generated = data["generation_logprobs"]
        previous = data["prev_logprobs"]
        tokens = data["token_mask"]
        samples = data["sample_mask"]
        rows = self.anomaly_policy.expected_rows
        if (
            generated.ndim != 2
            or generated.shape != previous.shape
            or generated.shape != tokens.shape
            or generated.shape != data["input_ids"].shape
            or generated.shape[0] != rows
            or samples.shape != (rows,)
            or len(batch["message_log"]) != rows
            or len(batch["extra_env_info"]) != rows
        ):
            raise ValueError("Synchronous raw logprob/identity shapes disagree")
        mask = tokens[:, 1:].bool() & samples.bool()[:, None]
        raw_exception = None
        try:
            LogprobGuard(self.directory, self.config, self.tokenizer)(data, batch, step)
        except RuntimeError as error:
            if not str(error).startswith(
                "Raw logprob parity failed before policy update"
            ):
                raise
            raw_exception = error
        if (
            not torch.isfinite(generated[:, 1:][mask]).all()
            or not torch.isfinite(previous[:, 1:][mask]).all()
        ):
            raise ValueError(
                "Nonfinite raw logprobs must abort before the policy update"
            ) from raw_exception
        if (generated[:, 1:][mask] > 1e-5).any() or (
            previous[:, 1:][mask] > 1e-5
        ).any():
            raise ValueError(
                "Positive raw logprobs must abort before the policy update"
            )

        bad = torch.zeros(rows, dtype=torch.bool, device=generated.device)
        if raw_exception is not None:
            delta = torch.where(
                mask, (generated[:, 1:].double() - previous[:, 1:].double()).abs(), 0.0
            )
            counts = mask.sum(-1)
            sequence_error = torch.where(
                counts > 0,
                (torch.exp(delta) * mask).sum(-1) / counts.clamp_min(1),
                1.0,
            )
            bad = (delta.amax(-1) > self.config.max_abs_error) | (
                sequence_error > self.config.max_sequence_mult_prob_error
            )
        count = int(bad.sum())
        self.consecutive_anomalous_steps = (
            self.consecutive_anomalous_steps + 1 if count else 0
        )
        indices = bad.nonzero().flatten().tolist()
        summary = {
            "step": step,
            "rows": rows,
            "same_version_rows": rows,
            "stale_rows": 0,
            "raw_finite_passed": True,
            "raw_parity_passed": raw_exception is None,
            "quarantined_rows": count,
            "quarantined_sample_ids": [
                batch["extra_env_info"][i].get("sample_id") for i in indices
            ],
            "physical_rows_preserved": rows,
            "resampled_rows": 0,
            "rewards_modified": False,
            "sample_mask_modified": False,
            "policy_update_started": False,
            "consecutive_anomalous_steps": self.consecutive_anomalous_steps,
            "anomaly_policy": self.anomaly_policy.model_dump(),
        }
        if count:
            permitted = (
                count <= self.anomaly_policy.max_quarantined_rows
                and count / rows <= self.anomaly_policy.max_quarantined_fraction
                and (
                    self.anomaly_policy.max_consecutive_anomalous_steps is None
                    or self.consecutive_anomalous_steps
                    <= self.anomaly_policy.max_consecutive_anomalous_steps
                )
            )
            if not permitted:
                summary["update_permitted"] = False
                self._save(summary, step)
                raise RuntimeError(
                    "Logprob anomalies exceed the predeclared quarantine budget"
                ) from raw_exception
            quarantined = data.select_indices(indices)
            raw_inputs = {
                key: quarantined[key]
                for key in (
                    "input_ids",
                    "input_lengths",
                    "generation_logprobs",
                    "prev_logprobs",
                    "token_mask",
                    "sample_mask",
                )
            }
            raw_inputs.update(quarantined.get_multimodal_dict(as_tensors=False))
            capture = write_input_capture(
                self.directory / f"quarantine_step_{step:04d}_input.npz",
                {
                    "summary": summary,
                    "input_data": raw_inputs,
                    "message_log": [
                        [
                            {
                                key: message[key]
                                for key in (
                                    "role",
                                    "token_ids",
                                    "generation_logprobs",
                                    "token_loss_mask",
                                )
                                if key in message
                            }
                            for message in batch["message_log"][i]
                        ]
                        for i in indices
                    ],
                    "identities": [batch["extra_env_info"][i] for i in indices],
                },
                self.config.max_capture_bytes,
            )
            summary["quarantine_capture"] = capture
            summary["quarantine_archive_bytes"] = capture["bytes"]
            summary["all_quarantined_original_inputs_captured"] = True
            survivors = samples.clone()
            survivors[bad.to(survivors.device)] = 0
            loss_generated, loss_previous = generated.clone(), previous.clone()
            loss_generated[bad] = 0
            loss_previous[bad.to(previous.device)] = 0
            data.update(
                sample_mask=survivors,
                generation_logprobs=loss_generated,
                prev_logprobs=loss_previous,
            )
            summary["sample_mask_modified"] = True
            summary["loss_placeholders_only_on_quarantined_rows"] = True
        summary["effective_rows"] = int((data["sample_mask"] > 0).sum())
        summary["update_permitted"] = True
        self._save(summary, step)

    def _save(self, summary: dict, step: int) -> None:
        atomic_write(
            self.directory / f"bounded_step_{step:04d}.json",
            (json.dumps(summary, indent=2) + "\n").encode(),
        )
        print("SVG_BOUNDED_RAW_LOGPROB_GUARD " + json.dumps(summary), flush=True)
