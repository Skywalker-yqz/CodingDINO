# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Verify native loss counts and optimizer-step evidence against sealed tensors."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def scalar_values(value):
    if isinstance(value, (list, tuple)):
        return [item for child in value for item in scalar_values(child)]
    return [float(value)]


def audit(campaign, through_step=None):
    config = json.loads((campaign / "configs/sft.json").read_text())
    manifest_path = Path(config["fulltrace_dataset"])
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    ready = json.loads((campaign / "ready.json").read_text())
    mtp_depth = int(config["policy"]["megatron_cfg"].get("mtp_num_layers") or 0)
    if ready["manifest_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Training used a different trajectory manifest")
    if (
        ready["gpus"] != 128
        or ready["global_batch_size"] != 64
        or ready["mtp_depth"] != mtp_depth
    ):
        raise ValueError(
            "Training topology, batch size or MTP depth differs from the requested run"
        )
    records = [
        json.loads(line)
        for line in (campaign / "training_steps.jsonl").read_text().splitlines()
        if line
    ]
    if through_step is not None:
        records = [r for r in records if r["step"] <= through_step]
    expected_steps = list(range(1, (through_step or len(records)) + 1))
    if not records or [r["step"] for r in records] != expected_steps:
        raise ValueError(
            "Native optimizer-step records are missing, duplicated or out of order"
        )
    checks = []
    for record in records:
        start = (record["step"] - 1) * 64
        expected = sum(
            manifest["rows"][ident]["supervised_tokens"]
            for ident in manifest["order"][
                start : min(start + 64, manifest["real_presentations"])
            ]
        )
        if record["expected_primary_loss_tokens"] != expected:
            raise ValueError(
                "Logged expected denominator differs from the sealed source schedule"
            )
        metrics = record["metrics"]
        for key in ("loss", "grad_norm"):
            values = scalar_values(metrics[key])
            if not values or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError("Native " + key + " must be finite and positive")
        counts = metrics["all_mb_metrics"]
        denominator = statistics.mean(scalar_values(counts["global_valid_toks"]))
        # Policy results retain one result per DP shard. The regular packed
        # NLL path gathers CP logprobs before counting the full native mask.
        observed = sum(scalar_values(counts["num_unmasked_tokens"]))
        if abs(denominator - expected) > 0.5 or abs(observed - expected) > 0.5:
            raise ValueError(
                f"Step {record['step']}: expected {expected} generated targets; "
                f"native denominator={denominator}, observed NLL targets={observed}"
            )
        megatron = config["policy"]["megatron_cfg"]
        scheduler, optimizer = megatron["scheduler"], megatron["optimizer"]
        if scheduler["lr_decay_style"] != "cosine":
            raise ValueError(
                "The requested learning-rate schedule must use cosine decay"
            )
        # Native metrics capture the update's LR before the scheduler advances.
        # Bridge multiplies both iteration counts by global batch size, so the
        # sample-based native schedule has the same ratio as these iterations.
        current, warmup = record["step"] - 1, scheduler["lr_warmup_iters"]
        peak, minimum = optimizer["lr"], optimizer["min_lr"]
        if warmup and current <= warmup:
            initial = scheduler["lr_warmup_init"]
            expected_lr = initial + (peak - initial) * current / warmup
        else:
            ratio = (current - warmup) / (scheduler["lr_decay_iters"] - warmup)
            expected_lr = minimum + 0.5 * (math.cos(math.pi * ratio) + 1) * (
                peak - minimum
            )
        observed_lr = scalar_values(counts["lr"])
        if not observed_lr or not all(
            math.isclose(v, expected_lr, rel_tol=1e-6, abs_tol=1e-12)
            for v in observed_lr
        ):
            raise ValueError(
                f"Step {record['step']}: native LR differs from warmup/cosine schedule"
            )
        checks.append(
            dict(
                step=record["step"],
                expected_tokens=expected,
                native_denominator=denominator,
                observed_nll_targets=observed,
                expected_lr=expected_lr,
                native_lr=observed_lr,
                loss=scalar_values(metrics["loss"]),
                grad_norm=scalar_values(metrics["grad_norm"]),
            )
        )
    return dict(
        passed=True,
        checked_steps=len(checks),
        last_step=checks[-1]["step"],
        checks=checks,
        native_global_batch_size=64,
        gpus=128,
        mtp_depth=mtp_depth,
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--through-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.campaign, args.through_step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}), flush=True)


if __name__ == "__main__":
    main()
