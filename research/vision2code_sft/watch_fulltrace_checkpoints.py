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
"""Record every native checkpoint and Adam state before latest-only retention.

This observer schedules no tasks and changes no checkpoint or learner state.
The final record covers training and optimizer state retention only.
"""

import argparse
import fcntl
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from audit_gpu_steps import audit


def read(path):
    for attempt in range(12):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            if attempt == 11:
                raise
            time.sleep(0.25)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def verify_checkpoint(campaign, step):
    checkpoint = campaign / "checkpoints" / f"step_{step}"
    info = read(checkpoint / "training_info.json")
    if info["total_steps"] != step or info["consumed_samples"] != step * 64:
        raise ValueError("Checkpoint has the wrong optimizer cursor")
    records = [
        json.loads(line)
        for line in (campaign / "training_steps.jsonl").read_text().splitlines()
        if line
    ]
    tokens = sum(
        row["expected_primary_loss_tokens"] for row in records if row["step"] <= step
    )
    if info["total_valid_tokens"] != tokens:
        raise ValueError("Checkpoint token cursor differs from actual native training")
    metadata = list((checkpoint / "policy/weights").glob("iter_*/.metadata"))
    if len(metadata) != 1:
        raise ValueError("Native checkpoint metadata is missing or ambiguous")
    raw = metadata[0].read_bytes()
    if not all(
        key in raw for key in [b"optimizer.distributed", b"exp_avg", b"exp_avg_sq"]
    ):
        raise ValueError("Native distributed Adam states are missing")
    shards = sorted(metadata[0].parent.glob("__*.distcp"))
    if len(shards) != 128 or any(path.stat().st_size <= 0 for path in shards):
        raise ValueError("Native distributed checkpoint shards are incomplete")
    remaining = sorted(
        path.name for path in (campaign / "checkpoints").glob("step_*") if path.is_dir()
    )
    if remaining != [f"step_{step}"]:
        raise ValueError("Latest-only checkpoint retention did not finish")
    token_audit = audit(campaign, step)
    return dict(
        passed=True,
        time=time.time(),
        step=step,
        training_info=info,
        distributed_shards=len(shards),
        total_bytes=sum(path.stat().st_size for path in shards),
        native_metadata_sha256=hashlib.sha256(raw).hexdigest(),
        native_adam_states_present=True,
        latest_only=True,
        native_token_and_lr_audit=token_audit,
    )


def checkpoint_ready(campaign, target, final_step, observed):
    """Wait for the native async rename and background pruning to finish."""
    advanced = observed > target or (
        target == final_step and (campaign / "sft_completed.json").exists()
    )
    if not advanced or not (campaign / "checkpoints" / f"step_{target}").is_dir():
        return False
    remaining = sorted(
        path.name for path in (campaign / "checkpoints").glob("step_*") if path.is_dir()
    )
    return remaining == [f"step_{target}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    base = args.root.resolve()
    folder = base / "training/checkpoint_observer"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "observer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(base / "plan.json")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        status = dict(
            time=time.time(),
            pid=os.getpid(),
            modes={},
            scope="Native checkpoint evidence only",
        )
        complete = True
        try:
            for mode in ["no_think", "think_medium"]:
                campaign = base / "training" / mode
                config = read(campaign / "configs/sft.json")
                final_step = read(Path(config["fulltrace_dataset"]))["steps_per_epoch"]
                targets = sorted({*range(50, final_step, 50), final_step})
                progress_path = campaign / "training_progress.json"
                observed = read(progress_path)["step"] if progress_path.exists() else 0
                task_state = "NOT_SUBMITTED"
                submitted = campaign / "submitted.json"
                if submitted.exists():
                    task_id = read(submitted)["task_id"]
                    with opener.open(
                        plan["cluster_url"] + f"/v1/tasks/{task_id}", timeout=20
                    ) as response:
                        task_state = json.load(response)["state"]
                    if task_state in {"FAILED", "CANCELED"}:
                        raise RuntimeError(
                            f"{mode} task{task_id} is {task_state}; diagnosis required"
                        )
                verified = []
                for target in targets:
                    proof = campaign / f"checkpoint{target}_verified.json"
                    if not proof.exists():
                        if checkpoint_ready(campaign, target, final_step, observed):
                            result = verify_checkpoint(campaign, target)
                            write(proof, result)
                            print(
                                json.dumps(
                                    dict(mode=mode, checkpoint=target, verified=True)
                                ),
                                flush=True,
                            )
                    if proof.exists():
                        result = read(proof)
                        if (
                            not result["passed"]
                            or result["step"] != target
                            or not result["native_adam_states_present"]
                            or not result["latest_only"]
                        ):
                            raise ValueError(
                                "Invalid checkpoint evidence: " + str(proof)
                            )
                        verified.append(target)
                status["modes"][mode] = dict(
                    step=observed,
                    task_state=task_state,
                    verified_checkpoints=verified,
                    expected_checkpoints=targets,
                )
                complete = complete and verified == targets
        except (OSError, json.JSONDecodeError) as error:
            status["observation_error"] = str(error)
            complete = False
        except Exception as error:
            write(
                folder / "failed.json",
                dict(time=time.time(), error=str(error), status=status),
            )
            raise
        write(folder / "status.json", status)
        if complete:
            write(folder / "completed.json", status)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
