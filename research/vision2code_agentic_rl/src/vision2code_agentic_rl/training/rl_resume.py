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

"""Qualify and seed a native Vision2Code model, optimizer and data-state resume."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, cast

import yaml

from vision2code_agentic_rl.harness.common.workspace import atomic_write


G_QUALIFIED_SOURCE_REPAIRS: dict[str, tuple[str | None, str]] = {}
G_QUALIFIED_UID_GID_SOURCE_REPAIRS: dict[str, tuple[str | None, str]] = {}
G_QUALIFIED_ADDITIONAL_SOURCE_REPAIRS: dict[str, tuple[tuple[str, str], ...]] = {}


@dataclass(frozen=True)
class ResumeInput:
    source_checkpoint: Path
    source_campaign: Path
    source_task_id: int
    source_step: int
    consumed_samples: int
    training_info_sha256: str
    logprob_guard_sha256: str
    consecutive_anomalous_steps: int
    qualified_source_repairs: tuple[str, ...] = ()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_source_stopped(source_campaign: Path) -> None:
    """Require native termination or an externally canceled, fully cleaned run."""
    if (source_campaign / "launch/node_0/failed.json").is_file() or (
        source_campaign / "launch/finished.json"
    ).is_file():
        return
    path = source_campaign / "launch/external_stop.json"
    if not path.is_file():
        raise ValueError(
            "The source campaign must be stopped before seeding its checkpoint"
        )
    receipt = json.loads(path.read_text())
    task_id = json.loads((source_campaign / "launch/head_ready.json").read_text())[
        "task_id"
    ]
    nodes = receipt.get("nodes", {})
    expected = receipt.get("expected_node_ids", [])
    if (
        receipt.get("schema") != "vision2code.external_stop.v1"
        or receipt.get("task_id") != task_id
        or receipt.get("terminal_task", {}).get("task_id") != task_id
        or receipt.get("terminal_task", {}).get("state")
        not in {"CANCELED", "CANCELLED", "FAILED"}
        or receipt.get("source_manifest_sha256")
        != digest(source_campaign / "source_manifest.json")
        or receipt.get("config_sha256") != digest(source_campaign / "configs/rl.json")
        or len(expected) != 16
        or len(set(expected)) != 16
        or set(nodes) != set(expected)
    ):
        raise ValueError(
            "Invalid external stop identity, configuration or node coverage"
        )
    if any(
        row.get("gpu_query_returncode") != 0
        or row.get("gpu_pids") != []
        or row.get("owned_pids") != []
        for row in nodes.values()
    ):
        raise ValueError(
            "External stop still has live processes or incomplete GPU cleanup evidence"
        )


def validate_resume_input(campaign: Path, config: dict) -> ResumeInput:
    """Fail before allocating workers if the selected checkpoint changes the run."""
    campaign = campaign.resolve()
    checkpoint = Path(config["vision2code_rl"]["resume_checkpoint"]).absolute()
    source_campaign = checkpoint.parent.parent
    if (
        checkpoint.resolve() != checkpoint
        or checkpoint.parent.name != "checkpoints"
        or source_campaign.parent != campaign.parent
        or source_campaign == campaign
        or re.fullmatch(r"step_[1-9]\d*", checkpoint.name) is None
    ):
        raise ValueError(
            "Resume requires a finalized checkpoint from an owned sibling campaign"
        )
    validate_source_stopped(source_campaign)
    source_manifest = json.loads((source_campaign / "source_manifest.json").read_text())
    target_manifest = json.loads((campaign / "source_manifest.json").read_text())
    if digest(source_campaign / "configs/rl.json") != source_manifest["config_sha256"]:
        raise ValueError("Source campaign configuration changed")
    if digest(campaign / "configs/rl.json") != target_manifest["config_sha256"]:
        raise ValueError("Resume campaign configuration changed")
    permitted = {
        "research/vision2code_agentic_rl/src/vision2code_agentic_rl/gym/vision2code_harness_v1.py",
        "research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/input_media.py",
        "research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_config.py",
        "research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_driver.py",
        "research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_media.py",
        "research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_resume.py",
    }
    source_files, target_files = source_manifest["files"], target_manifest["files"]
    qualified_repairs = []
    for name in source_files.keys() | target_files.keys():
        if name not in permitted and source_files.get(name) != target_files.get(name):
            repair = (source_files.get(name), target_files.get(name))
            if (
                G_QUALIFIED_SOURCE_REPAIRS.get(name) == repair
                or G_QUALIFIED_UID_GID_SOURCE_REPAIRS.get(name) == repair
                or repair in G_QUALIFIED_ADDITIONAL_SOURCE_REPAIRS.get(name, ())
            ):
                qualified_repairs.append(name)
                continue
            raise ValueError(f"Resume changed unqualified source: {name}")

    def rebind(value: object) -> object:
        if isinstance(value, str) and value.startswith(str(source_campaign) + "/"):
            return str(campaign) + value[len(str(source_campaign)) :]
        if isinstance(value, list):
            return [rebind(item) for item in value]
        if isinstance(value, dict):
            return {key: rebind(item) for key, item in value.items()}
        return value

    source = cast(
        dict[str, Any],
        rebind(json.loads((source_campaign / "configs/rl.json").read_text())),
    )
    source["grpo"]["val_at_start"] = False
    if config["grpo"]["val_at_start"]:
        raise ValueError("Native resume cannot create a new step-zero baseline")
    # Only media locations change; the original records and input SHA256s remain identical.
    source_agent = source["env"]["nemo_gym"]["vision2code_agent"][
        "responses_api_agents"
    ]["swe_agents"]
    target_agent = config["env"]["nemo_gym"]["vision2code_agent"][
        "responses_api_agents"
    ]["swe_agents"]
    source_agent.pop("input_media_root", None)
    target_env = json.loads(json.dumps(config["env"]))
    target_env["nemo_gym"]["vision2code_agent"]["responses_api_agents"][
        "swe_agents"
    ].pop("input_media_root", None)
    for key in [
        "policy",
        "loss_fn",
        "grpo",
        "async_rl",
        "cluster",
        "data",
        "checkpointing",
        "svg_logprob_anomaly_policy",
        "svg_training_algorithm",
        "svg_token_delivery",
        "svg_async_single_controller",
    ]:
        if source[key] != config[key]:
            raise ValueError(f"Native resume changed {key}")
    if source["env"] != target_env:
        raise ValueError(
            "Native resume changed environment, prompts or reward settings"
        )
    if (
        target_agent.get("input_media_root")
        != config["vision2code_rl"]["input_media_root"]
    ):
        raise ValueError(
            "Native resume media snapshot differs across agent configuration"
        )
    if rebind(
        json.loads((source_campaign / "configs/harness.json").read_text())
    ) != json.loads((campaign / "configs/harness.json").read_text()):
        raise ValueError("Native resume changed harness, tools or rollout budgets")

    saved = yaml.safe_load((checkpoint / "config.yaml").read_text())
    for key in ["data_sha256", "validation"]:
        if saved["vision2code_rl"][key] != config["vision2code_rl"][key]:
            raise ValueError(f"Checkpoint identity differs from the frozen run: {key}")
    for split, field in [("train", "data_sha256"), ("validation", "validation")]:
        path = Path(config["data"][split]["data_path"])
        expected = config["vision2code_rl"][field]
        if split == "validation":
            expected = expected["sha256"]
        if digest(path) != expected:
            raise ValueError(f"Native resume changed frozen {split} data")
    info_path = checkpoint / "training_info.json"
    info = json.loads(info_path.read_text())
    step = int(checkpoint.name.split("_")[-1])
    if (
        info["current_step"] != step
        or info["trainer_version"] != step
        or step >= config["grpo"]["max_num_steps"]
        or info["consumed_samples"] != step * config["grpo"]["num_prompts_per_step"]
    ):
        raise ValueError(
            "Checkpoint step, optimizer version or consumed samples disagree"
        )
    for name in [
        "train_dataloader.pt",
        "replay_buffer_metadata.pt",
        "rollout_recovery.pt",
        "data_plane/metadata.json",
        "data_plane/controller_state.pkl",
    ]:
        if not (checkpoint / name).is_file():
            raise ValueError(f"Native resume is missing {name}")
    snapshot = json.loads((checkpoint / "data_plane/metadata.json").read_text())
    metadata = snapshot["user_metadata"]
    if (
        snapshot["storage_saved"] is not True
        or metadata["mode"] != "authoritative"
        or metadata["single_controller_train_steps"] != step
        or metadata["rollout_recovery_payload_sha256"]
        != digest(checkpoint / "rollout_recovery.pt")
    ):
        raise ValueError("Native resume data-plane state is incomplete or changed")
    guard = source_campaign / "run/logprob_diagnostics" / f"async_step_{step:04d}.json"
    history = json.loads(guard.read_text())
    streak = history["consecutive_anomalous_steps"]
    if (
        history["step"] != step
        or history["raw_finite_passed"] is not True
        or type(streak) is not int
        or streak < 0
        or bool(history["quarantined_rows"]) != bool(streak)
    ):
        raise ValueError("Native resume logprob history is inconsistent")
    task = json.loads((source_campaign / "launch/head_ready.json").read_text())[
        "task_id"
    ]
    return ResumeInput(
        checkpoint,
        source_campaign,
        task,
        step,
        info["consumed_samples"],
        digest(info_path),
        digest(guard),
        streak,
        tuple(sorted(qualified_repairs)),
    )


def seed_native_resume(record: ResumeInput, campaign: Path) -> Path:
    """Hard-link stopped native states and retain historical metric provenance."""
    # Native optimizer detection imports Torch/Megatron and is only needed for resume.
    from nemo_rl.utils.checkpoint import CheckpointManager

    weights, optimizer = CheckpointManager.get_resume_paths(record.source_checkpoint)
    if weights is None or optimizer is None:
        raise ValueError(
            "Native resume requires actual saved model and optimizer contents"
        )
    if (
        digest(record.source_checkpoint / "training_info.json")
        != record.training_info_sha256
    ):
        raise ValueError("Checkpoint changed after resume qualification")
    for path in record.source_checkpoint.rglob("*"):
        if path.is_symlink():
            raise ValueError("Source checkpoint contains a symlink")
    destination_root = campaign / "checkpoints"
    destination_root.mkdir(parents=True, exist_ok=False)
    pending = destination_root / ("tmp_" + record.source_checkpoint.name)
    shutil.copytree(record.source_checkpoint, pending, copy_function=os.link)
    if digest(pending / "training_info.json") != record.training_info_sha256:
        raise ValueError("Seeded checkpoint changed during copy")
    destination = destination_root / record.source_checkpoint.name
    pending.replace(destination)
    run = campaign / "run"
    guard_name = f"async_step_{record.source_step:04d}.json"
    guard = record.source_campaign / "run/logprob_diagnostics" / guard_name
    if digest(guard) != record.logprob_guard_sha256:
        raise ValueError("Source logprob history changed during resume")
    atomic_write(run / "logprob_diagnostics" / guard_name, guard.read_bytes())
    for path in (record.source_campaign / "run/evaluations").glob(
        "step_*/metrics.json"
    ):
        report = json.loads(path.read_text())
        if report["step"] <= record.source_step:
            target = run / "evaluations" / path.parent.name
            target.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(path, target / "metrics.json")
    for step in range(1, record.source_step + 1):
        for suffix in ["metrics", "timing"]:
            name = f"training_step_{step:06d}_{suffix}.json"
            shutil.copyfile(record.source_campaign / name, campaign / name)
    audit = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(record).items()
    }
    audit.update(
        seeded_checkpoint=str(destination),
        initialization="native model, optimizer and authoritative data-state resume",
        history_scope=f"Only parent updates through step {record.source_step} are carried forward",
    )
    atomic_write(
        run / "native_resume_input.json", (json.dumps(audit, indent=2) + "\n").encode()
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.campaign / "configs/rl.json").read_text())
    record = validate_resume_input(args.campaign, config)
    print(json.dumps(asdict(record), default=str, indent=2), flush=True)


if __name__ == "__main__":
    main()
