"""Publish model-only DCP shards and keep one finalized recovery checkpoint."""

import copy
import dataclasses
import hashlib
import io
import json
import math
import pickle
import shutil
from pathlib import Path
from typing import Any


def atomic(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def excluded(key: str) -> bool:
    return key.startswith(("optimizer", "rng_state", "opt_param_scheduler"))


def strip_common(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: strip_common(v)
            for k, v in value.items()
            if k not in {"optimizer", "opt_param_scheduler", "rng_state"}
        }
    if isinstance(value, list):
        return [strip_common(v) for v in value]
    return value


def copy_model_only(source: Path | str, destination: Path | str) -> dict[str, Any]:
    """Copy model storage ranges verbatim, excluding optimizer bytes entirely."""
    import torch

    source, destination = Path(source), Path(destination)
    destination.mkdir(exist_ok=False, parents=True)
    metadata_files = list(source.rglob(".metadata"))
    if len(metadata_files) != 1:
        raise ValueError("Expected one Megatron torch_dist metadata file")
    original = metadata_files[0].parent
    target = destination / original.relative_to(source)
    target.mkdir(parents=True, exist_ok=True)
    metadata = pickle.loads(metadata_files[0].read_bytes())
    keep = {k for k in metadata.state_dict_metadata if not excluded(k)}
    if not any(k.startswith("language_model.") for k in keep):
        raise ValueError("No model tensors")
    new = copy.deepcopy(metadata)
    new.state_dict_metadata = {
        k: v for k, v in new.state_dict_metadata.items() if k in keep
    }
    if isinstance(new.planner_data, dict):
        new.planner_data = {k: v for k, v in new.planner_data.items() if k in keep}
    new.storage_data = {}
    entries = {}
    for index, storage in metadata.storage_data.items():
        if index.fqn in keep:
            entries.setdefault(storage.relative_path, []).append((index, storage))
    total = 0
    for filename, items in entries.items():
        if Path(filename).name != filename:
            raise ValueError("Unexpected shard path")
        with (
            (original / filename).open("rb") as src,
            (target / filename).open("wb") as dst,
        ):
            for index, storage in sorted(items, key=lambda x: x[1].offset):
                src.seek(storage.offset)
                offset = dst.tell()
                if index.fqn.startswith("common_state"):
                    value = torch.load(
                        io.BytesIO(src.read(storage.length)),
                        map_location="cpu",
                        weights_only=False,
                    )
                    buffer = io.BytesIO()
                    torch.save(strip_common(value), buffer)
                    raw = buffer.getvalue()
                    dst.write(raw)
                else:
                    remaining = storage.length
                    while remaining:
                        raw = src.read(min(remaining, 8 * 1024 * 1024))
                        if not raw:
                            raise ValueError("Truncated source shard")
                        dst.write(raw)
                        remaining -= len(raw)
                length = dst.tell() - offset
                total += length
                new.storage_data[index] = dataclasses.replace(
                    storage, offset=offset, length=length
                )
    (target / ".metadata").write_bytes(pickle.dumps(new))
    for p in source.rglob("*"):
        if not p.is_file() or p.name == ".metadata" or p.suffix == ".distcp":
            continue
        dest = destination / p.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".pt":
            value = torch.load(p, map_location="cpu", weights_only=False)
            torch.save(strip_common(value), dest)
        else:
            shutil.copy2(p, dest)
    receipt = {
        "model_keys": len(keep),
        "storage_entries": len(new.storage_data),
        "bytes": total,
        "optimizer_absent": not any(excluded(k) for k in new.state_dict_metadata),
    }
    atomic(destination / "model_only_receipt.json", receipt)
    return receipt


def retain(
    campaign: Path | str, report: dict[str, Any], original_model: Path | str
) -> None:
    campaign = Path(campaign)
    step = report["step"]
    reward = report["reward_mean"]
    if (
        report["samples"] != 128
        or len(report["results"]) != 128
        or not math.isfinite(reward)
    ):
        raise ValueError("Incomplete validation")
    pointer = campaign / "best_validation_checkpoint.json"
    best = json.loads(pointer.read_text()) if pointer.exists() else None
    better = best is None or reward > best["reward_mean"]
    if step == 0:
        if better:
            atomic(
                pointer,
                {
                    "step": 0,
                    "reward_mean": reward,
                    "model": str(original_model),
                    "format": "original_hf",
                },
            )
        return
    checkpoint = campaign / "checkpoints" / f"step_{step}"
    info = json.loads((checkpoint / "training_info.json").read_text())
    if info["current_step"] != step or info["trainer_version"] != step:
        raise ValueError("Checkpoint/validation step mismatch")
    if better:
        root = campaign / "best_model"
        root.mkdir(exist_ok=True)
        pending = root / f"pending_{step}"
        ready = root / f"step_{step}"
        if pending.exists():
            shutil.rmtree(pending)
        receipt = copy_model_only(
            checkpoint / "policy/weights", pending / "policy/weights"
        )
        if (checkpoint / "policy/tokenizer").exists():
            shutil.copytree(
                checkpoint / "policy/tokenizer", pending / "policy/tokenizer"
            )
        atomic(
            pending / "selection.json",
            {
                "step": step,
                "reward_mean": reward,
                "validation_sha256": hashlib.sha256(
                    (
                        campaign / f"run/evaluations/step_{step:06d}/metrics.json"
                    ).read_bytes()
                ).hexdigest(),
                **receipt,
            },
        )
        pending.rename(ready)
        atomic(
            pointer,
            {
                "step": step,
                "reward_mean": reward,
                "model": str(ready),
                "format": "native_model_only",
            },
        )
        for p in root.glob("step_*"):
            if p != ready:
                shutil.rmtree(p)
    atomic(
        campaign / "latest_validation_recovery.json",
        {"step": step, "checkpoint": str(checkpoint), "reward_mean": reward},
    )
    for p in (campaign / "checkpoints").glob("step_*"):
        if p.is_dir() and p != checkpoint and int(p.name.split("_")[1]) < step:
            shutil.rmtree(p)
