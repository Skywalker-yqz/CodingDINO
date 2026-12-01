"""Evidence checks for the native two-process qualification and production entry.

These checks do not replace the native forward, refit, optimizer or checkpoint.
Missing evidence fails closed; a process exit code is not qualification evidence.
"""

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path

from img2blender.storage import digest, file_hash, read_json, write_json

_SHA = re.compile(r"[0-9a-f]{64}")
_INVENTORY_FILE = "checkpoint_files.json"


def _require(condition, message):
    if not condition:
        raise ValueError("Training qualification: " + message)


def _sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _within(root, path):
    path = Path(path)
    path = path if path.is_absolute() else root / path
    _require(path.resolve().is_relative_to(root.resolve()), f"artifact escapes run: {path}")
    return path.resolve()


def _model_files(directory, *, dino=False):
    directory = Path(directory)
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and (
            p.suffix == ".safetensors"
            or (
                p.name in {"config.json", "model.safetensors.index.json"}
                if dino
                else p.suffix in {".json", ".txt", ".model", ".tiktoken"}
            )
        )
    )
    _require(any(p.suffix == ".safetensors" for p in files), "model shards missing")
    return {p.name: file_hash(p) for p in files}


def build_identity(code_root, resolved_train_config, *, environment_config, input_files):
    """Bind executable sources, locks, semantic configs, data and initial model bytes.

    Only output locations and the deliberately different stopping/checkpoint
    periods are omitted. Numerical settings, budgets and dataset paths remain bound.
    """
    code = Path(code_root)
    cfg, env = copy.deepcopy(resolved_train_config), copy.deepcopy(environment_config)
    cfg["grpo"].pop("max_num_steps", None)
    cfg["checkpointing"].pop("checkpoint_dir", None)
    cfg["checkpointing"].pop("save_period", None)
    cfg["logger"].pop("log_dir", None)
    cfg.get("env", {}).get("nemo_gym", {}).pop("nemo_gym_log_dir", None)
    for key in ("output", "host", "port"):
        env.pop(key, None)
    _require({"train", "tasks"} <= input_files.keys(), "input manifests missing")
    sources = {
        str(p.relative_to(code)): file_hash(p)
        for folder in ("src", "scripts", "configs", "gym_components")
        for p in sorted((code / folder).rglob("*"))
        if p.is_file() and p.suffix in {".py", ".sh", ".txt", ".yaml", ".json", ".toml"}
    }
    _require(bool(sources), "source tree is empty")
    locks = {
        name: file_hash(code / "third_party" / name)
        for name in (
            "source-lock.json",
            "runtime-lock.json",
            "container-lock.json",
            "patches/manifest.json",
            "patches/0001-shared-training-adapters.patch",
        )
    }
    # An SDK22 receipt must also bind the new runtime and the exact source port.
    # Legacy identities remain readable but cannot qualify this executable tree.
    for path in sorted((code / "third_party/sdk22").glob("*.json")):
        locks[str(path.relative_to(code / "third_party"))] = file_hash(path)
    port = code / "third_party/patches/sdk22-source-port.json"
    if port.exists():
        locks[str(port.relative_to(code / "third_party"))] = file_hash(port)
    identity = {
        "schema_version": 1,
        "sources": sources,
        "locks": locks,
        "training_config": cfg,
        "environment_config": env,
        "inputs": {
            name: {"path": str(Path(path).resolve()), "sha256": file_hash(Path(path))}
            for name, path in sorted(input_files.items())
        },
        "policy_model": _model_files(cfg["policy"]["model_name"]),
        "dino_model": (
            _model_files(env["evaluation"]["dino_model"], dino=True)
            if env["evaluation"].get("reward", "dino") == "dino"
            else None
        ),
    }
    if (
        cfg["policy"]
        .get("generation", {})
        .get("vllm_kwargs", {})
        .get("attention_config", {})
        .get("flash_attn_version")
        == 3
    ):
        _require(os.environ.get("IMG2BLENDER_ATTENTION_PROFILE") == "fa3", "FA3 profile missing")
        receipt = Path(os.environ["FA3_LIBRARY_RECEIPT"])
        library = read_json(receipt)
        for module in library["modules"]:
            _require(file_hash(Path(module["path"])) == module["sha256"], "FA3 library changed")
        identity["fa3_runtime"] = {
            "receipt": str(receipt),
            "sha256": file_hash(receipt),
            "modules": library["modules"],
            "contract": os.environ["FA3_CONTRACT"],
            "source_mode": os.environ["FA3_SOURCE_MODE"],
        }
    if env["evaluation"].get("reward") == "geometry_v1":
        gt = Path(env["evaluation"]["geometry"]["ground_truth_manifest"])
        identity["geometry_ground_truth"] = {
            "path": str(gt),
            "sha256": file_hash(gt),
            "geometry": {
                row["task_id"]: {
                    "path": row["geometry_path"],
                    "sha256": file_hash(Path(row["geometry_path"])),
                }
                for row in read_json(gt)["tasks"]
            },
        }
        if any(
            identity["geometry_ground_truth"]["geometry"][r["task_id"]]["sha256"]
            != r["geometry_sha256"]
            for r in read_json(gt)["tasks"]
        ):
            raise ValueError("Ground truth geometry changed")
    identity["sha256"] = digest(identity)
    return identity


def checkpoint_files(checkpoint):
    """Bind native state and captured learner/RNG bytes, excluding only this inventory."""
    checkpoint = Path(checkpoint)
    files = {
        str(p.relative_to(checkpoint)): file_hash(_within(checkpoint, p))
        for p in sorted(checkpoint.rglob("*"))
        if p.is_file() and str(p.relative_to(checkpoint)) != _INVENTORY_FILE
    }
    _require(bool(files), "native checkpoint files missing")
    _require(
        any(name.startswith("policy/weights/") for name in files), "checkpoint weights missing"
    )
    # Megatron-Bridge writes optimizer/scheduler in the weights checkpoint;
    # optimizer_path is only its save-enable flag (worker.py:4758-4790).
    # Their contents are proven by the complete before/after restore receipts.
    return files


def _receipts(rows, ranks):
    _require(isinstance(rows, list) and len(rows) == ranks, f"expected {ranks} learner receipts")
    _require({r.get("rank") for r in rows} == set(range(ranks)), "learner rank coverage mismatch")
    for row in rows:
        _require(row.get("native_load_rng") is True, "native RNG restore disabled")
        _require(_sha(row.get("worker_rng")), "worker RNG identity missing")
        _require(_finite(row.get("scheduler_num_steps")), "scheduler position missing")
        for name in ("weights", "optimizer", "scheduler"):
            value = row.get(name, {})
            _require(
                value.get("coverage") == "full" and _sha(value.get("sha256")),
                f"{name} full-state hash missing",
            )
            count = value.get("tensor_count")
            _require(
                type(count) is int and count >= (1 if name == "weights" else 0),
                f"{name} tensor coverage invalid",
            )
    return sorted(rows, key=lambda row: row["rank"])


def verify_qualification(run_dir, expected_identity):
    """Read actual evidence and recompute every bound artifact hash, without writing."""
    root = Path(run_dir).resolve()
    evidence = {}
    config = expected_identity["training_config"]
    if "cluster" in config:
        from img2blender.rl.topology import Topology

        topology = Topology.from_config(config)
        ranks, replicas = topology.learner_ranks, topology.rollout_replicas
    else:
        # Historical evidence schema, never emitted by the SDK22 entry.
        ranks, replicas = 32, 8

    def read(path):
        path = _within(root, path)
        value = read_json(path)
        evidence[str(path.relative_to(root))] = file_hash(path)
        return value

    _require(
        read("identity.json") == expected_identity, "current code/config/input identity differs"
    )
    unsigned = {k: v for k, v in expected_identity.items() if k != "sha256"}
    _require(expected_identity.get("sha256") == digest(unsigned), "invalid identity digest")
    previous = None
    checkpoints = []
    aligned_tokens = {}
    attempts = []
    for step in (1, 2):
        restore = read(f"training/restore_to_{step}.json")
        complete = read(f"training/complete_to_{step}.json")
        _require(restore.get("current_step") == step - 1, "wrong native restored step")
        _require(
            complete.get("completed") is True
            and complete.get("state", {}).get("current_step") == step,
            "native training did not reach the requested step",
        )
        manifest_name = complete.get("refit_manifest")
        _require(
            isinstance(manifest_name, str) and Path(manifest_name).is_absolute(),
            "completed driver refit manifest is missing",
        )
        manifest_path = _within(root, manifest_name)
        alignment_dir = complete.get("alignment_dir")
        _require(
            isinstance(alignment_dir, str)
            and Path(alignment_dir).is_absolute()
            and _within(root, alignment_dir) == manifest_path.parent / "alignment",
            "completed driver alignment directory is missing or differs from refit attempt",
        )
        refits = read(manifest_path)
        _require(
            refits.get("schema_version") == 1
            and refits.get("start_step") == step - 1
            and len(refits.get("steps", [])) == 1
            and refits["steps"][0].get("step") == step,
            "refit step coverage missing in completed driver attempt",
        )
        attempts.append((manifest_path, refits["steps"][0]))
        alignment = read(Path(alignment_dir) / f"step_{step}.json")
        _require(
            alignment.get("step") == step
            and alignment.get("passed") is True
            and alignment.get("finite") is True,
            "raw-logprob alignment missing or failed",
        )
        _require(
            type(alignment.get("tokens")) is int and alignment["tokens"] > 0,
            "alignment contains no generated tokens",
        )
        aligned_tokens[step] = alignment["tokens"]
        for key, limit in (("max_abs", 1e-4), ("max_probability_error", 1e-5)):
            _require(
                _finite(alignment.get(key)) and 0 <= alignment[key] <= limit,
                f"raw-logprob {key} exceeds original threshold",
            )
        before = _receipts(read(f"training/learner_before_{step}.json"), ranks)
        after = _receipts(read(f"training/learner_after_{step}.json"), ranks)
        _require(
            any(a["weights"] != b["weights"] for a, b in zip(after, before, strict=True)),
            "no real weight update",
        )
        _require(
            all(
                a["scheduler_num_steps"] > b["scheduler_num_steps"]
                for a, b in zip(after, before, strict=True)
            ),
            "scheduler did not advance",
        )
        if previous is not None:
            # Supplemental compatibility fields are not restored training state.
            fields = (
                "rank",
                "weights",
                "optimizer",
                "scheduler",
                "scheduler_num_steps",
                "worker_rng",
                "native_load_rng",
            )
            _require(
                all(a[k] == b[k] for a, b in zip(before, previous, strict=True) for k in fields),
                "full learner checkpoint/RNG restore mismatch",
            )
            rng = checkpoints[-1] / "controller_rng.pt"
            _require(
                restore.get("controller_rng_restored") is True
                and restore.get("controller_rng_sha256") == file_hash(rng),
                "controller RNG restore evidence missing or mismatched",
            )
        checkpoint = _within(root, complete["checkpoint"])
        _require(
            complete.get("checkpoint_files")
            == read(checkpoint / "checkpoint_files.json")
            == checkpoint_files(checkpoint),
            "checkpoint file inventory changed or is incomplete",
        )
        for name, sha in complete["checkpoint_files"].items():
            evidence[str((checkpoint / name).relative_to(root))] = sha
        _require(
            _receipts(read(checkpoint / "learner_receipt.json"), ranks) == after,
            "checkpoint learner receipt differs from final state",
        )
        evidence[str((checkpoint / "controller_rng.pt").relative_to(root))] = file_hash(
            checkpoint / "controller_rng.pt"
        )
        previous = after
        checkpoints.append(checkpoint)
    _require(checkpoints[0] != checkpoints[1], "qualification did not save distinct checkpoints")
    _require(
        attempts[0][0].parent != attempts[1][0].parent,
        "qualification did not use distinct driver attempts",
    )

    # The synchronous legacy transport has no native version field. Its refit
    # auditor must supply real acknowledgements and call-bound records; do not
    # infer serving versions from learner checkpoints or a passing logprob gate.
    bound_calls = set()
    for manifest_path, step in attempts:
        version = step.get("version")
        _require(type(version) is int and version == step["step"] - 1, "wrong refit version")
        epoch = read(manifest_path.parent / "refits" / f"version_{version}.json")
        _require(
            epoch == step.get("epoch")
            and epoch.get("status") == "ready"
            and epoch.get("version") == version
            and bool(epoch.get("epoch_id")),
            "refit epoch identity missing or changed",
        )
        before = read(f"training/learner_before_{step['step']}.json")
        _require(
            step.get("learner_weights")
            == [
                {"rank": r["rank"], "sha256": r["weights"]["sha256"]}
                for r in sorted(before, key=lambda r: r["rank"])
            ],
            "refit learner identity mismatch",
        )
        acknowledgements = step.get("serving_shards", [])
        _require(
            len(acknowledgements) == replicas
            and epoch.get("serving_shards") == acknowledgements
            and epoch.get("learner_weights") == step.get("learner_weights")
            and len({a.get("refit_future_id") for a in acknowledgements}) == replicas
            and all(
                isinstance(a.get("refit_future_id"), str) and a["refit_future_id"]
                for a in acknowledgements
            )
            and {a.get("shard") for a in acknowledgements} == set(range(replicas))
            and all(
                a.get("version") == version and a.get("acknowledged") is True
                for a in acknowledgements
            ),
            "serving shard acknowledgements missing",
        )
        calls = step.get("calls", [])
        _require(bool(calls), "no rollout calls bound to refit")
        tokens, episodes = 0, set()
        for call in calls:
            path = _within(root, call["path"])
            _require(
                path.name == "weight_version.json" and path not in bound_calls,
                "duplicate or invalid rollout version receipt",
            )
            record = read(path)
            bound_calls.add(path)
            _require(file_hash(path) == call.get("sha256"), "native call evidence changed")
            _require(
                record.get("weight_version_before") == version
                and record.get("weight_version_after") == version,
                "rollout call crossed or lacks the refit version",
            )
            _require(
                record.get("epoch") == epoch and record.get("epoch_sha256") == digest(epoch),
                "native call is not bound to the actual refit epoch",
            )
            turn = read(path.with_name("turn.json"))
            _require(
                record.get("raw_sha256") == digest(turn["raw"]),
                "refit receipt is not bound to the native response",
            )
            captures = [item for item in turn["raw"]["output"] if item.get("generation_token_ids")]
            _require(len(captures) == 1, "expected one native capture per model call")
            capture = captures[0]
            logs = capture.get("generation_log_probs", [])
            _require(
                len(logs) == len(capture["generation_token_ids"]) and all(_finite(v) for v in logs),
                "native logprob capture invalid",
            )
            tokens += len(logs)
            episodes.add(path.parent.parent.parent)
        grpo = expected_identity["training_config"]["grpo"]
        _require(
            len(episodes) == grpo["num_prompts_per_step"] * grpo["num_generations_per_prompt"],
            "refit evidence does not cover the complete rollout batch",
        )
        _require(tokens == aligned_tokens[step["step"]], "native tokens differ from aligned tokens")
    expected_calls = {
        p.with_name("weight_version.json").resolve()
        for p in (root / "environment/episodes").glob("*/model_calls/*/turn.json")
    }
    _require(bound_calls == expected_calls, "unbound native rollout calls")

    if expected_identity["environment_config"]["evaluation"].get("reward") == "geometry_v1":
        from img2blender.rl.geometry_qualification import verify_terminal_geometry

        count = verify_terminal_geometry(root, expected_identity, read, evidence)
        return {
            "schema_version": 1,
            "passed": True,
            "identity_sha256": expected_identity["sha256"],
            "evidence": evidence,
            "geometry_terminal_count": count,
            "scope": "native update/save/process-restart/update, full-state restore, refit and terminal geometry",
        }

    dino_count = 0
    for path in sorted((root / "environment/episodes").glob("*/state.json")):
        state = read(path)
        if state.get("status") != "terminal" or not state.get("selected"):
            continue
        folder = _within(path.parent, "actions/" + state["selected"])
        value = read(folder / "dino.json")
        _require(value == state.get("evaluation"), "terminal reward differs from DINO receipt")
        metrics = value.get("metrics") or {}
        cosine = metrics.get("dino_cosine")
        _require(
            value.get("asset_valid") is True
            and value.get("quality_feedback_to_policy") is False
            and _finite(cosine)
            and -1.00001 <= cosine <= 1.00001,
            "DINO result is absent or invalid",
        )
        _require(
            _finite(value.get("score")) and value["score"] == max(0.0, min(1.0, cosine)),
            "DINO reward mismatch",
        )
        # dino_worker uses json.dumps(sort_keys=True), including default separators.
        dino_weights_sha = hashlib.sha256(
            json.dumps(expected_identity["dino_model"], sort_keys=True).encode()
        ).hexdigest()
        _require(
            metrics.get("weights_sha256") == dino_weights_sha
            and metrics.get("batch_parity") is True
            and metrics.get("backend") == "cpu-fp32",
            "DINO runtime identity differs",
        )
        hashes = {
            name: file_hash(_within(root, p))
            for name, p in {
                "reference": path.parent / "reference.png",
                "prediction": folder / "color.png",
                "scene": folder / "scene.blend",
            }.items()
        }
        hashes.update(
            weights=expected_identity["dino_model"],
            worker=expected_identity["sources"]["src/img2blender/evaluation/dino_worker.py"],
        )
        _require(value.get("identity") == digest(hashes), "DINO candidate/input identity differs")
        for p in (path.parent / "reference.png", folder / "color.png", folder / "scene.blend"):
            evidence[str(p.relative_to(root))] = file_hash(p)
        dino_count += 1
    _require(dino_count > 0, "no actual terminal DINO inference was qualified")
    return {
        "schema_version": 1,
        "passed": True,
        "identity_sha256": expected_identity["sha256"],
        "evidence": evidence,
        "dino_terminal_count": dino_count,
        "scope": "native update/save/process-restart/update, full-state restore and refit",
    }


def finalize_qualification(run_dir, expected_identity):
    report = verify_qualification(run_dir, expected_identity)
    path = Path(run_dir) / "qualification.json"
    _require(not path.exists(), "qualification receipt already exists")
    write_json(path, report)
    return report


def require_qualification(path, expected_identity):
    """Production entry: revalidate receipts instead of trusting a boolean flag."""
    path = Path(path)
    _require(path.name == "qualification.json", "expected a qualification receipt")
    saved = read_json(path)
    current = verify_qualification(path.parent, expected_identity)
    _require(saved == current, "qualification evidence changed since acceptance")
    return current
