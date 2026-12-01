"""Fail-closed evidence gates for partial rollout qualification and continuation."""
import math
import os
from pathlib import Path

from img2blender.storage import read_json, write_json, file_hash


def parameter_fingerprints(report):
    # Publication metadata changes even if an optimizer update was ineffective.
    # Only actual tensor values/layouts establish a changed model.
    return {row["tp_rank"]: row["parameters"] for row in report["weights"]}


def numerical(row, raw="raw_max", probability="probability_max"):
    if row.get("passed") is not True or row.get("finite") is not True or row.get("tokens", 0) <= 0:
        raise RuntimeError("Missing successful finite token comparison")
    for key, limit in ((raw, 1e-4), (probability, 1e-5)):
        value = row.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= limit:
            raise RuntimeError("Unchanged numerical acceptance failed: " + key)


def prerequisites(*, require_continuation=True):
    """Actual GPU probes, not exit codes or startup-only receipts."""
    partial = Path(os.environ["BLENDER_SC_PARTIAL_PROOF"])
    long = Path(os.environ["BLENDER_SC_LONG_PROOF"])
    evidence = {}

    def read(path):
        value = read_json(path)
        evidence[str(path.resolve())] = file_hash(path)
        return value

    if require_continuation and read(partial / "result.json").get("passed") is not True:
        raise RuntimeError("Real partial/refit continuation is not qualified")
    for i in range(2):
        before = read(partial / f"prefix_v0_{i}.json")
        numerical(before)
        if require_continuation:
            after = read(partial / f"continuation_v1_{i}.json")
            numerical(after)
            if before["tokens"] + after["tokens"] != 256:
                raise RuntimeError("Incomplete diagnostic partial continuation")
    weights = []
    for version in (0, 1):
        receipt = read(partial / "refits" / f"version_{version}.json")
        if not receipt.get("all_actual_shards_equal") or receipt.get("physical_rollout_gpus") != 16:
            raise RuntimeError("Partial probe did not verify distinct GPUs and identical replicas")
        weights.append(parameter_fingerprints(read(partial / "refits" / f"v{version}_replica0.json")))
    if weights[0] == weights[1]:
        raise RuntimeError("Partial probe did not actually change inference weights")
    result, fixture = read(long / "result.json"), read(long / "fixture.json")
    if result.get("passed") is not True or result.get("loss") != "clipped_pg":
        raise RuntimeError("Production PG backward on the longest trajectory is not qualified")
    if not fixture.get("exact_tokens_mask_and_probabilities") or fixture.get("truncated") is not False:
        raise RuntimeError("Long input must remain unchanged")
    if fixture.get("tokens", 0) < 225204 or fixture.get("images", 0) < 79:
        raise RuntimeError("Long replay did not cover the original failure")
    numerical(read(long / "alignment.json"))
    return evidence


def production_evidence():
    direct = os.environ.get("IMG2BLENDER_SC_USER_DIRECT") == "1"
    if direct and os.environ.get("IMG2BLENDER_SC_DIRECT_FULL") != "1":
        raise RuntimeError("User-directed launch requires the direct full entry")
    result=dict(partial_continuation_qualified=not direct,
                user_directed_launch=direct,
                evidence=prerequisites(require_continuation=not direct),
                two_step_rehearsal=False,
                pending_validation=["updated retained continuation"] if direct else [],
                raw_logprob_threshold=1e-4, probability_threshold=1e-5)
    proof=os.environ.get('BLENDER_SC_OPAQUE_L2_PROOF')
    if proof:
        value=read_json(Path(proof))
        if (value.get('passed') is not True or value.get('raw_logprob_threshold')!=1e-4
                or value.get('probability_threshold')!=1e-5 or not value.get('evidence')):
            raise RuntimeError('Opaque L2 proof failed or changed the unchanged thresholds')
        for path,digest in value['evidence'].items():
            if file_hash(Path(path))!=digest:
                raise RuntimeError('Opaque L2 GPU evidence changed: '+path)
        result['learner_l2_repair']=dict(proof=proof,sha256=file_hash(Path(proof)),scope=value['scope'])
    return result


def finalize(output):
    from img2blender.rl.qualification import _receipts

    output = Path(output)
    root = output / "training"
    evidence = prerequisites()

    def read(path):
        value = read_json(path)
        evidence[str(path.resolve())] = file_hash(path)
        return value

    rows = []
    for step in (1, 2):
        if read(root / f"restore_to_{step}.json")["current_step"] != step - 1:
            raise RuntimeError("Wrong restart step")
        end = read(root / f"controller_to_{step}.json")
        if end["train_steps"] != step or end["trainer_version"] != step:
            raise RuntimeError("Missing optimizer update or weight version")
        checkpoint = root / "checkpoints" / f"step_{step}"
        inventory = read(checkpoint / "checkpoint_files.json")
        # The native finalization audit hashes all tensor files. Verify recovery
        # metadata here; the new process checks every file before admission.
        if not any(name.startswith("policy/weights/") for name in inventory):
            raise RuntimeError("Incomplete checkpoint inventory")
        rows.append(_receipts(read(checkpoint / "learner_receipt.json"), 128))
        versions = read(root / "alignment" / f"step_{step}_versions.json")
        if versions["rows"] != 48 or sorted(versions["groups"].values()) != [8] * 6:
            raise RuntimeError("Incomplete GRPO groups")
        if step == 1 and versions["same_version_rows"] != 48:
            raise RuntimeError("First update must compare all 48 trajectories")
        if versions["same_version_rows"]:
            numerical(read(root / "alignment/same_version" / f"step_{step}.json"),
                      raw="max_abs", probability="max_probability_error")
    restored = read(root / "checkpoint_audit/restore_audit_1.json")
    for key in ("restored", "optimizer", "weights", "worker_rng", "controller_rng",
                "scheduler", "dataloader"):
        if restored.get(key) is not True:
            raise RuntimeError("Checkpoint recovery was not verified: " + key)
    if restored.get("ranks") != 128 or not restored.get("data_plane"):
        raise RuntimeError("Missing full-rank or partial data-plane recovery")
    for field in ("weights", "optimizer"):
        if all(a[field] == b[field] for a, b in zip(*rows, strict=True)):
            raise RuntimeError("Second update did not change " + field)
    if any(b["scheduler_num_steps"] <= a["scheduler_num_steps"] for a, b in zip(*rows, strict=True)):
        raise RuntimeError("Optimizer scheduler did not advance")
    for version in (0, 1):
        refit = read(root / "refits" / f"version_{version}.json")
        if (refit.get("replicas"), refit.get("physical_rollout_gpus"),
            refit.get("all_actual_shards_equal")) != (32, 128, True):
            raise RuntimeError("Full fleet refit not qualified")
    receipt = dict(passed=True, production_qualified=True, resume_step=2,
        scope="128-GPU partial GRPO step1, new-process recovery, step2",
        identity_sha256=file_hash(root / "identity.json"), evidence=evidence)
    write_json(output / "qualification.json", receipt)
    return receipt


def verify_resume(path, root):
    receipt = read_json(Path(path))
    if receipt.get("production_qualified") is not True or receipt.get("resume_step") != 2:
        raise RuntimeError("No production qualification")
    if receipt["identity_sha256"] != file_hash(Path(root) / "identity.json"):
        raise RuntimeError("Qualified identity changed")
    for path, sha in receipt["evidence"].items():
        if file_hash(Path(path)) != sha:
            raise RuntimeError("Qualification evidence changed: " + path)
    prerequisites()
