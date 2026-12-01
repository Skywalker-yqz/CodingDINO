"""Reuse every normal terminal result and rerun only attested HTTP timeouts."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Audited legacy runtime: the admission condition has no timeout; the HTTP
# session has total=1800; successful calls alone update model_seconds; tool
# execution is preceded by an agent event. Never apply this inference to an
# arbitrary runtime that could have other deadlines in the same phase.
LEGACY_SOURCE_SHA256 = {
    "evaluation/vision2code_harness_v2.py": "dddd47a675c470c95f88bcfe56616bdd8fff32c21fa4349774647c75860b6c28",
    "evaluation/trajectory_queue.py": "cc34601beba4511c5f5fbb9ae33efb89954c1b3f31f8fa018b7452a383827e95",
    "harness/vision2code_harness_v2/agent.py": "3b8f9f23e81f878ae20108deb3bbc1c49eccded931bd288f75242e175b40a7d2",
    "harness/vision2code_harness_v3/agent.py": "bf22095e93d3b54724e63453c6d9d90711c61f5d967c097ff1081c5efa00c939",
    "harness/common/completion_http.py": "d6b2d10970b8d32f7fe69c76bbe51bef4fdd04cde1b5033a0b948317208e3b9b",
}


def queued_timeout_proof(source, receipt, row):
    """Attest a legacy model-phase timeout, including unmeasured admission wait.

    The elapsed remainder is a consistency check, not a measurement of queue
    time. Source identity and a fully settled last response establish phase.
    """
    runtime = source / "source160/RL/research/svg_agentic_rl/src/svg_agentic_rl"
    if any(not (runtime / name).is_file() or digest(runtime / name) != sha
           for name, sha in LEGACY_SOURCE_SHA256.items()):
        return None
    episode = row.get("episode", {})
    harness = receipt.parents[3] / "harness.json"
    events_path = receipt.parent / "episode/events.jsonl"
    if (row.get("score", {}).get("status") != "not_submitted"
            or episode.get("failure") != "wall_timeout" or episode.get("submitted_ref")
            or read(harness).get("wall_seconds") is not None):
        return None
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    calls = episode.get("model_calls", 0)
    completions = sorted((receipt.parent / "episode/completions").glob("*.json"))
    if (not events or events[-1].get("source") != "environment" or calls < 1
            or [p.name for p in completions] != [f"{i:04d}.json" for i in range(1, calls + 1)]):
        return None
    records = [read(path) for path in completions]
    response = records[-1]["response"]
    tool_ids = {call["id"] for call in response["choices"][0]["message"].get("tool_calls", [])}
    settled = set()
    for event in events:
        metadata = event.get("tool_call_metadata") or {}
        if event.get("source") == "environment" and (metadata.get("model_response") or {}).get("id") == response["id"]:
            settled.add(metadata.get("tool_call_id"))
    last_metadata = events[-1].get("tool_call_metadata") or {}
    if (not tool_ids or not tool_ids.issubset(settled)
            or (last_metadata.get("model_response") or {}).get("id") != response["id"]
            or sum(r["response"]["usage"]["completion_tokens"] for r in records) != episode.get("output_tokens")):
        return None
    timings = episode.get("timings", {})
    measured = (timings.get("model_seconds", 0) + sum(timings.get("tool_seconds", {}).values())
                + timings.get("completion_trace_seconds", 0) + timings.get("feedback_seconds", 0))
    remainder = episode.get("elapsed_seconds", 0) - measured
    if not remainder > 1790:
        return None
    return dict(classification="verified_legacy_model_phase_http_timeout",
                source_sha256=LEGACY_SOURCE_SHA256, harness_sha256=digest(harness),
                events_sha256=digest(events_path),
                completions_sha256={p.name: digest(p) for p in completions},
                settled_response_id=response["id"], unaccounted_seconds=remainder,
                queue_seconds_measured=False)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verifier():
    path = Path(__file__).with_name("recovery_receipts.py")
    if not path.exists():
        path = Path(__file__).parents[1] / "adapters/recovery_receipts.py"
    spec = importlib.util.spec_from_file_location("timeout_recovery_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verified_request_timeout


def source_tasks(source):
    plan = read(source / "plan.json")
    run = Path(plan["models"][0]["campaign"])
    ids = {row["task_id"] for row in read(run / "inference_submissions.json")}
    ids.update(read(p)["task_id"] for p in (run / "node_submissions").glob("rank_*.json"))
    if len(ids) != plan["nodes_per_model"]:
        raise ValueError("Source task coverage is incomplete")
    return sorted(ids)


def materialize(source, target, states):
    """Link immutable normal attempts; leave only verified timeout IDs absent."""
    if set(states) != set(source_tasks(source)) or set(states.values()) != {"SUCCEEDED"}:
        raise ValueError("Every source producer must succeed before recovery")
    old, new = read(source / "plan.json"), read(target / "plan.json")
    if old["required_training_modes"] != ["no_think"] or new["required_training_modes"] != ["no_think"]:
        raise ValueError("This recovery is for the non-thinking campaign")
    if len(old["models"]) != 1 or len(new["models"]) != 1:
        raise ValueError("Expected one model")
    for key in ("sofy_job", "sofy_url", "cohort_sha256"):
        if old[key] != new[key]:
            raise ValueError("Recovery identity changed: " + key)
    for key in ("weights", "context_tokens", "thinking", "training_mode"):
        if old["models"][0][key] != new["models"][0][key]:
            raise ValueError("Recovery model changed: " + key)
    for root in (source, target):
        if digest(root / "cohort.json") != old["cohort_sha256"]:
            raise ValueError("Frozen cohort changed")
    before, after = (Path(p["models"][0]["campaign"]) for p in (old, new))
    if read(before / "harness.json") != read(after / "harness.json"):
        raise ValueError("Recovery must preserve the complete harness configuration")
    expected = {row["sample_id"] for row in read(source / "cohort.json")}
    results = {p.parent.name: p for p in (before / "results/samples").glob("*/result.json")}
    if set(results) != expected:
        raise ValueError("Source result coverage is incomplete")
    verify = verifier()
    records, retry = [], []
    for sample_id, receipt in sorted(results.items()):
        row = read(receipt)
        status = row["score"]["status"]
        if status not in {"scored", "not_submitted", "missing_input"}:
            raise ValueError("Unreconciled source status: " + sample_id + ": " + status)
        record = dict(sample_id=sample_id, original=str(receipt), original_sha256=digest(receipt))
        episode = row.get("episode", {})
        if episode.get("failure") == "wall_timeout":
            events = receipt.parent / "episode/events.jsonl"
            record.update(classification="verified_request_timeout_1800",
                          harness_sha256=digest(before / "harness.json"), events_sha256=digest(events))
            if not verify(receipt, row, record):
                queued_proof = queued_timeout_proof(source, receipt, row)
                if queued_proof is None:
                    raise ValueError("Unattested timeout cannot be retried: " + sample_id)
                record.update(queued_proof)
            retry.append(sample_id)
        else:
            record["classification"] = "reuse_normal_terminal_regardless_of_score"
        records.append(record)
    samples = after / "results/samples"
    samples.mkdir(parents=True, exist_ok=True)
    for record in records:
        destination = samples / record["sample_id"]
        if record["sample_id"] in retry:
            if destination.exists() or destination.is_symlink():
                raise ValueError("Recovery attempt already exists; reconcile before restarting")
            continue
        original = Path(record["original"]).parent.resolve()
        if destination.is_symlink():
            if destination.resolve() != original:
                raise ValueError("Recovery link changed: " + str(destination))
        elif destination.exists():
            raise ValueError("Refusing to overwrite recovery output: " + str(destination))
        else:
            destination.symlink_to(original, target_is_directory=True)
    proof = dict(source=str(source), target=str(target), source_tasks=states, retry_ids=retry,
                 reused=len(records) - len(retry), records=records, time=time.time())
    write(target / "recovery_reuse_manifest.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source_root.resolve(), args.root.resolve()
    lock = (target / "recovery.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(source / "plan.json")
    ids = source_tasks(source)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        try:
            states = {}
            for task_id in ids:
                with opener.open(plan["sofy_url"] + f"/v1/tasks/{task_id}", timeout=15) as response:
                    states[task_id] = json.load(response)["state"]
            if any(state in {"FAILED", "CANCELED"} for state in states.values()):
                raise ValueError("Source task requires reconciliation: " + str(states))
            write(target / "recovery_status.json", dict(state="WAITING_FOR_SOURCE_INFERENCE", tasks=states, time=time.time()))
            if set(states.values()) == {"SUCCEEDED"}:
                break
        except (OSError, json.JSONDecodeError) as error:
            write(target / "recovery_status.json", dict(state="OBSERVATION_RETRY", error=str(error), time=time.time()))
        time.sleep(30)
    proof = materialize(source, target, states)
    write(target / "recovery_status.json", dict(state="RECOVERY_READY", retry=len(proof["retry_ids"]), reused=proof["reused"], time=time.time()))
    # Keep this same supervisor/process identity while the standard launcher owns
    # inference, all official scorers, and the full-cohort coverage receipts.
    command = [sys.executable, "-u", str(target / "ops/launch_fulltrace_evaluation.py"), "--root", str(target)]
    write(target / "recovery_handoff.json", dict(argv=command, pid=os.getpid(), time=time.time()))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
