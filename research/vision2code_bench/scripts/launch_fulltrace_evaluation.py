"""Gate the prepared evaluation on its selected, audited SFT exports."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def verify_inference_qualification(path, max_num_seqs, *, context_tokens, thinking=None, reasoning_effort=None):
    report = read(path)
    if report.get('context_tokens') != context_tokens:
        raise ValueError('Inference qualification context does not match the selected evaluation')
    if not report.get('passed') or not report.get('context_budget_validated') or report.get('exact_greedy_sequences') != 32:
        raise ValueError('Actual context and greedy batch qualification are required')
    template_kwargs = report.get('request_chat_template_kwargs')
    if thinking is True and (
        not isinstance(template_kwargs, dict)
        or template_kwargs.get('enable_thinking') is not True
        or template_kwargs.get('preserve_thinking') is not True
        or template_kwargs.get('reasoning_effort') != reasoning_effort
    ):
        raise ValueError('Qualification requests did not exercise the selected thinking mode')
    if thinking is False and template_kwargs is not None and template_kwargs.get('enable_thinking') is not False:
        raise ValueError('Qualification requests did not exercise non-thinking mode')
    reference = next(r for r in report['results'] if r['service']['max_num_seqs'] == 8)
    tokens = reference['rounds'][-1]['token_ids']
    if len(tokens) != 32 or any(t is None for t in tokens):
        raise ValueError('Qualified reference generation tokens are incomplete')
    candidates = [row for result in report['results']
                  if result['service']['max_num_seqs'] >= max_num_seqs
                  for row in result['rounds'] if row['client_concurrency'] == max_num_seqs]
    accepted = []
    for row in candidates:
        before, after = row['metrics_before'], row['metrics_after']
        key = 'vllm:num_preemptions_total'
        if key not in before or key not in after:
            continue
        if row['token_ids'] == tokens and after[key] == before[key]:
            accepted.append(row)
    if not accepted:
        raise ValueError('Selected batch profile lacks matching tokens without KV preemption')
    proof = dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                max_num_seqs=max_num_seqs, context_tokens=report['context_tokens'],
                exact_greedy_sequences=32, no_preemptions=True)
    if template_kwargs is not None:
        proof['request_chat_template_kwargs'] = template_kwargs
    return proof


def verify_plan_inference_qualifications(plan):
    """Each selected context budget needs its own unchanged GPU qualification."""
    profiles = plan.get("inference_qualifications", {})
    for model in plan["models"]:
        context = model["context_tokens"]
        qualification = profiles.get(str(context), plan.get("inference_qualification"))
        if not qualification:
            raise ValueError(f"Missing inference qualification for context {context}")
        observed = verify_inference_qualification(
            qualification["path"], plan["max_num_seqs"], context_tokens=context,
            thinking=model.get("thinking"), reasoning_effort=model.get("reasoning_effort"),
        )
        if observed != qualification:
            raise ValueError("The frozen inference qualification receipt changed")


def verified_training(plan, task):
    training = Path(plan["training_root"])
    required = plan.get("required_training_modes", ["no_think", "think_medium"])
    if (
        set(required) == {"no_think", "think_medium"}
        and not (training / "training/both_models_completed.json").is_file()
    ):
        return None
    if (
        not required
        or len(set(required)) != len(required)
        or set(required) - {"no_think", "think_medium"}
    ):
        raise ValueError("Invalid required formal training modes")
    if {model["training_mode"] for model in plan["models"]} != set(required) or len(
        plan["models"]
    ) != len(required):
        raise ValueError(
            "Selected models do not match the required formal training modes"
        )
    proofs = {}
    expected_steps = plan.get("checkpoint_step", 194)
    expected_trajectories = plan.get("training_trajectories", 12379)
    if expected_steps < 1 or expected_trajectories < 1:
        raise ValueError("Training completion counts must be positive")
    for model in plan["models"]:
        run = training / "training" / model["training_mode"]
        if not (run / "verified.json").is_file():
            return None
        proof = read(run / "verified.json")
        if (
            not proof["passed"]
            or proof["steps"] != expected_steps
            or proof["trajectories"] != expected_trajectories
        ):
            raise ValueError("Formal requested-step training audit failed")
        if (
            proof["weights"] != model["weights"]
            or proof["checkpoint"] != model["checkpoint"]
        ):
            raise ValueError("Evaluation points to a different checkpoint")
        if task(read(run / "submitted.json")["task_id"])["state"] != "SUCCEEDED":
            raise ValueError("Formal training task has not succeeded")
        mtp = read(run / "trained_mtp_audit.json")
        mtp_depth = plan.get("training_mtp_depth", 3)
        if proof.get("mtp_training_depth", 3) != mtp_depth:
            raise ValueError("Training MTP depth differs from the evaluation plan")
        if mtp_depth == 0:
            checks = mtp.get("checks", [])
            if (
                not mtp["passed"]
                or mtp.get("expected_updated") is not False
                or mtp["changed_mtp_tensors"]
                or mtp.get("dtype_changes_excluded_from_update_evidence")
                or not checks
                or len(checks) != mtp.get("native_mtp_tensors")
                or any(
                    row["original_sha256"] != row["trained_sha256"]
                    for row in checks
                )
            ):
                raise ValueError("Frozen original MTP export was not verified")
        elif not mtp["passed"] or not mtp["changed_mtp_tensors"]:
            raise ValueError("Final trained MTP export was not verified")
        weights = Path(model["weights"])
        for name in [
            "config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "model.safetensors.index.json",
        ]:
            if not (weights / name).is_file():
                raise ValueError("Final HF export is incomplete: " + name)
        proofs[model["name"]] = dict(
            proof,
            verified_receipt_sha256=hashlib.sha256(
                (run / "verified.json").read_bytes()
            ).hexdigest(),
        )
    return proofs


def submit_once(path, argv, *, run=subprocess.run):
    if path.exists():
        result = read(path)
        if result["argv"] != argv or "task_id" not in result:
            raise ValueError("Submission receipt requires reconciliation")
        return result["task_id"]
    intent = path.with_suffix(".intent.json")
    if intent.exists():
        raise RuntimeError("Unresolved submission intent: " + str(intent))
    write(intent, dict(argv=argv, time=time.time()))
    # SOFY is internal; keep its routing separate from the external rubric judge.
    environment = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    result = run(argv, capture_output=True, text=True, timeout=90, env=environment)
    match = re.search(r"Submitted task (\d+)", result.stdout)
    receipt = dict(
        argv=argv,
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
    )
    if match:
        receipt["task_id"] = int(match[1])
    write(path, receipt)
    if not match:
        raise RuntimeError("Submission requires reconciliation: " + str(path))
    intent.unlink()
    return receipt["task_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    base = args.root.resolve()
    lock = (base / "launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(base / "plan.json")
    if plan.get('context_budget_source') == 'vllm' or plan.get('max_num_seqs', 8) != 8:
        verify_plan_inference_qualifications(plan)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def task(task_id):
        with opener.open(
            plan["sofy_url"] + f"/v1/tasks/{task_id}", timeout=20
        ) as response:
            return json.load(response)

    while True:
        proofs = verified_training(plan, task)
        if args.check_only:
            print(json.dumps(dict(ready=proofs is not None, gpu_tasks_submitted=False)))
            return
        if proofs is not None:
            break
        write(
            base / "launch_status.json",
            dict(
                state="WAITING_FOR_REQUIRED_VERIFIED_TRAININGS",
                time=time.time(),
                pid=os.getpid(),
            ),
        )
        time.sleep(30)
    if (
        hashlib.sha256((base / "cohort.json").read_bytes()).hexdigest()
        != plan["cohort_sha256"]
    ):
        raise ValueError("Prepared benchmark cohort changed")
    for name, expected in plan["prepared_files"].items():
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Prepared evaluation file changed: " + name)
    for source_name in ["source160", "source256"]:
        manifest = read(base / source_name / "source_manifest.json")
        for name, expected in manifest["files"].items():
            if (
                hashlib.sha256(
                    (base / source_name / "RL" / name).read_bytes()
                ).hexdigest()
                != expected
            ):
                raise ValueError("Frozen evaluation source changed: " + name)
    write(
        base / "training_gate_passed.json",
        dict(passed=True, proofs=proofs, time=time.time()),
    )
    for model in plan["models"]:
        run = Path(model["campaign"])
        write(
            run / "export_completed.json",
            dict(
                weights=model["weights"],
                optimizer_updates=0,
                training_updates=plan.get("checkpoint_step", 194),
                source="Audited formal complete-trace SFT export; no conversion updates",
            ),
        )
        argv = [
            "sofy",
            "submit",
            "--job-name",
            plan["sofy_job"],
            "--name",
            "v2c-fulltrace-" + model["name"] + "-node0",
            "--description",
            "Evaluate selected complete-trace Qwen27B after native optimizer and trained MTP audits; dedicated128GPU only",
            "--nodes",
            "1",
            "--gpus-per-node",
            "8",
            "--priority",
            "1",
            "--cmd",
            "env V2C_LOGICAL_RANK=0 bash " + shlex.quote(str(run / "ops/run.sh")),
        ]
        task_id = submit_once(run / "node_submissions/rank_0.json", argv)
        write(
            run / "inference_submissions.json", [dict(logical_rank=0, task_id=task_id)]
        )
    script = base / "ops/controller.py"
    spec = importlib.util.spec_from_file_location("fulltrace_bench_controller", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.argv = [str(script), "--root", str(base)]
    module.main()


if __name__ == "__main__":
    main()
