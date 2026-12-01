"""Start the deferred medium SFT only after non-thinking six-set scoring finishes."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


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


def evaluation_finished(evaluation, task):
    marker = evaluation / "scoring_finished.json"
    if not marker.is_file():
        return None
    plan = read(evaluation / "plan.json")
    if plan["required_training_modes"] != ["no_think"] or len(plan["models"]) != 1:
        raise ValueError("Expected the user-requested non-thinking evaluation")
    final = read(marker)
    model = plan["models"][0]
    row = final["models"][0]
    if len(final["models"]) != 1 or row["name"] != model["name"]:
        raise ValueError("Evaluation result identity differs from the selected model")
    if row["state"] != "SCORES_READY_FOR_COVERAGE_AUDIT":
        raise ValueError("Official scoring has not finished")
    if len(row["inference_tasks"]) != plan["nodes_per_model"]:
        raise ValueError("Inference task coverage is incomplete")
    if {item["benchmark"] for item in row["official_tasks"]} != {
        "vfig",
        "cc_hard",
        "3dharnessbench",
        "video",
    }:
        raise ValueError("Official metric task coverage is incomplete")
    for item in [*row["inference_tasks"], *row["official_tasks"]]:
        if task(item["task_id"])["state"] != "SUCCEEDED":
            raise ValueError("Evaluation task is not complete")
    run = Path(model["campaign"])
    native = read(run / "native_completion_audit.json")
    if not native["passed"] or native["records"] != plan["cohort_records"]:
        raise ValueError("Native evaluation receipt coverage is incomplete")
    report = read(run / "reports/progress.json")
    if {r["benchmark"] for r in report["rows"]} != set(plan["benchmarks"]):
        raise ValueError("All six benchmark reports are required")
    drawai = read(run / "official_drawai/summary.json")
    if not drawai["complete"] or drawai["scoring"] != "official39criteria":
        raise ValueError("The official DrawAI rubric has not finished")
    return dict(
        passed=True,
        evaluation=str(evaluation),
        reports=str(run / "reports"),
        model=model["model_id"],
        records=native["records"],
        native_statuses=native["statuses"],
        benchmarks=plan["benchmarks"],
        available_inputs=plan["available_inputs"],
        time=time.time(),
    )


def spawn_once(receipt, argv, log_path):
    if receipt.exists():
        raise RuntimeError(
            "Existing launch receipt requires reconciliation: " + str(receipt)
        )
    intent = receipt.with_suffix(".intent.json")
    if intent.exists():
        raise RuntimeError("Unresolved launch intent: " + str(intent))
    write(intent, dict(argv=argv, time=time.time()))
    environment = {
        k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")
    }
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    with log_path.open("a") as log:
        process = subprocess.Popen(
            argv,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    result = dict(pid=process.pid, pgid=process.pid, argv=argv, time=time.time())
    write(receipt, result)
    intent.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--training-python", default=sys.executable, help="Interpreter for the training controller and checkpoint observer")
    args = parser.parse_args()
    base, evaluation = args.training_root.resolve(), args.evaluation_root.resolve()
    folder = base / "training/after_non_thinking_evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "watcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(evaluation / "plan.json")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def task(task_id):
        with opener.open(
            plan["sofy_url"] + f"/v1/tasks/{task_id}", timeout=20
        ) as response:
            return json.load(response)

    while True:
        try:
            proof = evaluation_finished(evaluation, task)
            if proof is not None:
                break
            write(
                folder / "status.json",
                dict(
                    state="WAITING_FOR_NONTHINK_SIX_SET_SCORING",
                    pid=os.getpid(),
                    time=time.time(),
                ),
            )
        except (OSError, json.JSONDecodeError) as error:
            write(
                folder / "status.json",
                dict(state="OBSERVATION_RETRY", error=str(error), time=time.time()),
            )
        time.sleep(30)
    write(folder / "evaluation_gate_passed.json", proof)
    medium = base / "training/think_medium"
    if (medium / "submitted.json").exists() or (
        medium / "training_progress.json"
    ).exists():
        raise RuntimeError("Medium attempt must be reconciled before scheduling")
    prefix = [
        "uv",
        "run",
        "--no-project",
        "--offline",
        "--python",
        args.training_python,
        "python",
        "-u",
    ]
    training = spawn_once(
        folder / "training_launcher.json",
        [
            *prefix,
            str(base / "source/training_controller_v1/train_fulltrace_campaign.py"),
            "--root",
            str(base),
        ],
        base / "training/pipeline/controller_after_nonthink_eval.log",
    )
    observer = spawn_once(
        folder / "checkpoint_observer_launcher.json",
        [
            *prefix,
            str(base / "source/checkpoint_observer_v2/watch_fulltrace_checkpoints.py"),
            "--root",
            str(base),
        ],
        base / "training/checkpoint_observer/observer_after_nonthink_eval.log",
    )
    write(base / "training/pipeline/launcher.json", training)
    write(base / "training/checkpoint_observer/launcher.json", observer)
    write(
        folder / "status.json",
        dict(
            state="MEDIUM_TRAINING_CONTROLLER_STARTED",
            training=training,
            checkpoint_observer=observer,
            time=time.time(),
        ),
    )


if __name__ == "__main__":
    main()
