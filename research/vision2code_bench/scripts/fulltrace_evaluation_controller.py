"""Own the selected-model campaign and stage all official metrics with receipts."""

import argparse
import datetime
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def include_drawai(run):
    """Keep the separately hosted official DrawAI scorer in the six-set report."""
    summary_path = run / "official_drawai/summary.json"
    summary = read(summary_path)
    assert summary["complete"] and summary["scoring"] == "official39criteria", summary
    report_path = run / "reports/progress.json"
    report = read(report_path)
    row = next(r for r in report["rows"] if r["benchmark"] == "drawai_bench")
    row["metrics"] = summary["metric_valid_mean"]
    row["coverage"] = dict(
        summary["metric_valid_n"],
        official_rows=summary["records"],
        full39_scored=summary["full39_scored"],
    )
    row["sources"] = [
        str(summary_path),
        str(summary_path.with_name("per_sample.jsonl")),
    ]
    row["errors"] = summary["rule_errors"]
    row["official_aggregate"] = summary.get("original_official_aggregate")
    row["protocol_note"] = summary["protocol_note"]
    write(report_path, report)
    markdown = run / "reports/progress.md"
    with markdown.open("a") as stream:
        stream.write("\n## DrawAI official 39 criteria\n\n")
        stream.write(
            f"Complete records: {summary['records']}; full39 scored: {summary['full39_scored']}.\n\n"
        )
        stream.write(f"Source: `{summary_path}`\n\n{summary['protocol_note']}\n")


def drawai_environment(chromium):
    """Preserve the judge's network route independently of internal SOFY calls."""
    return dict(os.environ, DRAWAI_CHROMIUM_REAL=chromium, PYTHONDONTWRITEBYTECODE="1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    base = args.root.resolve()
    lock = (base / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(base / "plan.json")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    environment = {
        k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")
    }
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    draws = {}

    def task(task_id):
        with opener.open(
            plan["sofy_url"] + f"/v1/tasks/{task_id}", timeout=20
        ) as response:
            return json.load(response)

    def submit(path, *, name, command, nodes, gpus):
        if path.exists():
            return read(path)["task_id"]
        # A durable intent prevents accidental duplicate scheduling after an uncertain response.
        intent = path.with_suffix(".intent.json")
        if intent.exists():
            raise RuntimeError(f"Unresolved submission intent: {intent}")
        argv = [
            "sofy",
            "submit",
            "--job-name",
            plan["sofy_job"],
            "--name",
            name,
            "--description",
            "User-requested final SFT27B six-benchmark evaluation; frozen source and immutable submissions; dedicated128GPU cluster only.",
            "--nodes",
            str(nodes),
            "--gpus-per-node",
            str(gpus),
            "--priority",
            "1",
            "--cmd",
            command,
        ]
        write(intent, {"argv": argv, "time": time.time()})
        result = subprocess.run(
            argv, env=environment, capture_output=True, text=True, timeout=60
        )
        receipt = {
            "argv": argv,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
        match = re.search(r"Submitted task (\d+)", result.stdout)
        if match:
            receipt["task_id"] = int(match[1])
        write(path, receipt)
        if result.returncode or not match:
            raise RuntimeError(f"Submission needs review: {path}")
        intent.unlink()
        return receipt["task_id"]

    def stage_scores(model, run):
        marker = run / "official_submissions.json"
        if marker.exists():
            return read(marker)
        paths = list(run.glob("results/samples/*/result.json"))
        rows = [read(p) for p in paths]
        expected = {r["sample_id"] for r in read(run / "cohort.json")}
        assert {r["sample_id"] for r in rows} == expected
        statuses = Counter(r["score"]["status"] for r in rows)
        assert 'pending_scoring' not in statuses, statuses
        unresolved = [r['sample_id'] for r in rows if r['score']['status'] == 'infrastructure_error']
        # Compass explicitly excludes these unknown outcomes from its official
        # metric domain. Other adapters require a separate coverage decision.
        assert all(r['benchmark'] == 'code2video_compass_v2v'
                   for r in rows if r['score']['status'] == 'infrastructure_error')
        write(
            run / "native_completion_audit.json",
            {
                "passed": True,
                "records": len(rows),
                "statuses": dict(statuses),
                "context_tokens": model["context_tokens"],
                "thinking": model["thinking"],
                "submission_policy": "explicit_finish",
                "unresolved_infrastructure_ids": unresolved,
                "metric_domain_policy": "Infrastructure outcomes remain unknown, excluded without assigning zero",
            },
        )
        command = [
            sys.executable,
            str(base / "source_bench/adapters/export_submissions.py"),
            "--run",
            str(run),
            "--output",
            str(run / "official_submissions"),
        ]
        subprocess.run(command, check=True, env=environment, timeout=180)
        jobs = []
        for benchmark, nodes, gpus in [
            ("vfig", 1, 8),
            ("cc_hard", 1, 4),
            ("3dharnessbench", 1, 1),
            (
                "video",
                plan.get("score_video_nodes", 8),
                plan.get("score_video_gpus", 4),
            ),
        ]:
            command = shlex.join(["bash", str(run / "ops/score.sh"), benchmark])
            path = run / "score_submissions" / f"{benchmark}.json"
            jobs.append(
                {
                    "benchmark": benchmark,
                    "task_id": submit(
                        path,
                        name=f"v2c-final-{model['name']}-{benchmark}",
                        command=command,
                        nodes=nodes,
                        gpus=gpus,
                    ),
                }
            )
        write(marker, jobs)
        return jobs

    def drawai(model, run):
        output = run / "official_drawai"
        if (output / "summary.json").exists() and read(output / "summary.json").get(
            "complete"
        ):
            return {"state": "COMPLETE", "summary": read(output / "summary.json")}
        if plan.get("external_drawai", False):
            return {"state": "WAITING_FOR_COMPATIBLE_OFFICIAL_SCORER",
                    "required_scoring": "official39criteria", "output": str(output)}
        if model["name"] not in draws:
            started = output / "started.json"
            if started.exists():
                return {
                    "state": "REQUIRES_PROCESS_RECONCILIATION",
                    "receipt": str(started),
                }
            output.mkdir(exist_ok=True)
            command = [
                sys.executable,
                str(base / "source_bench/adapters/score_drawai.py"),
                "--index",
                str(run / "official_submissions/index.json"),
                "--output",
                str(output),
                "--model",
                model["model_id"],
                "--dataset",
                plan["drawai_dataset"],
                "--repo",
                plan["drawai_repo"],
                "--codex-bin",
                plan["codex_bin"],
                "--host-codex-home",
                plan["codex_home"],
                "--browser",
                plan["drawai_browser_wrapper"],
            ]
            log = (output / "launcher.log").open("a")
            env = drawai_environment(plan["drawai_chromium"])
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            draws[model["name"]] = (process, log)
            write(
                started,
                {"pid": process.pid, "argv": command, "scoring": "official39criteria"},
            )
        process, log = draws[model["name"]]
        code = process.poll()
        if code is not None:
            log.flush()
        summary_path = output / "summary.json"
        complete = (
            code == 0 and summary_path.exists() and read(summary_path).get("complete")
        )
        return {
            "state": "RUNNING"
            if code is None
            else "COMPLETE"
            if complete
            else "FAILED_REQUIRES_REVIEW",
            "pid": process.pid,
            "exit_code": code,
        }

    write(
        base / "controller_process.json", {"pid": os.getpid(), "started": time.time()}
    )
    while True:
        status = {
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "models": [],
        }
        complete = True
        for model in plan["models"]:
            run = Path(model["campaign"])
            first = read(run / "inference_submissions.json")[0]
            first_state = task(first["task_id"])["state"]
            if first_state in {"FAILED", "CANCELED"}:
                raise RuntimeError(
                    f"Initial {model['name']} task failed: {first['task_id']}"
                )
            tasks = [{"logical_rank": 0, "task_id": first["task_id"]}]
            if (run / "bench_nodes/0/ready.json").exists():
                ready = read(run / "bench_nodes/0/ready.json")
                assert (
                    ready["thinking"] == model["thinking"]
                    and ready["context_tokens"] == model["context_tokens"]
                )
                for rank in range(1, plan["nodes_per_model"]):
                    path = run / "node_submissions" / f"rank_{rank}.json"
                    cmd = f"env V2C_LOGICAL_RANK={rank} bash " + shlex.quote(
                        str(run / "ops/run.sh")
                    )
                    tid = submit(
                        path,
                        name=f"v2c-final-{model['name']}-node{rank}",
                        command=cmd,
                        nodes=1,
                        gpus=8,
                    )
                    tasks.append({"logical_rank": rank, "task_id": tid})
            states = [{**row, "state": task(row["task_id"])["state"]} for row in tasks]
            failed = [row for row in states if row["state"] in {"FAILED", "CANCELED"}]
            row = {
                "name": model["name"],
                "context_tokens": model["context_tokens"],
                "thinking": model["thinking"],
                "nodes_ready": len(list(run.glob("bench_nodes/*/ready.json"))),
                "inference_tasks": states,
                "processed": len(list(run.glob("results/samples/*/result.json"))),
            }
            if failed:
                row["state"] = "INFERENCE_FAILED_REQUIRES_DIAGNOSIS"
                row["failed"] = failed
                complete = False
            elif len(states) == plan["nodes_per_model"] and all(
                t["state"] == "SUCCEEDED" for t in states
            ):
                jobs = stage_scores(model, run)
                row["official_tasks"] = [
                    {**j, "state": task(j["task_id"])["state"]} for j in jobs
                ]
                row["drawai"] = drawai(model, run)
                row["state"] = "OFFICIAL_SCORING"
                row['unresolved_infrastructure_ids'] = read(run / 'native_completion_audit.json').get(
                    'unresolved_infrastructure_ids', [])
                if all(j["state"] == "SUCCEEDED" for j in row["official_tasks"]):
                    runs = run / "report_runs.json"
                    write(runs, [{"run": str(run), "mode": model["model_id"]}])
                    subprocess.run(
                        [
                            sys.executable,
                            str(base / "source_bench/scripts/collect.py"),
                            "--runs",
                            str(runs),
                            "--scores",
                            str(run / "official_metrics"),
                            "--output",
                            str(run / "reports"),
                        ],
                        check=True,
                        env=environment,
                    )
                    if row['drawai']['state'] == 'COMPLETE':
                        include_drawai(run)
                    if row['drawai']['state'] == 'COMPLETE' and not row['unresolved_infrastructure_ids']:
                        row["state"] = "SCORES_READY_FOR_COVERAGE_AUDIT"
                    else:
                        row['state'] = 'AVAILABLE_SCORES_READY_WITH_UNRESOLVED_COVERAGE'
                        complete = False
                else:
                    complete = False
            else:
                row["state"] = "INFERENCE"
                complete = False
            status["models"].append(row)
        write(base / "status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        if complete:
            write(base / "scoring_finished.json", status)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
