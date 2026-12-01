# SPDX-License-Identifier: Apache-2.0
"""Aggregate native DINOv2/DINOv3 & official 6-benchmark results for a Harness v1 campaign."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def mean_or_none(vals: list[float]) -> float | None:
    clean = [v for v in vals if finite(v)]
    return statistics.mean(clean) if clean else None


def fmt(v: float | None, digits: int = 6) -> str:
    return f"{v:.{digits}f}" if v is not None and finite(v) else "—"


def summarize_mode(mode_spec: dict[str, Any], bench_root: Path) -> dict[str, Any]:
    run_dir = Path(mode_spec["run_dir"])
    cohort = json.loads((run_dir / "cohort.json").read_text())
    model_id = mode_spec["model_id"]

    # Run official collect.py into run_dir / reports
    runs_spec = run_dir / "report_runs.json"
    runs_spec.write_text(
        json.dumps([{"kind": "full_six", "run": str(run_dir), "mode": model_id}], indent=2)
        + "\n"
    )
    if (run_dir / "official_scores").is_dir():
        for mdir in (run_dir / "official_scores/3dharnessbench").glob(
            "Single-view/w_texture/*/_metrics"
        ):
            if not (mdir / "final_metrics.json").is_file() and (
                mdir / "shape_uni3d.json"
            ).is_file():
                ocfg_path = run_dir.parent / "official_config.json"
                if ocfg_path.is_file():
                    ocfg = json.loads(ocfg_path.read_text())
                    py3d = Path(ocfg["runtime_root"]) / "3dharness/bin/python"
                    repo3d = Path(ocfg["repos"]) / "3DHarnessBench"
                    subprocess.run(
                        [
                            str(py3d),
                            "-c",
                            "import sys; from pathlib import Path; from metrics.evaluate import write_final_metrics; write_final_metrics(Path(sys.argv[1]))",
                            str(mdir),
                        ],
                        env={
                            **os.environ,
                            "PYTHONPATH": str(repo3d),
                            "V2C_MODELS": ocfg["models"],
                            "V2C_DINOV2_LARGE": ocfg["dinov2_large"],
                            "V2C_DINOV3_LARGE": ocfg["dinov3_large"],
                        },
                        check=True,
                    )
        subprocess.run(
            [
                sys.executable,
                str(bench_root / "scripts/collect.py"),
                "--runs",
                str(runs_spec),
                "--scores",
                str(run_dir / "official_scores"),
                "--output",
                str(run_dir / "reports"),
            ],
            check=True,
        )

    per_bench_native: dict[str, Any] = {}
    all_statuses: Counter[str] = Counter()
    for bench in [
        "3dharnessbench",
        "cc_hard",
        "vfig",
        "animweb_bench_official",
        "code2video_compass_v2v",
        "drawai_bench",
    ]:
        rows = [r for r in cohort if r["benchmark"] == bench]
        statuses: Counter[str] = Counter()
        d2_vals, d3_vals, mix_vals = [], [], []
        calls_vals, tok_vals = [], []
        for r in rows:
            p = run_dir / "results/samples" / r["sample_id"] / "result.json"
            if not p.is_file():
                statuses["missing_receipt"] += 1
                all_statuses["missing_receipt"] += 1
                continue
            rec = json.loads(p.read_text())
            st = rec["score"]["status"]
            statuses[st] += 1
            all_statuses[st] += 1
            if st == "scored":
                if finite(rec["score"].get("dino")):
                    d2_vals.append(rec["score"]["dino"])
                if finite(rec["score"].get("dinov3")):
                    d3_vals.append(rec["score"]["dinov3"])
                if finite(rec["score"].get("mixed_dino_50_50")):
                    mix_vals.append(rec["score"]["mixed_dino_50_50"])
            ep = rec.get("episode") or {}
            if finite(ep.get("model_calls")):
                calls_vals.append(ep["model_calls"])
            if finite(ep.get("output_tokens")):
                tok_vals.append(ep["output_tokens"])
        avail = sum(bool(r["input_available"]) for r in rows)
        per_bench_native[bench] = {
            "total": len(rows),
            "available": avail,
            "scored": statuses["scored"],
            "not_submitted": statuses["not_submitted"],
            "missing_input": statuses["missing_input"],
            "infrastructure_error": statuses["infrastructure_error"],
            "missing_receipt": statuses["missing_receipt"],
            "dinov2_valid_mean": mean_or_none(d2_vals),
            "dinov3_valid_mean": mean_or_none(d3_vals),
            "mixed50_valid_mean": mean_or_none(mix_vals),
            "dinov2_zero_fail_mean": (sum(d2_vals) / avail) if avail else None,
            "avg_model_calls": mean_or_none(calls_vals),
            "avg_output_tokens": mean_or_none(tok_vals),
        }

    official_rows = {}
    prog_path = run_dir / "reports/progress.json"
    if prog_path.is_file():
        for r in json.loads(prog_path.read_text()).get("rows", []):
            official_rows[r["benchmark"]] = r

    drawai_rules = None
    drawai_summary_path = run_dir / "official_drawai_rules/summary.json"
    if drawai_summary_path.is_file():
        drawai_rules = json.loads(drawai_summary_path.read_text())

    out = {
        "mode": mode_spec["name"],
        "model_id": model_id,
        "context_tokens": mode_spec["context_tokens"],
        "reasoning_effort": mode_spec["reasoning_effort"],
        "thinking_budget_tokens": mode_spec["thinking_budget_tokens"],
        "max_turn_tokens": mode_spec["max_turn_tokens"],
        "statuses": dict(all_statuses),
        "native_by_benchmark": per_bench_native,
        "official_by_benchmark": official_rows,
        "drawai_rules": drawai_rules,
    }
    (run_dir / "native_final_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()

    root = args.campaign.resolve()
    plan = json.loads((root / "plan.json").read_text())
    bench_root = root / "source/RL/research/vision2code_bench"

    summaries = [summarize_mode(m, bench_root) for m in plan["modes"]]
    payload = {
        "updated_utc": datetime.now(UTC).isoformat(),
        "campaign": str(root),
        "harness_version": "vision2code_harness_v1",
        "checkpoint_step": plan["checkpoint_step"],
        "model_weights": plan["model_weights"],
        "gdn_export_root": plan["gdn_export_root"],
        "modes": summaries,
    }
    (root / "campaign_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({m["mode"]: m["statuses"] for m in summaries}, indent=2))


if __name__ == "__main__":
    main()
