"""Read-only source aggregation; never turn absent metrics into zeros or final scores."""

import argparse
import json
import math
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from io_retry import read_json
from recovery_receipts import resolve_receipt


def average(values):
    values = [
        v
        for v in values
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    ]
    return sum(values) / len(values) if values else None


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect(runs, root):
    result = []
    for run in runs:
        cohort = read_json(Path(run["run"]) / "cohort.json")
        for bench in sorted({r["benchmark"] for r in cohort}):
            rows = [r for r in cohort if r["benchmark"] == bench]
            expected = {r["sample_id"] for r in rows}
            receipts = []
            for row in rows:
                path = (
                    Path(run["run"])
                    / "results/samples"
                    / row["sample_id"]
                    / "result.json"
                )
                if path.exists():
                    receipts.append(read_json(resolve_receipt(path)[0]))
            item = {
                "model": run["mode"],
                "benchmark": bench,
                "total": len(rows),
                "available": sum(r["input_available"] for r in rows),
                "processed": len(receipts),
                "submitted": sum(
                    bool(r.get("episode", {}).get("submitted_ref")) for r in receipts
                ),
                "statuses": dict(Counter(r["score"]["status"] for r in receipts)),
                "metrics": {},
                "sources": [],
                "coverage": {},
                "errors": [],
            }
            item["auxiliary_dino"] = average(
                [
                    r["score"].get("dino")
                    for r in receipts
                    if r.get("episode", {}).get("submitted_ref")
                ]
            )
            item['generation_infrastructure_errors'] = [
                {'sample_id': r['sample_id'], 'diagnostics': r['score'].get('diagnostics', [])}
                for r in receipts if r['score']['status'] == 'infrastructure_error'
            ]
            if bench in ("cc_hard", "vfig"):
                files = sorted(
                    p
                    for p in root.glob(bench + "_shards/*/per_sample.jsonl")
                    if p.parent.name.isdigit()
                )
                scores = [r for path in files for r in load_rows(path)]
                ids = [r["sample_id"] for r in scores]
                assert len(ids) == len(set(ids)) and set(ids) <= expected
                item["coverage"]["official_rows"] = len(scores)
                if set(ids) == expected and all(
                    (p.parent / "summary.json").exists() for p in files
                ):
                    keys = (
                        (
                            "tree_bleu",
                            "tree_rouge",
                            "clip",
                            "mae",
                            "visual_score",
                            "block",
                            "text",
                            "position",
                            "color",
                            "visual_clip",
                        )
                        if bench == "cc_hard"
                        else (
                            "ssim",
                            "lpips",
                            "dino",
                            "clip",
                            "siglip",
                            "visualsim",
                            "clean",
                        )
                    )
                    for split in (
                        ["all"] if bench == "cc_hard" else ["all", "ID", "OOD"]
                    ):
                        valid = [
                            r
                            for r in scores
                            if r["status"] == "scored"
                            and (split == "all" or r["split"] == split)
                        ]
                        for key in keys:
                            label = key if bench == "cc_hard" else split + "/" + key
                            item["metrics"][label] = average(
                                [r.get(key) for r in valid]
                            )
                            item["coverage"][label] = sum(
                                r.get(key) is not None for r in valid
                            )
                    item["errors"] = [
                        r for r in scores if r["status"] == "scorer_error"
                    ]
                    item["sources"] = list(map(str, files))
            elif bench == "3dharnessbench":
                files = list(
                    (root / bench).glob(
                        "Single-view/w_texture/*/_metrics/final_metrics.json"
                    )
                )
                assert len(files) <= 1, (
                    "Multiple agent directories: specify one experiment output"
                )
                if files:
                    path = files[0]
                    item["metrics"] = read_json(path)
                    item["sources"] = [str(path)]
                    item["coverage"] = {
                        p.stem: read_json(p).get("n_instances")
                        for p in path.parent.glob("*.json")
                        if isinstance(read_json(p), dict)
                    }
            else:
                shards = sorted(
                    p for p in root.glob("video_shards/*") if p.name.isdigit()
                )
                indices = [
                    r
                    for s in shards
                    if (s / "index.json").exists()
                    for r in read_json(s / "index.json")
                    if r["benchmark"] == bench
                ]
                ids = [r["sample_id"] for r in indices]
                assert len(ids) == len(set(ids)) and set(ids) <= expected
                item["coverage"]["exported"] = len(ids)
                if set(ids) == expected:
                    if bench == "animweb_bench_official":
                        values = []
                        for s in shards:
                            for path in (s / "animweb").glob(
                                "*/"
                                + run["mode"]
                                + "/keyframe_alignment/static_appearance_scores.json"
                            ):
                                motion = (
                                    path.parent.parent
                                    / "animation_segments/animation_scores.json"
                                )
                                if not motion.exists():
                                    continue
                                v = {"id": path.parent.parent.parent.name}
                                for prefix, source, keys in [
                                    (
                                        "static",
                                        path,
                                        (
                                            "structure_score",
                                            "text_score",
                                            "color_score",
                                            "clip_score",
                                        ),
                                    ),
                                    (
                                        "animation",
                                        motion,
                                        (
                                            "position_score",
                                            "size_score",
                                            "velocity_score",
                                            "clip_score",
                                        ),
                                    ),
                                ]:
                                    summary = read_json(source)["summary"]
                                    v.update(
                                        {prefix + "/" + k: summary[k] for k in keys}
                                    )
                                    item["sources"].append(str(source))
                                values.append(v)
                            coverage = s / "animweb/coverage_0.json"
                            if coverage.exists():
                                item["errors"] += [
                                    r
                                    for r in read_json(coverage)
                                    if r["status"] in ("scorer_error", "render_error")
                                ]
                        assert len(values) == len({r["id"] for r in values})
                        for key in sorted({k for r in values for k in r if k != "id"}):
                            item["metrics"][key] = average([r[key] for r in values])
                            item["coverage"][key] = len(values)
                    else:
                        from empty_compass_domain import verify as verify_empty_compass_domain
                        metric_shards = [s for s in shards if not verify_empty_compass_domain(s)]
                        specs = {
                            "02": ("TQ", ("technical_quality_0_1",)),
                            "03": ("AQ", ("aesthetic_v25", "mean")),
                            "04": ("MS", ("motion_smoothness",)),
                            "05": ("L_TVA", ("viclip_sw_tvalign_local",)),
                            "06": ("G_TVA", ("qwen_vl_embedding_global",)),
                            "08": ("SA", ("subsequence_dtw", "similarity_mean")),
                            "09": ("AF", ("appearance_fidelity",)),
                            "10": ("MF", ("tracklet_chamfer_similarity",)),
                        }
                        attempts = [
                            read_json(s / "compass_metrics/01.json")
                            for s in metric_shards
                            if (s / "compass_metrics/01.json").exists()
                        ]
                        if len(attempts) == len(metric_shards):
                            attempted = sum(
                                r["attempted_tasks"]
                                for x in attempts
                                for r in x["results"]
                            )
                            executed = sum(
                                r["executed_tasks"]
                                for x in attempts
                                for r in x["results"]
                            )
                            excluded = [r['sample_id'] for r in indices
                                        if r['input_available'] and r['status'] == 'infrastructure_error']
                            assert attempted + len(excluded) == item["available"]
                            item['coverage']['infrastructure_excluded_ids'] = excluded
                            item['coverage']['metric_domain_available'] = attempted
                            item["metrics"]["ES"] = (
                                executed / attempted if attempted else None
                            )
                            item["coverage"]["rendered"] = executed
                            item["metrics"]["TC"] = average(
                                [
                                    r.get("output_tokens")
                                    for r in indices
                                    if r["input_available"] and r['status'] != 'infrastructure_error'
                                ]
                            )
                        for metric, (label, keys) in specs.items():
                            files = [
                                s / "compass_metrics" / (metric + ".json")
                                for s in metric_shards
                            ]
                            if not all(p.exists() for p in files):
                                continue
                            payloads = [read_json(p) for p in files]
                            entries = [r for x in payloads for r in x["results"]]
                            assert len(entries) == len(
                                {r["sample_id"] for r in entries}
                            )
                            values = []
                            for r in entries:
                                value = r
                                for k in keys:
                                    value = value[k]
                                values.append(value)
                            item["metrics"][label] = average(values)
                            item["coverage"][label] = len(values)
                            item["sources"] += list(map(str, files))
                            item["errors"] += [
                                {"metric": label, "error": e}
                                for x in payloads
                                for e in x.get("errors", [])
                            ]
            result.append(item)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = collect(read_json(a.runs), a.scores)
    a.output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PROGRESS_REQUIRES_FINAL_COVERAGE_AND_ERROR_AUDIT",
        "updated_utc": datetime.now(UTC).isoformat(),
        "rows": rows,
    }
    (a.output / "progress.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    lines = [
        "# Vision2Code evaluation progress",
        "",
        "正式成绩须完成覆盖和错误审计；下表不将缺失指标记0。",
        "",
        "| 模型 | 评测集 | 记录 | 输入可用 | 已处理 | 显式提交 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                str(r[k])
                for k in (
                    "model",
                    "benchmark",
                    "total",
                    "available",
                    "processed",
                    "submitted",
                )
            )
            + " |"
        )
    for r in rows:
        values = {k: v for k, v in r["metrics"].items() if isinstance(v, (int, float))}
        if not values:
            continue
        lines += [
            "",
            f"## {r['benchmark']}",
            "",
            "| 模型 | 统计口径 | " + " | ".join(values) + " |",
            "|---|---|" + "---:|" * len(values),
            "| "
            + r["model"]
            + " | 官方逐样本聚合；覆盖见JSON；未完成错误审计 | "
            + " | ".join(f"{v:.6f}" for v in values.values())
            + " |",
        ]
    (a.output / "progress.md").write_text("\n".join(lines) + "\n")
    print([(r["benchmark"], r["processed"], r["submitted"]) for r in rows])


if __name__ == "__main__":
    main()
