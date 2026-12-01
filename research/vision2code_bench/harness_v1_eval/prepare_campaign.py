# SPDX-License-Identifier: Apache-2.0
"""Prepare a unified 256-GPU Vision2Code Harness v1 6-benchmark campaign (medium + xhigh @ 160k)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_base_harness_config(paths: dict[str, Any], context_tokens: int) -> dict[str, Any]:
    return {
        "harness_version": "vision2code_harness_v1",
        "agent": "codex",
        "max_model_calls": 100,
        "max_tool_calls": 100,
        "max_renders": 6,
        "max_output_tokens": context_tokens,
        "max_turn_tokens": 16384,
        "context_tokens": context_tokens,
        "wall_seconds": None,
        "context_tokenizer": paths["context_tokenizer"],
        "temperature": 0.6,
        "top_p": 0.95,
        "thinking": False,
        "model_family": "qwen",
        "qwen_reasoning_effort": None,
        "deepseek_reasoning_effort": 25,
        "thinking_budget_tokens": 4096,
        "context_budget_source": "vllm",
        "max_unsubmitted_prose_corrections": 0,
        "first_render_warning_context_tokens": 65536,
        "video_frames": 8,
        "video_fps": 2.0,
        "video_max_frames": 128,
        "video_max_side": 512,
        "video_input_max_edge": 768,
        "video_initial_attachment": "scoring_frames",
        "video_frame_labels": True,
        "video_instruction_delivery": "read_only",
        "video_detailed_comparison": True,
        "shell_base": paths["shell_base"],
        "runtime_profiles": {
            "html": {
                "task_types": ["html"],
                "base": paths["render_base"],
                "memory_bytes": 3221225472,
                "cpu_seconds": 240,
            },
            "video_html": {
                "task_types": ["html"],
                "base": paths["render_base"],
                "memory_bytes": 3221225472,
                "cpu_seconds": 240,
                "temporal": {
                    "max_frames_per_render": 128,
                    "independent_frames": True,
                    "software_canvas": True,
                    "validate_webgl_uniforms": True,
                },
            },
            "svg": {
                "task_types": ["svg"],
                "base": paths["render_base"],
                "memory_bytes": 3221225472,
                "cpu_seconds": 240,
            },
            "video_svg": {
                "task_types": ["svg"],
                "base": paths["render_base"],
                "memory_bytes": 3221225472,
                "cpu_seconds": 240,
                "temporal": {
                    "max_frames_per_render": 128,
                    "independent_frames": True,
                    "software_canvas": True,
                },
            },
            "threejs": {
                "task_types": ["threejs"],
                "base": paths["render_base"],
                "memory_bytes": 3221225472,
                "cpu_seconds": 240,
            },
            "video_threejs": {
                "task_types": ["threejs"],
                "base": paths["render_base"],
                "memory_bytes": 3221225472,
                "cpu_seconds": 240,
                "temporal": {
                    "max_frames_per_render": 128,
                    "independent_frames": True,
                    "software_canvas": True,
                    "validate_webgl_uniforms": True,
                },
            },
            "blender": {
                "config": {
                    "build_hash": "a3db93c5b259",
                    "cpu_seconds": 240,
                    "jail": paths["blender_jail"],
                    "memory_mb": 8192,
                    "min_faces": 1,
                    "require_checks": False,
                    "resolution": 512,
                    "samples": 8,
                    "threads": 2,
                    "timeout_seconds": 300,
                    "version": "5.0.1",
                    "workers": 4,
                    "auxiliary_views": False,
                    "background": "white",
                },
                "contract": "blender_5_0_1",
                "task_types": ["blender"],
            },
            "pythoncode": {
                "task_types": ["chart"],
                "dialect": "python",
                "base": paths["pythoncode_base"],
                "render_base": paths["render_base"],
                "memory_bytes": 2147483648,
                "options": {"seed": 42, "dpi": 150},
            },
        },
        "task_profiles": {
            "html": "html",
            "video_html": "video_html",
            "svg": "svg",
            "video_svg": "video_svg",
            "threejs": "threejs",
            "video_threejs": "video_threejs",
            "blender": "blender",
            "video_blender": "blender",
            "chart": "pythoncode",
            "video_chart": "pythoncode",
        },
        "threejs_asset": paths["threejs_asset"],
        "use_geometry_helpers": True,
        "candidate_visual_review": False,
        "efficiency": {
            "enabled": True,
            "history_rounds": 6,
            "visual_rounds": 1,
            "source_snapshot_chars": 65536,
            "draft_after_calls": 8,
            "truncation_retry_tokens": 8192,
            "readonly_streak": 4,
            "completion_warning_calls": 4,
            "completion_warning_output_tokens": 8192,
            "submission_reserve_tokens": 2048,
            "submission_trigger_context_tokens": 6144,
            "externalize_trace_images": True,
            "render_comparison": True,
            "compact_tool_feedback": True,
            "feedback_diagnostic_limit": 5,
        },
        "closeout_context_tokens": None,
        "closeout_feedback_tokens": 16384,
        "closeout_max_turn_tokens": 16384,
    }


def freeze_rl_source(src_rl: Path, dst_rl: Path) -> dict[str, Any]:
    if dst_rl.exists():
        raise FileExistsError(dst_rl)
    for rel in [
        "nemo_rl",
        "nemo_rl_runtime",
        "research/vision2code_agentic_rl/src",
        "research/vision2code_agentic_rl/configs",
        "research/vision2code_agentic_rl/scripts",
        "research/vision2code_bench",
    ]:
        shutil.copytree(
            src_rl / rel,
            dst_rl / rel,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
    for rel in ["pyproject.toml", "uv.lock", "LICENSE", "README.md"]:
        if (src_rl / rel).is_file():
            shutil.copy2(src_rl / rel, dst_rl / rel)
    deps = dst_rl / "3rdparty"
    deps.mkdir(parents=True, exist_ok=True)
    location = os.environ.get("V2C_RL_DEPENDENCIES") or os.environ.get("SVG_RL_DEPENDENCIES")
    dependency_root = Path(location or src_rl / "3rdparty").resolve()
    for name in ["Gym-workspace", "Megatron-Bridge-workspace", "Automodel-workspace"]:
        workspace = dependency_root / name
        if workspace.exists():
            (deps / name).symlink_to(workspace, target_is_directory=True)
    files = {
        str(p.relative_to(dst_rl)): sha256_file(p)
        for p in sorted(dst_rl.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }
    return {"source": str(dst_rl), "file_count": len(files), "files": files}


def materialize_inputs_archive(cohort: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    """Hardlink all 1555 available GT inputs into <out_root>/inputs/ and write inputs.jsonl."""
    inputs_dir = out_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    linked = 0
    for row in cohort:
        src = Path(row["input_path"])
        entry: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "benchmark": row["benchmark"],
            "original_id": row["original_id"],
            "modality": row["modality"],
            "output": row["output"],
            "input_available": bool(row["input_available"]),
            "source_path": str(src),
            "archived_path": None,
            "sha256": row.get("input_sha256"),
        }
        if row["input_available"]:
            assert src.is_file(), f"Missing expected GT input: {src}"
            dest = inputs_dir / row["benchmark"] / f"{row['original_id']}{src.suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copy2(src, dest)
            entry["archived_path"] = str(dest)
            linked += 1
        records.append(entry)
    (out_root / "inputs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    )
    return {"total": len(records), "available_linked": linked, "missing": len(records) - linked}


def lpt_sort_key(mode_name: str, row: dict[str, Any]) -> tuple[int, int, str]:
    """Longest-Processing-Time-First (LPT) ordering so zero GPUs idle at the tail."""
    is_xhigh = 0 if "xhigh" in mode_name else 1
    bench = row["benchmark"]
    bench_tier = {
        "code2video_compass_v2v": 0,
        "animweb_bench_official": 1,
        "3dharnessbench": 2,
        "cc_hard": 3,
        "drawai_bench": 4,
        "vfig": 5,
    }.get(bench, 3)
    size_bytes = 0
    if row["input_available"]:
        try:
            size_bytes = Path(row["input_path"]).stat().st_size
        except OSError:
            size_bytes = 0
    # Group heavy video + 3D across xhigh then medium BEFORE fast SVG/HTML tasks
    if bench_tier <= 2:
        global_tier = bench_tier * 2 + is_xhigh
    elif bench_tier <= 4:
        global_tier = 6 + (bench_tier - 3) * 2 + is_xhigh
    else:
        global_tier = 10 + is_xhigh
    return (global_tier, -size_bytes, row["sample_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--model-weights", type=Path, required=True)
    parser.add_argument("--gdn-export-root", help="Directory containing the native GDN delta and export receipt")
    parser.add_argument("--paths", type=Path, required=True, help="Runtime paths JSON (see paths.example.json)")
    parser.add_argument("--official-config", type=Path, required=True, help="Official scorer configuration JSON")
    parser.add_argument("--runtime-reuse", type=Path, help="Optional runtime reuse mapping")
    parser.add_argument("--cc-asset-cache", type=Path, help="Optional CC-HARD asset cache manifest")
    parser.add_argument("--checkpoint-step", type=int, default=60)
    parser.add_argument("--context-tokens", type=int, default=163840)
    parser.add_argument("--modes", nargs="+", choices=["none", "medium", "xhigh"], default=["medium", "xhigh"])
    parser.add_argument("--medium-thinking-budget", type=int, default=4096)
    parser.add_argument("--xhigh-thinking-budget", type=int, default=8192)
    parser.add_argument("--nodes", type=int, default=32)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--max-num-seqs", type=int, default=24)
    parser.add_argument("--actor-concurrency", type=int, default=64)
    parser.add_argument("--render-concurrency", type=int, default=24)
    parser.add_argument("--sofy-job", default=None)
    args = parser.parse_args()

    paths = json.loads(args.paths.read_text())
    template = json.loads(Path(__file__).with_name("paths.example.json").read_text())
    for key, example in template.items():
        if key not in paths:
            parser.error(f"--paths: missing required entry {key}")
        value = paths[key]
        entries = value if isinstance(example, list) else [value]
        if not isinstance(entries, list) or any(not isinstance(v, str) or not Path(v).is_absolute() for v in entries):
            parser.error(f"--paths: {key} requires absolute paths on the evaluation nodes")

    cohort = json.loads(args.cohort.read_text())
    if len(cohort) != 1723:
        parser.error(f"Expected 1723 cohort samples, got {len(cohort)}")
    compass = [row for row in cohort if row["benchmark"] == "code2video_compass_v2v"]
    if any(not isinstance(row["input_available"], bool) for row in cohort):
        parser.error("Each input_available flag must be a JSON boolean")
    available_count = sum(row["input_available"] for row in cohort)
    if len(compass) != 693 or sum(row["input_available"] for row in compass) != 525:
        parser.error("The fixed Code2Video-Compass V2V cohort requires 525 available inputs among 693 records")
    if available_count != 1555:
        parser.error(f"Expected 1555 available inputs across the six benchmarks, got {available_count}")

    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=False)

    rl_repo = Path(__file__).resolve().parents[3]
    source_manifest = freeze_rl_source(rl_repo, out_root / "source/RL")
    write_json(out_root / "source_manifest.json", source_manifest)

    write_json(out_root / "cohort.json", cohort)
    inputs_summary = materialize_inputs_archive(cohort, out_root)

    frozen_rl = out_root / "source/RL"
    system_prompt = frozen_rl / "research/vision2code_agentic_rl/configs/harness/system_prompt.j2"
    dino_preprocessor = (
        frozen_rl / "research/vision2code_agentic_rl/configs/rewards/dino_preprocessor_448.json"
    )

    server_cfg = {
        "model_weights": str(args.model_weights.resolve()),
        "served_model_name": "Qwen3.5-27B",
        "gdn_export_root": str(Path(args.gdn_export_root).resolve()) if args.gdn_export_root else None,
        "checkpoint_step": args.checkpoint_step,
        "context_tokens": args.context_tokens,
        "expected_nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "inference_replicas_per_node": 2,
        "max_num_seqs_per_replica": args.max_num_seqs,
        "max_num_batched_tokens": 8192,
        "gpu_memory_utilization": 0.80,
        "mtp_steps": 3,
        "seed": 20261116,
        "ffmpeg_bin": paths["ffmpeg_bin"],
        "dino_model": paths["dino_model"],
        "dinov3_model": paths["dinov3_model"],
        "dino_preprocessor": str(dino_preprocessor),
        "scoring_python": paths["scoring_python"],
        "scoring_library_paths": paths["scoring_library_paths"],
        "agent_runtime": paths["agent_runtime"],
        "cairo_root": paths["cairo_root"],
        "vllm_python": paths["vllm_python"],
        "vllm_learner_packages": paths["vllm_learner_packages"],
        "vllm_library_paths": paths["vllm_library_paths"],
        "actor_concurrency_per_node": args.actor_concurrency,
        "render_concurrency_per_node": args.render_concurrency,
        "model_concurrency_per_endpoint": args.max_num_seqs,
        "system_prompt": str(system_prompt),
    }
    write_json(out_root / "server_config.json", server_cfg)

    if args.runtime_reuse is not None:
        shutil.copy2(args.runtime_reuse, out_root / "runtime_reuse.json")
    else:
        write_json(out_root / "runtime_reuse.json", {})

    # Benchmark settings resolve relative entries against the benchmark source directory.
    bench_root = Path(__file__).resolve().parents[1]
    official_cfg = json.loads(args.official_config.read_text())
    for key in (
        "data_root", "runtime_root", "models", "repos", "agent_runtime", "ffmpeg", "blender",
        "dinov2_large", "dinov3_large", "cuda_compat", "torch_libraries", "cairo", "cc_asset_cache",
    ):
        if official_cfg.get(key):
            official_cfg[key] = str(bench_root / official_cfg[key])
    official_cfg["nemo_rl"] = str(frozen_rl)
    if args.cc_asset_cache is not None:
        official_cfg["cc_asset_cache"] = str(args.cc_asset_cache.resolve())
    write_json(out_root / "official_config.json", official_cfg)

    mode_runs: list[dict[str, Any]] = []
    queue_items: list[dict[str, Any]] = []

    for mode in args.modes:
        run_name = f"{mode}_160k" if args.context_tokens == 163840 else f"{mode}_{args.context_tokens // 1024}k"
        run_dir = out_root / run_name
        (run_dir / "configs").mkdir(parents=True, exist_ok=True)
        (run_dir / "source").mkdir(parents=True, exist_ok=True)
        (run_dir / "source/RL").symlink_to(frozen_rl, target_is_directory=True)
        write_json(run_dir / "cohort.json", cohort)

        harness = build_base_harness_config(paths, args.context_tokens)
        if mode == "none":
            harness.update(
                thinking=False,
                qwen_reasoning_effort=None,
                thinking_budget_tokens=4096,
                max_turn_tokens=16384,
            )
            budget = None
        elif mode == "medium":
            harness.update(
                thinking=True,
                qwen_reasoning_effort="medium",
                thinking_budget_tokens=args.medium_thinking_budget,
                max_turn_tokens=16384,
            )
            budget = args.medium_thinking_budget
        elif mode == "xhigh":
            harness.update(
                thinking=True,
                qwen_reasoning_effort="xhigh",
                thinking_budget_tokens=args.xhigh_thinking_budget,
                max_turn_tokens=24576,
            )
            budget = args.xhigh_thinking_budget

        write_json(run_dir / "harness.json", harness)
        write_json(run_dir / "configs/bench_harness.json", harness)
        write_json(
            run_dir / "evaluation_identity.json",
            {
                "name": run_name,
                "model_id": f"qwen27b_rl{args.checkpoint_step}_{run_name}",
                "harness": "vision2code_harness_v1",
                "context_tokens": args.context_tokens,
                "thinking": mode,
                "thinking_budget_tokens": budget,
                "max_turn_tokens": harness["max_turn_tokens"],
                "source_policy_step": args.checkpoint_step,
                "max_tool_calls": 100,
                "max_model_calls": 100,
                "max_render_calls": 6,
                "explicit_finish_required": True,
                "auto_submit": False,
            },
        )

        # Immediately record missing_input receipts so no worker slots are wasted
        samples_dir = run_dir / "results/samples"
        for row in cohort:
            if not row["input_available"]:
                sdir = samples_dir / row["sample_id"]
                sdir.mkdir(parents=True, exist_ok=True)
                write_json(
                    sdir / "result.json",
                    {
                        **row,
                        "score": {
                            "status": "missing_input",
                            "dino": None,
                            "reward": 0.0,
                            "execution_success": False,
                        },
                    },
                )
            else:
                queue_items.append(
                    {
                        "mode": mode,
                        "run_name": run_name,
                        "run_dir": str(run_dir),
                        "sample_id": row["sample_id"],
                        "benchmark": row["benchmark"],
                        "_sort_key": lpt_sort_key(run_name, row),
                    }
                )

        mode_runs.append(
            {
                "mode": mode,
                "name": run_name,
                "model_id": f"qwen27b_rl{args.checkpoint_step}_{run_name}",
                "run_dir": str(run_dir),
                "context_tokens": args.context_tokens,
                "thinking": mode != "none",
                "reasoning_effort": None if mode == "none" else mode,
                "thinking_budget_tokens": budget,
                "max_turn_tokens": harness["max_turn_tokens"],
            }
        )

    queue_items.sort(key=lambda x: tuple(x["_sort_key"]))
    for item in queue_items:
        item.pop("_sort_key", None)
    write_json(out_root / "unified_queue_lpt.json", queue_items)

    plan = {
        "root": str(out_root),
        "harness_version": "vision2code_harness_v1",
        "sofy_job": args.sofy_job,
        "nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "total_gpus": args.nodes * args.gpus_per_node,
        "inference_replicas_total": args.nodes * 2,
        "max_num_seqs_per_replica": args.max_num_seqs,
        "actor_concurrency_total": args.nodes * args.actor_concurrency,
        "render_concurrency_total": args.nodes * args.render_concurrency,
        "checkpoint_step": args.checkpoint_step,
        "model_weights": str(args.model_weights.resolve()),
        "gdn_export_root": str(Path(args.gdn_export_root).resolve()) if args.gdn_export_root else None,
        "cohort_records": len(cohort),
        "available_inputs": available_count,
        "missing_inputs": len(cohort) - available_count,
        "benchmarks": dict(Counter(r["benchmark"] for r in cohort)),
        "inputs_archive": inputs_summary,
        "modes": mode_runs,
        "unified_active_queue_items": len(queue_items),
        "seed": 20261116,
    }
    write_json(out_root / "plan.json", plan)
    print(json.dumps({"prepared": str(out_root), "queue_items": len(queue_items), "modes": [m["name"] for m in mode_runs]}, indent=2))


if __name__ == "__main__":
    main()
