"""Prepare a fresh six-set campaign for the two complete-trace SFT exports.

This freezes configurations and source only. The launch gate requires every
selected training run to pass its native optimizer/MTP audits.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from launch_fulltrace_evaluation import verify_inference_qualification


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def restore_qualified_renderer(source, manifest, qualified):
    """Carry the measured Blender recovery forward into the new frozen source."""
    parent = read(qualified / 'source_manifest.json')
    qualification = parent['renderer_recovery_qualification']
    receipt = Path(qualification['path'])
    if digest(receipt) != qualification['sha256']:
        raise ValueError('Renderer qualification receipt changed')
    report = read(receipt)
    if not report['passed']:
        raise ValueError('Renderer recovery has not passed qualification')
    prefix = 'research/svg_agentic_rl/src/svg_agentic_rl/harness/vision2code_harness_v1/vendor/vision2code/_vendor/blender/'
    expected_changes = {prefix + name for name in report['changed_files']}
    if set(parent['renderer_recovery_changes']) != expected_changes:
        raise ValueError('Renderer changes differ from the measured recovery')
    for name, expected in report['sources']['candidate'].items():
        relative = prefix + name
        if parent['files'][relative] != expected or digest(qualified / 'RL' / relative) != expected:
            raise ValueError('Qualified renderer source changed: ' + name)
        if digest(source / relative) not in {expected, report['sources']['baseline'][name]}:
            raise ValueError('Unexpected renderer baseline: ' + name)
    for relative in expected_changes:
        shutil.copy2(qualified / 'RL' / relative, source / relative)
        manifest['files'][relative] = digest(source / relative)
    manifest.update(renderer_recovery_changes=sorted(expected_changes),
                    renderer_recovery_qualification=qualification,
                    renderer_recovery_parent_manifest=str(qualified / 'source_manifest.json'))


def freeze_source(previous, destination, rl_repo, revision="HEAD", renderer_source=None):
    revision = subprocess.check_output(
        ["git", "rev-parse", revision + "^{commit}"], cwd=rl_repo, text=True
    ).strip()
    manifest = read(previous / "source_manifest.json")
    for name, expected in manifest["files"].items():
        if digest(previous / "RL" / name) != expected:
            raise ValueError("Qualified evaluation source changed: " + name)
    shutil.copytree(
        previous / "RL",
        destination / "RL",
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    source = destination / "RL"
    agent = (
        source
        / "research/svg_agentic_rl/src/svg_agentic_rl/harness/vision2code_harness_v2/agent.py"
    )
    text = agent.read_text()
    if text.count("parallel_tool_calls=False,") != 1:
        raise ValueError("Unexpected qualified Qwen request policy")
    agent.write_text(
        text.replace(
            "parallel_tool_calls=False,",
            'parallel_tool_calls=c.model_family == "qwen",',
        )
    )
    v3_relative = "research/svg_agentic_rl/src/svg_agentic_rl/harness/vision2code_harness_v3/agent.py"
    prior_v3_sha256 = digest(source / v3_relative)
    overlays = [
        'harness/common/server_context.py',
        'harness/common/completion_http.py',
        'harness/vision2code_harness_v2/agent.py',
        'harness/vision2code_harness_v3/agent.py',
        'harness/vision2code_harness_v3/config.py',
        'evaluation/vision2code_harness_v2.py',
        'evaluation/trajectory_queue.py',
        'evaluation/vision2code_campaign.py',
    ]
    overlay_hashes = {}
    for relative in overlays:
        name = 'research/svg_agentic_rl/src/svg_agentic_rl/' + relative
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(
            ["git", "show", revision + ":" + name], cwd=rl_repo
        ))
        overlay_hashes[name] = digest(target)
        manifest['files'][name] = overlay_hashes[name]
    if "self.pending_reasoning" not in (source / v3_relative).read_text():
        raise ValueError(
            "Qwen reasoning preservation must be qualified before preparation"
        )
    manifest.update(
        source=str(source),
        parent_manifest=str(previous / "source_manifest.json"),
        parent_manifest_sha256=digest(previous / "source_manifest.json"),
        protocol_change="Retain all Qwen-generated native tool calls and separate reasoning; execute tools in order",
        runtime_overlays=overlay_hashes,
        reasoning_overlay=dict(
            path=v3_relative,
            qualified_parent_sha256=prior_v3_sha256,
            overlay_source=str(rl_repo / v3_relative),
            overlay_source_revision=revision,
            sha256=digest(source / v3_relative),
        ),
        overlay_rl_commit=revision,
    )
    if renderer_source is not None:
        restore_qualified_renderer(source, manifest, renderer_source)
    manifest["files"] = {name: digest(source / name) for name in manifest["files"]}
    write(destination / "source_manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--previous-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rl-repo", type=Path, required=True)
    parser.add_argument("--rl-revision", default="HEAD")
    parser.add_argument("--renderer-source", type=Path, help="Previously qualified frozen source directory")
    parser.add_argument(
        "--mode", choices=["both", "no_think", "think_medium"], default="both"
    )
    parser.add_argument("--nodes-per-model", type=int, default=8)
    parser.add_argument('--context-budget-source', choices=['local_bound', 'vllm'], default='local_bound')
    parser.add_argument('--max-num-seqs', type=int, choices=[8, 12, 16, 32], default=8)
    parser.add_argument('--trajectory-concurrency-per-node', type=int, default=64)
    parser.add_argument('--model-concurrency-per-endpoint', type=int)
    parser.add_argument('--call-budget', type=int)
    parser.add_argument('--inference-qualification', type=Path)
    parser.add_argument('--inference-qualification-256', type=Path)
    parser.add_argument('--checkpoint-step', type=int, default=194)
    parser.add_argument('--temperature', type=float, help='Override the inherited sampling temperature')
    parser.add_argument('--thinking-budget', type=int, default=4096,
                        help='Enforce the per-turn Qwen thinking token budget (medium baseline: 4096)')
    parser.add_argument('--external-drawai', action='store_true', help='Wait for the official DrawAI scorer on a compatible external host')
    args = parser.parse_args()
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error('Temperature must be between zero and two')
    if args.thinking_budget < 1:
        parser.error('Thinking budget must be positive')
    model_concurrency = (args.max_num_seqs if args.model_concurrency_per_endpoint is None
                         else args.model_concurrency_per_endpoint)
    if args.trajectory_concurrency_per_node < 1 or not 1 <= model_concurrency <= args.max_num_seqs:
        raise ValueError('Admission limits must be positive and model admission must fit the qualified serving capacity')
    previous, base, training = (
        args.previous_evaluation.resolve(),
        args.output.resolve(),
        args.training_root.resolve(),
    )
    old = read(previous / "plan.json")
    selected = [
        (model, mode, context)
        for model, mode, context in zip(
            old["models"], ["no_think", "think_medium"], [163840, 262144], strict=True
        )
        if args.mode == "both" or args.mode == mode
    ]
    if not 1 <= args.nodes_per_model <= 16 or args.nodes_per_model * len(selected) > 16:
        raise ValueError("Selected evaluation must fit the dedicated sixteen nodes")
    qualification = None
    qualifications = {}
    if args.context_budget_source == 'vllm' or args.max_num_seqs != 8:
        if args.inference_qualification is None:
            raise ValueError('Qualify actual context and batch throughput before preparing this campaign')
        for _, mode, context in selected:
            qualification_path = (
                args.inference_qualification_256
                if context == 262144 and args.inference_qualification_256 is not None
                else args.inference_qualification
            )
            qualification = verify_inference_qualification(
                qualification_path, args.max_num_seqs,
                context_tokens=context,
                thinking=mode == 'think_medium',
                reasoning_effort='medium' if mode == 'think_medium' else None,
            )
            qualifications[str(context)] = qualification
        if len(qualifications) > 1:
            qualification = None
    if args.call_budget is not None and args.call_budget < 1:
        raise ValueError('Call budget must be positive')
    training_plan = read(training / "plan.json")
    if old["sofy_job"] != training_plan["sofy_job"]:
        raise ValueError("Training and evaluation must use the dedicated allocation")
    if not read(training / "training_data_ready.json")["complete"]:
        raise ValueError("Complete-trajectory corpus is not sealed")
    trained_counts = set()
    for _, mode, _ in selected:
        config = read(training / "training" / mode / "configs/sft.json")
        corpus = read(config["fulltrace_dataset"])
        if not 1 <= args.checkpoint_step <= corpus["steps_per_epoch"]:
            raise ValueError("Requested checkpoint must fit the sealed training epoch")
        end = min(args.checkpoint_step * corpus["batch_size"], corpus["real_presentations"])
        trained_counts.add(len(set(corpus["order"][:end])))
    if len(trained_counts) != 1:
        raise ValueError("Selected models consumed different trajectory counts")
    trained_trajectories = trained_counts.pop()
    base.mkdir(parents=True, exist_ok=False)
    for name in ["source160", "source256"]:
        freeze_source(previous / name, base / name, args.rl_repo.resolve(), args.rl_revision,
                      renderer_source=args.renderer_source.resolve() if args.renderer_source else None)
        print("Frozen", name, flush=True)
    shutil.copytree(previous / "source_bench", base / "source_bench")
    shutil.copytree(previous / "configs", base / "configs")
    (base / "ops").mkdir()
    shutil.copy2(previous / "ops/score_node.py", base / "ops/score_node.py")
    shutil.copy2(
        Path(__file__).with_name("fulltrace_evaluation_controller.py"),
        base / "ops/controller.py",
    )
    shutil.copy2(
        Path(__file__).with_name("launch_fulltrace_evaluation.py"),
        base / "ops/launch_fulltrace_evaluation.py",
    )
    rows = read(previous / "cohort.json")
    changes = []
    for row in rows:
        path = Path(row["input_path"])
        available = path.is_file()
        actual = digest(path) if available else None
        if row["input_available"] and (not available or actual != row["input_sha256"]):
            raise ValueError(
                "Previously frozen benchmark input changed: " + row["sample_id"]
            )
        if not row["input_available"] and available:
            changes.append(row["sample_id"])
        row.update(input_available=available, input_sha256=actual)
    counts = dict(Counter(row["benchmark"] for row in rows))
    if counts != old["benchmarks"]:
        raise ValueError("Six-set sample IDs/counts changed")
    write(base / "cohort.json", rows)
    plan = {
        key: value
        for key, value in old.items()
        if key
        not in {
            "models",
            "state",
            "qualification256_task",
            "cohort_sha256",
            "git_commit",
        }
    }
    plan.update(
        root=str(base),
        training_root=str(training),
        training_mtp_depth=training_plan.get("mtp_prediction_depth", 3),
        models=[],
        state="PREPARED_WAITING_FOR_REQUIRED_TRAININGS",
        required_training_modes=[mode for _, mode, _ in selected],
        nodes_per_model=args.nodes_per_model,
        context_budget_source=args.context_budget_source,
        max_num_seqs=args.max_num_seqs,
        trajectory_concurrency_per_node=args.trajectory_concurrency_per_node,
        model_concurrency_per_endpoint=model_concurrency,
        inference_qualification=qualification,
        inference_qualifications=qualifications,
        call_budget_override=args.call_budget,
        template_campaign=str(previous),
        cohort_sha256=digest(base / "cohort.json"),
        available_inputs=sum(row["input_available"] for row in rows),
        newly_recovered_inputs=changes,
        checkpoint_step=args.checkpoint_step,
        training_trajectories=trained_trajectories,
        external_drawai=args.external_drawai,
        thinking_budget_tokens=args.thinking_budget,
        policy="Full native trajectories; explicit finish; all generated Qwen tool calls; six official metrics; missing inputs distinct",
        preparation_code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip(),
    )
    if args.nodes_per_model == 16:
        plan.update(score_video_nodes=12, score_video_gpus=8)
    if args.temperature is not None:
        plan['temperature'] = args.temperature
    for old_model, mode, context in selected:
        name = "nothink160" if mode == "no_think" else "medium256"
        run = base / name
        source_name = "source160" if mode == "no_think" else "source256"
        source = base / source_name / "RL"
        weights = training / "training" / mode / "sft_model/weights"
        model = dict(
            name=name,
            source=str(source),
            checkpoint=str(training / "training" / mode / f"checkpoints/step_{args.checkpoint_step}"),
            weights_format="hf",
            thinking=mode == "think_medium",
            context_tokens=context,
            weights=str(weights),
            campaign=str(run),
            model_id="qwen38_fulltrace_" + name,
            training_mode=mode,
            reasoning_effort="medium" if mode == "think_medium" else None,
            thinking_budget_tokens=args.thinking_budget if mode == "think_medium" else None,
        )
        plan["models"].append(model)
        template = Path(old_model["campaign"])
        run.mkdir()
        (run / "ops").mkdir()
        shutil.copy2(Path(__file__).with_name('verify_thinking_budget.py'),
                     run / 'ops/verify_thinking_budget.py')
        shutil.copy2(Path(__file__).with_name('validate_thinking_harness.py'),
                     run / 'ops/validate_thinking_harness.py')
        replacements = [
            (str(previous), str(base)),
            (old_model["weights"], str(weights)),
        ]

        def replace_text(text):
            for before, after in replacements:
                text = text.replace(before, after)
            return text

        shutil.copytree(template / "configs", run / "configs")
        for path in sorted((run / "configs").iterdir()):
            if path.is_file():
                path.write_text(replace_text(path.read_text()))
        for filename in ["node.py", "actor.py", "run.sh", "score.sh"]:
            text = replace_text((template / "ops" / filename).read_text())
            if filename == "actor.py":
                manifest_anchor = 'dict(concurrency=64, render_concurrency=16, evaluations=[entry])'
                control_anchor = 'dict(concurrency=64, drain=False)'
                if text.count(manifest_anchor) != 1 or text.count(control_anchor) != 1:
                    raise ValueError('Qualified actor lacks its concurrency configuration points')
                text = text.replace(manifest_anchor,
                    f'dict(concurrency={args.trajectory_concurrency_per_node}, render_concurrency=16, model_concurrency_per_endpoint={model_concurrency}, evaluations=[entry])')
                text = text.replace(control_anchor,
                    f'dict(concurrency={args.trajectory_concurrency_per_node}, drain=False, model_concurrency_per_endpoint={model_concurrency})')
                text = text.replace(
                    "world_size=8,", f"world_size={args.nodes_per_model},"
                )
                text = text.replace(
                    "    entry = dict(config=str(local),",
                    "    from svg_agentic_rl.harness.vision2code_harness_v1.data import read_cohort\n"
                    '    frozen_rows = json.loads((root / "cohort.json").read_text())\n'
                    '    actual_rows = read_cohort(Path(settings["data_root"]), root / "configs/benchmarks-full.yaml")\n'
                    "    if actual_rows != frozen_rows:\n"
                    '        raise ValueError("Benchmark inputs changed after campaign preparation")\n'
                    "    entry = dict(config=str(local),",
                )
            if filename == "node.py":
                if mode == 'think_medium':
                    probe_anchor = '        # Startup requires both services to expose precisely the requested HF path.'
                    if text.count(probe_anchor) != 1:
                        raise ValueError('Qualified node lacks the pre-actor startup gate')
                    text = text.replace(probe_anchor,
                        '        from verify_thinking_budget import verify_services\n'
                        '        verify_services(root, folder, endpoints)\n' + probe_anchor)
                anchor = '            # Record effective overrides before the child starts.'
                if text.count(anchor) != 1:
                    raise ValueError('Qualified node is missing the effective serving override point')
                text = text.replace(anchor,
                    '            command[command.index("--max-num-seqs") + 1] = str(identity["max_num_seqs_per_replica"])\n' + anchor)
                text = text.replace(
                    'os.environ["SOFY_NUM_NODES"] = "8"',
                    f'os.environ["SOFY_NUM_NODES"] = "{args.nodes_per_model}"',
                )
                text = text.replace(
                    'int(os.environ["SOFY_NUM_NODES"]) == 8',
                    f'int(os.environ["SOFY_NUM_NODES"]) == {args.nodes_per_model}',
                )
            (run / "ops" / filename).write_text(text)
        for filename in ["bench.json", "bench_server.json"]:
            path = run / "configs" / filename
            config = read(path)
            if filename == "bench.json":
                if args.temperature is not None:
                    config['temperature'] = args.temperature
                config.update(
                    checkpoint_step=args.checkpoint_step,
                    trajectory_concurrency=args.trajectory_concurrency_per_node * args.nodes_per_model,
                    model_concurrency_per_endpoint=model_concurrency,
                    render_concurrency=16 * args.nodes_per_model,
                    inference_replicas=2 * args.nodes_per_model,
                    thinking_budget_tokens=args.thinking_budget if mode == 'think_medium' else None,
                )
            else:
                config.update(expected_nodes=args.nodes_per_model)
            write(path, config)
        (run / "source").mkdir()
        (run / "source/RL").symlink_to(source, target_is_directory=True)
        shutil.copy2(base / "cohort.json", run / "cohort.json")
        shutil.copy2(
            base / source_name / "source_manifest.json", run / "source_manifest.json"
        )
        (run / "harness.json").write_text(
            replace_text((template / "harness.json").read_text())
        )
        for config_path in [run / 'harness.json', run / 'configs/bench_harness.json']:
            harness_config = read(config_path)
            harness_config['context_budget_source'] = args.context_budget_source
            if mode == 'think_medium':
                harness_config.update(thinking=True, model_family='qwen',
                                      qwen_reasoning_effort='medium',
                                      thinking_budget_tokens=args.thinking_budget)
            if args.temperature is not None:
                harness_config['temperature'] = args.temperature
            if args.call_budget is not None:
                harness_config.update(max_model_calls=args.call_budget, max_tool_calls=args.call_budget)
            write(config_path, harness_config)
        write(
            run / "evaluation_identity.json",
            dict(
                model,
                checkpoint_step=args.checkpoint_step,
                nodes=args.nodes_per_model,
                inference_replicas=2 * args.nodes_per_model,
                mtp_steps=3,
                submission_policy="explicit_finish",
                parallel_tool_calls=True,
                max_num_seqs_per_replica=args.max_num_seqs,
                trajectory_concurrency_per_node=args.trajectory_concurrency_per_node,
                model_concurrency_per_endpoint=model_concurrency,
                context_budget_source=args.context_budget_source,
                corpus_records=12379,
                trained_trajectories=trained_trajectories,
            ),
        )
        if mode == 'think_medium':
            subprocess.run([
                'bash', str(source / 'research/svg_agentic_rl/scripts/agent.sh'),
                str(run / 'ops/validate_thinking_harness.py'), str(run),
            ], check=True, timeout=180)
    plan["prepared_files"] = {
        str(path.relative_to(base)): digest(path)
        for path in [
            *sorted((base / "ops").glob("*.py")),
            base / "source160/source_manifest.json",
            base / "source256/source_manifest.json",
            *(
                path
                for model in plan["models"]
                for path in sorted((Path(model["campaign"]) / "ops").iterdir())
            ),
            *(Path(model['campaign']) / 'harness.json' for model in plan['models']),
            *(Path(model['campaign']) / 'evaluation_identity.json' for model in plan['models']),
            *(
                path
                for model in plan["models"]
                for path in sorted((Path(model["campaign"]) / "configs").iterdir())
            ),
        ]
        if path.is_file()
    }
    write(base / "plan.json", plan)
    print(
        json.dumps(
            dict(
                root=str(base),
                state=plan["state"],
                total=len(rows),
                available=plan["available_inputs"],
                missing=len(rows) - plan["available_inputs"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
