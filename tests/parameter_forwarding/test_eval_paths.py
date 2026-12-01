"""Exercise the six-benchmark campaign and capture child process arguments on CPU."""

import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "research/vision2code_bench"
RUNNER = BENCH / "harness_v1_eval"
RL = ROOT / "research/vision2code_agentic_rl"
COMPASS = "code2video_compass_v2v"
COUNTS = {
    COMPASS: 693,
    "3dharnessbench": 100,
    "cc_hard": 128,
    "vfig": 598,
    "animweb_bench_official": 124,
    "drawai_bench": 80,
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def flag(command, name):
    return command[command.index(name) + 1]


def run(command, **kwargs):
    return subprocess.run(
        list(map(str, command)), check=True, capture_output=True, text=True, timeout=120, **kwargs
    )


class EvalPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="codingdino eval paths ")
        cls.addClassCleanup(tmp.cleanup)
        cls.site = Path(tmp.name)
        cls.campaign = cls.site / "campaign output"
        cls.gdn = cls.site / "native delta"
        write(cls.gdn / "export_completed.json", {"checkpoint_step": 73, "optimizer_updates": 0})
        cls.paths = {}
        for key, example in read(RUNNER / "paths.example.json").items():
            value = cls.site / ("gen " + key)
            cls.paths[key] = (
                [str(value / str(i)) for i in range(len(example))]
                if isinstance(example, list)
                else str(value)
            )
        cls.official = {
            k: str(cls.site / ("official " + k)) for k in read(BENCH / "configs/local.example.json")
        }
        cls.official["ffmpeg"] = str(cls.site / "official media tools/ffmpeg")
        cls.source = cls.site / "input media" / "tiny.bin"
        cls.source.parent.mkdir()
        cls.source.write_bytes(b"synthetic input")
        digest = hashlib.sha256(cls.source.read_bytes()).hexdigest()
        cls.rows = []
        for bench, total in COUNTS.items():
            for i in range(total):
                available = bench != COMPASS or i < 525
                cls.rows.append(
                    dict(
                        benchmark=bench,
                        original_id=str(i),
                        sample_id=f"{bench}-{i}",
                        modality="video" if bench in (COMPASS, "animweb_bench_official") else "image",
                        output="html",
                        user_prompt="Synthetic prompt",
                        input_available=available,
                        input_path=str(cls.source),
                        input_sha256=digest if available else None,
                    )
                )
        write(cls.site / "cohort.json", cls.rows)
        write(cls.site / "paths.json", cls.paths)
        write(cls.site / "official.json", cls.official)
        write(cls.site / "cc assets.json", {})
        write(cls.site / "reuse.json", {"sentinel": "input reuse record"})
        cls.dependencies = cls.site / "external workspaces"
        for workspace in ["Automodel-workspace", "Gym-workspace", "Megatron-Bridge-workspace"]:
            (cls.dependencies / workspace).mkdir(parents=True)
        cls.uv = cls.site / "control tools" / "uv"
        cls.uv.parent.mkdir()
        cls.uv.write_text(
            "#!/bin/sh\nexec python3 -c 'import sys,json; print(json.dumps(sys.argv[1:]))' \"$@\"\n"
        )
        cls.uv.chmod(0o755)
        cls.env = dict(
            os.environ,
            V2C_RL_DEPENDENCIES=str(cls.dependencies),
            V2C_UV_BIN=str(cls.uv),
            PYTHONDONTWRITEBYTECODE="1",
        )
        cls.prepare = [
            sys.executable,
            RUNNER / "prepare_campaign.py",
            "--paths",
            "paths.json",
            "--official-config",
            "official.json",
            "--cohort",
            "cohort.json",
            "--model-weights",
            "weights with spaces",
            "--checkpoint-step",
            "73",
            "--context-tokens",
            "131072",
            "--nodes",
            "2",
            "--gpus-per-node",
            "8",
            "--actor-concurrency",
            "7",
            "--render-concurrency",
            "3",
            "--max-num-seqs",
            "11",
            "--medium-thinking-budget",
            "717",
            "--xhigh-thinking-budget",
            "901",
            "--sofy-job",
            "synthetic-job",
            "--cc-asset-cache",
            "cc assets.json",
            "--runtime-reuse",
            "reuse.json",
        ]
        run(
            cls.prepare
            + [
                "--output",
                cls.campaign.name,
                "--gdn-export-root",
                cls.gdn.name,
                "--modes",
                "none",
                "medium",
                "xhigh",
            ],
            cwd=cls.site,
            env=cls.env,
        )
        cls.frozen = cls.campaign / "source/RL"
        cls.bench = cls.frozen / "research/vision2code_bench"
        cls.runner = cls.bench / "harness_v1_eval"
        cls.run_dir = cls.campaign / "medium_128k"

    def test_prepared_site_and_frozen_cohort(self):
        plan = read(self.campaign / "plan.json")
        self.assertEqual(
            (plan["sofy_job"], plan["actor_concurrency_total"], plan["render_concurrency_total"]),
            ("synthetic-job", 14, 6),
        )
        self.assertEqual(plan["inputs_archive"], dict(total=1723, available_linked=1555, missing=168))
        queue = read(self.campaign / "unified_queue_lpt.json")
        for mode, budget in [("none", None), ("medium", 717), ("xhigh", 901)]:
            with self.subTest(mode=mode):
                run_dir = self.campaign / f"{mode}_128k"
                items = [i for i in queue if i["run_dir"] == str(run_dir)]
                self.assertEqual(len(items), 1555)
                self.assertEqual(sum(i["benchmark"] == COMPASS for i in items), 525)
                self.assertEqual(
                    read(run_dir / "evaluation_identity.json")["thinking_budget_tokens"], budget
                )
                harness = read(run_dir / "configs/bench_harness.json")
                self.assertEqual(harness, read(run_dir / "harness.json"))
                for k in ["shell_base", "context_tokenizer", "threejs_asset"]:
                    self.assertEqual(harness[k], self.paths[k])
                with mock.patch.object(sys, "path", [str(RL / "src"), *sys.path]):
                    from vision2code_agentic_rl.harness.vision2code_harness_v1.config import load_config

                    loaded = load_config(run_dir / "configs/bench_harness.json")
                self.assertEqual(str(loaded.shell_base), self.paths["shell_base"])
                self.assertEqual(str(loaded.context_tokenizer), self.paths["context_tokenizer"])
                self.assertEqual(str(loaded.threejs_asset), self.paths["threejs_asset"])
                profiles = loaded.runtime_profiles
                for k in ["html", "video_html", "svg", "video_svg", "threejs", "video_threejs"]:
                    self.assertEqual(profiles[k]["base"], self.paths["render_base"])
                self.assertEqual(profiles["pythoncode"]["render_base"], self.paths["render_base"])
                self.assertEqual(profiles["pythoncode"]["base"], self.paths["pythoncode_base"])
                self.assertEqual(profiles["blender"]["config"]["jail"], self.paths["blender_jail"])
        self.assertEqual(read(self.campaign / "runtime_reuse.json"), read(self.site / "reuse.json"))
        archived = self.campaign / "inputs" / COMPASS / "0.bin"
        self.assertEqual(archived.read_bytes(), self.source.read_bytes())
        for workspace in self.dependencies.iterdir():
            self.assertEqual((self.frozen / "3rdparty" / workspace.name).resolve(), workspace)
        expected = dict(
            self.official, nemo_rl=str(self.frozen), cc_asset_cache=str(self.site / "cc assets.json")
        )
        self.assertEqual(read(self.campaign / "official_config.json"), expected)

    def test_invalid_site_and_cohort_fail_before_output_creation(self):
        bad_site = dict(self.paths, shell_base="relative sandbox")
        bad_cohort = [dict(row) for row in self.rows]
        bad_cohort[524]["input_available"] = False
        for name, option, value, error in [
            ("site", "--paths", bad_site, "shell_base"),
            ("cohort", "--cohort", bad_cohort, "525"),
        ]:
            with self.subTest(name=name):
                filename = self.site / f"bad {name}.json"
                write(filename, value)
                output = self.site / f"failed {name}"
                cmd = list(map(str, self.prepare + [option, filename, "--output", output]))
                result = subprocess.run(
                    cmd, cwd=self.site, env=self.env, capture_output=True, text=True, timeout=30
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse(output.exists())

    def test_public_node_shell_preserves_campaign_and_interpreter(self):
        env = self.env
        for stage, script in [("generate", "unified_node.py"), ("score", "fast_official_scorer.py")]:
            with self.subTest(stage=stage):
                args = json.loads(
                    run(
                        ["bash", self.runner / "run_256gpu_node.sh", stage, self.campaign],
                        cwd=self.site,
                        env=env,
                    ).stdout
                )
                self.assertEqual(flag(args, "--python"), self.paths["scoring_python"])
                self.assertEqual(
                    args[-3:], [str(self.runner / script), "--campaign", str(self.campaign)]
                )

    def test_generation_supervisor_and_both_model_loading_paths(self):
        # Execute the actual supervisor. Mock device processes, HTTP readiness and node-local cache warming.
        with mock.patch.object(sys, "path", [str(self.bench), str(RL / "src"), *sys.path]):
            from harness_v1_eval import unified_node as node, vllm_server
        token = "test-node-identity"
        runtime_env = dict(
            self.env,
            SOFY_NODE_RANK="1",
            SOFY_NUM_NODES="2",
            SOFY_TASK_ID="99777",
            CUDA_VISIBLE_DEVICES="8,9,10,11,12,13,14,15",
            NEMO_RL_UID_GID_POOL_CONFIG=token,
        )
        agent_python = Path(self.paths["agent_runtime"]) / "agent_venv/bin/python"
        agent_python.parent.mkdir(parents=True)
        agent_python.symlink_to(sys.executable)
        ffmpeg = Path(self.paths["ffmpeg_bin"]) / "ffmpeg"
        ffmpeg.parent.mkdir(exist_ok=True)
        ffmpeg.touch(mode=0o755)
        (ffmpeg.parent / "uv").touch(mode=0o755)
        (ffmpeg.parent / "python3").touch(mode=0o755)
        shadow = self.site / "earlier PATH" / "ffmpeg"
        shadow.parent.mkdir(exist_ok=True)
        shadow.touch(mode=0o755)
        runtime_env["PATH"] = str(shadow.parent) + os.pathsep + os.environ["PATH"]
        plain = self.site / "plain HF run"
        run(self.prepare + ["--output", plain.name, "--modes", "none"], cwd=self.site, env=self.env)
        for campaign, native in [(self.campaign, True), (plain, False)]:
            with self.subTest(native=native):
                for replica in range(2):
                    if native:
                        for device in range(4):
                            write(
                                campaign
                                / "inference_weight_checks"
                                / f"rank01_replica{replica}"
                                / f"{device}.json",
                                {"exact_native_gdn_delta": True},
                            )
                actor = mock.Mock(returncode=0)
                actor.poll.return_value = 0
                ready = json.dumps({"data": [{"root": str(self.site / "weights with spaces")}]})
                opener = mock.Mock()
                opener.open.side_effect = lambda *a, **k: io.StringIO(ready)
                servers = [mock.Mock(), mock.Mock()]
                for server in servers:
                    server.poll.side_effect = [None, 0]
                scorer = mock.Mock()
                scorer.poll.return_value = 0
                scorer.wait.return_value = 0
                with (
                    mock.patch.dict(os.environ, runtime_env),
                    mock.patch.object(node.signal, "signal"),
                    mock.patch.object(vllm_server, "seed_compile_cache"),
                    mock.patch.object(node, "find_free_port", side_effect=[18001, 18002]),
                    mock.patch.object(node, "build_opener", return_value=opener),
                    mock.patch.object(
                        node.subprocess, "Popen", side_effect=[*servers, scorer, actor]
                    ) as launch,
                    mock.patch.object(sys, "argv", ["unified_node", "--campaign", str(campaign)]),
                ):
                    node.main()
                for replica in range(2):
                    call = launch.call_args_list[replica]
                    argv, env = call.args[0], call.kwargs["env"]
                    self.assertEqual(argv[0], str(self.uv))
                    self.assertEqual(flag(argv, "--python"), self.paths["vllm_python"])
                    self.assertEqual(flag(argv, "--model"), str(self.site / "weights with spaces"))
                    self.assertEqual(flag(argv, "--max-model-len"), "131072")
                    self.assertEqual(flag(argv, "--max-num-seqs"), "11")
                    self.assertEqual(env["SVG_LEARNER_PACKAGES"], self.paths["vllm_learner_packages"])
                    self.assertEqual(
                        env["LD_LIBRARY_PATH"].split(os.pathsep)[
                            : len(self.paths["vllm_library_paths"])
                        ],
                        self.paths["vllm_library_paths"],
                    )
                    self.assertEqual(env["V2C_EVALUATION_ROOT"], str(campaign))
                    self.assertEqual(
                        env.get("V2C_MIX60_EXPORT_ROOT"), str(self.gdn) if native else None
                    )
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], ["8,9,10,11", "12,13,14,15"][replica])
                    self.assertTrue(
                        flag(argv, "--worker-cls").endswith(
                            "Mix60BenchWorker" if native else "PrecisionWorker"
                        )
                    )
                args, env = launch.call_args_list[2].args[0], launch.call_args_list[2].kwargs["env"]
                self.assertEqual(args[0], self.paths["scoring_python"])
                self.assertEqual(flag(args, "--dino-model"), self.paths["dino_model"])
                self.assertEqual(flag(args, "--dinov3-model"), self.paths["dinov3_model"])
                self.assertEqual(
                    env["LD_LIBRARY_PATH"].split(os.pathsep)[
                        : len(self.paths["scoring_library_paths"])
                    ],
                    self.paths["scoring_library_paths"],
                )
                self.assertTrue(Path(flag(args, "--dino-preprocessor")).is_file())
                args, env = launch.call_args_list[3].args[0], launch.call_args_list[3].kwargs["env"]
                self.assertEqual(flag(args, "--campaign"), str(campaign))
                self.assertEqual(env["V2C_AGENT_RUNTIME"], self.paths["agent_runtime"])
                self.assertEqual(env["V2C_CAIRO_ROOT"], self.paths["cairo_root"])
                actor_env = dict(env)
                actor_env.pop("V2C_AGENT_PYTHON", None)
                child = json.loads(run(args, env=actor_env, cwd=self.site).stdout)
                self.assertEqual(flag(child, "--python"), str(agent_python))
                self.assertEqual(
                    child[-6:],
                    [
                        str(
                            campaign
                            / "source/RL/research/vision2code_bench/harness_v1_eval/unified_actor.py"
                        ),
                        "--campaign",
                        str(campaign),
                        "--endpoints",
                        "http://127.0.0.1:18001/v1/chat/completions",
                        "http://127.0.0.1:18002/v1/chat/completions",
                    ],
                )

                self.assertEqual(env["NEMO_RL_UID_GID_POOL_CONFIG"], token)
                self.assertEqual(env["V2C_FFMPEG"], str(ffmpeg))
                self.assertEqual(env["V2C_FFPROBE"], str(ffmpeg.with_name("ffprobe")))
                self.assertEqual(
                    shutil.which("python3", path=env["PATH"]),
                    shutil.which("python3", path=runtime_env["PATH"]),
                )

    def test_official_scheduler_forwards_each_shard(self):
        scheduler = runpy.run_path(str(self.runner / "fast_official_scorer.py"))
        pro = mock.Mock()
        pro.poll.return_value = pro.wait.return_value = 0
        with (
            mock.patch.object(sys, "argv", ["score", "--campaign", str(self.campaign)]),
            mock.patch.dict(
                os.environ, SOFY_NODE_RANK="0", CUDA_VISIBLE_DEVICES="2,3", V2C_UV_BIN=str(self.uv)
            ),
            mock.patch("signal.signal"),
            mock.patch("time.sleep"),
            mock.patch("subprocess.run") as exports,
            mock.patch("subprocess.Popen", return_value=pro) as launches,
        ):
            scheduler["main"]()
        self.assertEqual(len(exports.call_args_list), 3)
        for call in [*exports.call_args_list, *launches.call_args_list]:
            self.assertEqual(call.args[0][0], str(self.uv))
        for call in exports.call_args_list:
            self.assertEqual(
                flag(call.args[0], "--python"),
                self.official["agent_runtime"] + "/agent_venv/bin/python",
            )
        draws, shards = launches.call_args_list[:3], launches.call_args_list[3:]
        for call in draws:
            args, env = call.args[0], call.kwargs["env"]
            self.assertEqual(flag(args, "--repo"), self.official["repos"] + "/DrawAI")
            self.assertEqual(
                flag(args, "--dataset"),
                self.official["data_root"] + "/vision2code/img_to_svg/drawai_bench/raw",
            )
            self.assertEqual(env["FONTCONFIG_PATH"], self.official["cairo"])
        self.assertEqual(len(shards), 3 * (1 + 128 + 16 + 16))
        for call in shards:
            args = call.args[0]
            self.assertEqual(flag(args, "--config"), str(self.campaign / "official_config.json"))
            self.assertEqual(flag(args, "--cc-asset-cache"), str(self.site / "cc assets.json"))
            self.assertEqual(Path(flag(args, "--run")).parent, self.campaign)
            self.assertEqual(Path(flag(args, "--output")).parent, Path(flag(args, "--run")))
            self.assertIn(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], {"2", "3"})

    def test_official_workers_and_configured_tools(self):
        # The worker exports genuine synthetic receipts. Capture only the external adapter launches.
        output = self.site / "worker results"
        for row in self.rows:
            if row["input_available"]:
                write(
                    self.run_dir / "results/samples" / row["sample_id"] / "result.json",
                    {**row, "score": {"status": "not_submitted"}},
                )
        configured_ffmpeg = Path(self.official["ffmpeg"])
        configured_ffmpeg.parent.mkdir(exist_ok=True, parents=True)
        configured_ffmpeg.touch(mode=0o755)
        with mock.patch.object(sys, "path", [str(self.bench / "scripts"), *sys.path]):
            worker = runpy.run_path(str(self.bench / "scripts/score_worker.py"))
        for benchmark, width in [("cc_hard", 16), ("vfig", 16), ("video", 128), ("3dharnessbench", 1)]:
            with self.subTest(benchmark=benchmark):
                args = [
                    "score_worker",
                    "--benchmark",
                    benchmark,
                    "--world-size",
                    str(width),
                    "--rank",
                    "0",
                    "--config",
                    str(self.campaign / "official_config.json"),
                    "--output",
                    str(output),
                    "--run",
                    str(self.run_dir),
                    "--model",
                    "qwen-synthetic",
                    "--cc-asset-cache",
                    str(self.site / "cc assets.json"),
                ]
                with (
                    mock.patch.object(sys, "argv", args),
                    mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as launch,
                ):
                    worker["main"]()
                for call in launch.call_args_list:
                    env = call.kwargs["env"]
                    for setting, key in [
                        ("V2C_REPOS", "repos"),
                        ("V2C_MODELS", "models"),
                        ("V2C_FFMPEG", "ffmpeg"),
                        ("V2C_DINOV2_LARGE", "dinov2_large"),
                        ("V2C_DINOV3_LARGE", "dinov3_large"),
                        ("V2C_AGENT_RUNTIME", "agent_runtime"),
                        ("V2C_CAIRO_ROOT", "cairo"),
                    ]:
                        self.assertEqual(env[setting], self.official[key])
                    self.assertEqual(env["V2C_FFPROBE"], str(configured_ffmpeg.with_name("ffprobe")))
                    self.assertEqual(
                        env["LD_LIBRARY_PATH"].split(os.pathsep)[:2],
                        [self.official["cuda_compat"], self.official["torch_libraries"]],
                    )
                arrays = [call.args[0] for call in launch.call_args_list]
                if benchmark == "cc_hard":
                    self.assertEqual(
                        flag(arrays[-1], "--asset-cache"), str(self.site / "cc assets.json")
                    )
                    self.assertEqual(
                        flag(arrays[-1], "--clip-checkpoint"),
                        self.official["models"] + "/clip-vit-b32.pt",
                    )
                if benchmark == "vfig":
                    self.assertEqual(flag(arrays[-1], "--models"), self.official["models"])
                if benchmark == "3dharnessbench":
                    self.assertEqual(
                        arrays[-1][0], self.official["runtime_root"] + "/3dharness/bin/python"
                    )
                    self.assertEqual(
                        str(launch.call_args_list[-1].kwargs["cwd"]),
                        self.official["repos"] + "/3DHarnessBench",
                    )
                    blender = Path(self.official["blender"])
                    blender.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
                    blender.chmod(0o755)
                    observed = run(
                        [flag(arrays[-1], "--blender"), "scene with spaces"]
                    ).stdout.splitlines()
                    self.assertEqual(observed, ["--threads", "4", "scene with spaces"])
                if benchmark == "video":
                    self.assertEqual(flag(arrays[0], "--harness"), str(self.run_dir / "harness.json"))
                    self.assertEqual(
                        flag(arrays[-2], "--data"),
                        self.official["data_root"] + "/video2code/compass_official_full",
                    )

    def test_frozen_compass_domain_and_collector(self):
        subset = [self.rows[0], self.rows[525]]
        data = self.site / "official compass"
        records = data / "raw/all/v2v/records.jsonl"
        records.parent.mkdir(parents=True)
        records.write_text(
            "".join(
                json.dumps(
                    dict(task_id=r["original_id"], global_description="", events=[], prompt="test")
                )
                + "\n"
                for r in subset
            )
        )
        for row in subset:
            target = data / "materialized" / row["original_id"] / "target.mp4"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"local cached media")
        export_dir = self.site / "export index"
        run(
            [
                sys.executable,
                self.bench / "adapters/export_submissions.py",
                "--run",
                self.run_dir,
                "--output",
                export_dir,
            ]
        )
        subset_ids = {r["sample_id"] for r in subset}
        index = self.site / "compass index.json"
        write(index, [row for row in read(export_dir / "index.json") if row["sample_id"] in subset_ids])
        dest = self.site / "official structure"
        cmd = [
            sys.executable,
            self.bench / "adapters/prepare_compass.py",
            "--index",
            index,
            "--renders",
            self.site / "renders",
            "--data",
            data,
            "--output",
            dest,
            "--model",
            "local-model",
        ]
        run(cmd)
        self.assertEqual(
            [r["id"] for r in read(dest / "coverage.json") if r["status"] == "input_missing"], ["525"]
        )
        self.assertTrue((dest / "inputs/0/keyclip.mp4").is_file())
        self.assertFalse((dest / "inputs/525").exists())
        (data / "materialized/0/target.mp4").unlink()
        with self.assertRaises(subprocess.CalledProcessError) as failed:
            run(cmd)
        self.assertIn("marked available", failed.exception.stderr)
        (self.run_dir / "official_scores").mkdir(exist_ok=True)
        run(
            [sys.executable, self.runner / "collect_campaign.py", "--campaign", self.campaign],
            env=self.env,
        )
        collected = read(self.campaign / "campaign_summary.json")
        self.assertEqual(collected["gdn_export_root"], str(self.gdn))
        for mode in collected["modes"]:
            census = mode["native_by_benchmark"][COMPASS]
            self.assertEqual(
                (census["total"], census["available"], census["missing_input"]), (693, 525, 168)
            )
        rows = read(self.run_dir / "reports/progress.json")["rows"]
        compass = next(row for row in rows if row["benchmark"] == COMPASS)
        self.assertEqual((compass["total"], compass["available"]), (693, 525))


if __name__ == "__main__":
    unittest.main()
