"""Relocate the RL and standalone inference stacks and exercise their public launchers."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "research/vision2code_agentic_rl"
CFG = PROJECT / "configs"


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def read(path):
    return json.loads(path.read_text())


class RelocatedPaths(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="codingdino rl path ", dir="/tmp")
        self.addCleanup(temp.cleanup)
        self.site = Path(temp.name)
        self.child = self.site / "runtime with space/learner/mcore_fast/bin/python"
        self.child.parent.mkdir(parents=True)
        probe = Path(__file__).with_name("rl_harness_child.py").resolve()
        self.child.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, "-B", str(probe)]) + ' "$@"\n')
        self.child.chmod(0o755)
        # Fail closed when a launcher loses the configured learner interpreter.
        # Only this test shim can start the supervisor, under mocked subprocesses.
        guard = self.site / "guard bin/python3"
        guard.parent.mkdir()
        guard.write_text("#!/bin/sh\n"
                         'case " $* " in *" vision2code_agentic_rl.training.rl_launch "*) exit 91;; esac\n'
                         + "exec " + shlex.quote(sys.executable) + ' "$@"\n')
        guard.chmod(0o755)
        for tool in ("ffmpeg", "ffprobe"):
            decoy = guard.parent / tool
            decoy.write_text("#!/bin/sh\nexit 99\n")
            decoy.chmod(0o755)
        self.receipts = self.site / "receipts"
        self.receipts.mkdir()
        self.env = dict(PATH=str(guard.parent) + os.pathsep + os.environ["PATH"], HOME=os.environ["HOME"], PYTHONDONTWRITEBYTECODE="1",
                        V2C_AGENT_PYTHON=sys.executable, V2C_UV_BIN="unused-uv-for-this-test",
                        PROBE_RECEIPTS=str(self.receipts),
                        V2C_RL_DEPENDENCIES=str(self.site / "external deps"),
                        NEMO_RL_UID_GID_POOL_CONFIG=str(self.site / "pool config.json"))
        profile = read(CFG / "harness/vision2code_harness_v1.json")
        profile.update(shell_base="sandboxes/shell path", context_tokenizer="tokenizer dir",
                       threejs_asset="assets dir/three.js")
        for p in profile["runtime_profiles"].values():
            for key in ("base", "render_base"):
                if key in p:
                    p[key] = "sandboxes/" + Path(p[key]).name + " relocated"
            if "jail" in p.get("config", {}):
                p["config"]["jail"] = "blender jail"
        self.profile = profile
        put(self.site / "harness config.json", profile)
        for split in ("train", "validation"):
            raw = json.dumps({"sample_id": split}) + "\n"
            directory = self.site / ("data " + split)
            directory.mkdir()
            (directory / (split + ".jsonl")).write_text(raw)
            put(directory / "manifest.json", {"records": 1, split + "_sha256": hashlib.sha256(raw.encode()).hexdigest()})
        for name, typ in (("dino two", "dinov2"), ("dino three", "dinov3_vit")):
            put(self.site / name / "config.json", dict(model_type=typ, hidden_size=1024, num_hidden_layers=24, patch_size=16))
        put(self.site / "depth model/config.json", {"model_type": "depth_anything"})
        put(self.site / "depth model/preprocessor_config.json", {"image_processor_type": "DPTImageProcessor"})
        (self.site / "depth model/sample.safetensors").touch()
        put(self.site / "model override/model.safetensors.index.json", {"weight_map": {"mtp.layer": "dummy"}})
        self.learner = self.child.parents[2]
        self.agent = self.site / "agent env"
        self.overlay = {"data": "data train", "evaluation_data": "data validation", "harness": "harness config.json",
                        "runtime": str(self.learner.relative_to(self.site)), "agent_runtime": self.agent.name,
                        "dino_model": "dino two", "ffmpeg_bin": "custom binaries", "num_nodes": 1,
                        "gpus_per_node": 8, "model": "lower priority model"}
        put(self.site / "step60 manifest.json", {"source_step": 60, "reset_progress": True})
        self.preset = CFG / "rl/qwen27b_base_medium_dino_half.yaml"

    def cli(self, *args, env=None, timeout=60):
        result = subprocess.run([str(ROOT / "v2c"), *map(str, args)], cwd=self.site,
                                env=env or self.env, text=True, capture_output=True, timeout=timeout)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return result

    def prepare(self, preset, name, extra=None, freeze=False):
        spec = yaml.safe_load(preset.read_text())
        overlay = dict(self.overlay, **(extra or {}))
        if "dinov3_model" in spec["reward_config"]:
            overlay["reward_config"] = {"dinov3_model": "dino three"}
        if "depth" in spec["reward_config"]:
            overlay["reward_config"]["depth"] = {"model": "depth model", "batch_size": 32}
        if "best_warm_start_manifest" in spec:
            overlay.update(best_warm_start_manifest="step60 manifest.json", pretrained_checkpoint_path="native weights")
        put(self.site / "site paths.json", overlay)
        put(self.site / "second overlay.json", {"seed": 123456, "model": "another losing override"})
        self.cli("rl", "prepare", "--settings", preset, "--override", "site paths.json", "--override",
                 "second overlay.json", "--model", "model override", "--campaign", name,
                 *(["--freeze-source"] if freeze else []))
        return self.site / name

    def test_every_rl_preset(self):
        presets = sorted((CFG / "rl").glob("*.yaml"))
        self.assertEqual(len(presets), 13)
        for preset in presets:
            with self.subTest(preset=preset.stem):
                campaign = self.prepare(preset, "campaign " + preset.stem)
                cfg = read(campaign / "configs/rl.json")
                gym = read(campaign / "configs/gym.yaml")["vision2code_agent"]["responses_api_agents"]["swe_agents"]
                harness = read(campaign / "configs/harness.json")
                svc = read(campaign / "configs/dino_service.json")
                declared = cfg["vision2code_rl"]
                self.assertEqual(declared["runtime"], str(self.learner))
                self.assertEqual(declared["agent_runtime"], str(self.agent))
                self.assertEqual(cfg["grpo"]["seed"], 123456)
                for actual in [cfg["policy"]["model_name"], cfg["policy"]["reference_model_name"],
                               cfg["policy"]["tokenizer"]["name"], gym["model"], harness["context_tokenizer"]]:
                    self.assertEqual(actual, str(self.site / "model override"))
                self.assertEqual(gym["dino_reward"], svc)
                self.assertEqual(gym["harness"], harness)
                self.assertEqual(svc["dino_model"], str(self.site / "dino two"))
                if svc["rank_models"]:
                    self.assertEqual(svc["rank_models"]["1"], str(self.site / "dino three"))
                if svc["depth"]:
                    self.assertEqual(svc["depth"]["model"], str(self.site / "depth model"))
                for split in ("train", "validation"):
                    self.assertEqual(cfg["data"][split]["data_path"], str(self.site / f"data {split}/{split}.jsonl"))
                if "rl60" in preset.stem:
                    self.assertEqual(cfg["policy"]["pretrained_checkpoint"]["path"], str(self.site / "native weights"))
                self.assertEqual(harness["shell_base"], str(self.site / self.profile["shell_base"]))
                self.assertEqual(harness["runtime_profiles"]["pythoncode"]["render_base"],
                                 str(self.site / self.profile["runtime_profiles"]["pythoncode"]["render_base"]))
                self.assertEqual(harness["runtime_profiles"]["blender"]["config"]["jail"], str(self.site / "blender jail"))

    def test_train_head_worker_and_driver(self):
        # Real preregistered per-node source -> local rootfs mappings.
        sources = {self.profile["shell_base"]}
        for profile in self.profile["runtime_profiles"].values():
            sources.update(profile[k] for k in ("base", "render_base") if k in profile)
        mapping = {}
        for n, source in enumerate(sorted(sources)):
            src, dst = self.site / source, self.site / f"staged {n}"
            for path in (src, dst):
                put(path / "manifest.json", {"fixture": n})
            put(dst / "READY.json", {})
            (dst / "rootfs/dev").mkdir(parents=True)
            (dst / "rootfs/dev/null").touch()
            mapping[str(src)] = str(dst)
        put(self.site / "reuse mapping.json", {"host A": mapping, "host B": mapping})
        campaign = self.prepare(CFG / "rl/qwen27b_base_medium_dino_depth_third.yaml", "train campaign", {"runtime_reuse_manifest": "reuse mapping.json", "num_nodes": 2}, freeze=True)
        frozen = campaign / "source/RL"
        self.assertEqual((frozen / "3rdparty/Gym-workspace").readlink(), Path(self.env["V2C_RL_DEPENDENCIES"]) / "Gym-workspace")
        cfg = read(campaign / "configs/rl.json")
        self.assertEqual(cfg["vision2code_rl"]["runtime_reuse_manifest"], str(campaign / "configs/runtime_reuse.json"))
        # Minimal receipts and files consumed by bind_runtime(), no real executables.
        runtime_info = {"cuda_kernel_test": "passed", "visible_gpus": 8, "python": "fixture", "torch": "fixture", "cuda": "fixture"}
        bootstrap = self.learner.parent / "bootstrap"
        for prefix in ("fast_", "mcore_fast_"):
            put(bootstrap / (prefix + "runtime_versions.json"), runtime_info)
            for stage in ("before", "after"):
                put(bootstrap / f"base_torch_{prefix}{stage}.json", {})
        (self.child.parent / "python3-config").touch()
        vllm = self.learner / "vllm_fast/bin/python"
        vllm.parent.mkdir(parents=True)
        vllm.touch()
        self.agent.joinpath("agent_venv").mkdir(parents=True)
        gym = Path(self.env["V2C_RL_DEPENDENCIES"]) / "Gym-workspace/Gym"
        for rel in ("responses_api_agents/swe_agents/requirements.txt",
                    *("responses_api_models/vllm_model/" + name for name in ("client.py", "app.py", "__init__.py", "pyproject.toml"))):
            put(gym / rel, {})
        ffmpeg = self.site / "custom binaries/ffmpeg"
        ffmpeg.parent.mkdir()
        for tool in ("ffmpeg", "ffprobe"):
            executable = ffmpeg.parent / tool
            executable.write_text("#!/bin/sh\nprintf 'chosen %s\\n' " + tool + "\n")
            executable.chmod(0o755)
        job = secrets.randbelow(2**50)
        # Each simulated rank uses the real supervisor with its own job-local dirs.
        # Seed the peer's readiness record for the first, head-only invocation.
        # The production launcher assumes distinct machines for node-local /tmp.
        control = campaign / "launch"
        (control / "node_1").mkdir(parents=True)
        put(control / "node_1/ready.json", {})
        for rank, host in enumerate(("host A", "host B")):
            # Simulate a separate node-local filesystem by removing only dirs created by this test.
            owned = [Path(f"/tmp/v2c-compile-{job}"), Path(f"/tmp/vision2code-rl-{job}"),
                     Path(f"/tmp/vision2code-rl-ray-{job}-{rank}")]
            for path in owned:
                self.assertFalse(path.exists())
                self.addCleanup(shutil.rmtree, path, True)
            if rank:
                shutil.rmtree(control / "node_1")
            env = dict(self.env, NODE_RANK=str(rank), NNODES="2", JOB_ID=str(job), NODE_ID=host,
                       V2C_LEARNER_RUNTIME="/unused-stale-runtime-from-environment",
                       MASTER_ADDR="head.example.test", CUDA_VISIBLE_DEVICES="7,6,5,4,3,2,1,0")
            if rank == 0:
                self.cli("rl", "train", "--campaign", campaign.name, env=env, timeout=20)
            else:
                script = frozen / "research/vision2code_agentic_rl/scripts/train_rl.sh"
                child = subprocess.run(["bash", str(script), "--campaign=" + campaign.name], cwd=self.site,
                                       env=env, capture_output=True, text=True, timeout=20)
                self.assertEqual(child.returncode, 0, child.stderr)
            staged = read(control / f"node_{rank}/runtime.json")["mapping"]
            self.assertEqual(staged, mapping)
            ray = read(self.receipts / f"ray-{rank}.json")
            self.assertIn("--num-gpus=8", ray["argv"])
            self.assertEqual(ray["decoded_versions"], ["chosen ffmpeg", "chosen ffprobe"])
            self.assertEqual(ray["reward_python"], str(self.child))
            self.assertEqual(ray["identity"], self.env["NEMO_RL_UID_GID_POOL_CONFIG"])
            address = f"head.example.test:{6380 + job % 1000}"
            self.assertIn("--head" if not rank else "--address=" + address, ray["argv"])
            for path in owned:
                shutil.rmtree(path)
        driver = read(self.receipts / "driver.json")
        self.assertEqual(driver["argv"][1:], ["--campaign", str(campaign), "--ray-address", address])
        self.assertEqual(driver["model"], str(self.site / "model override"))
        self.assertEqual(driver["service"], str(campaign / "configs/dino_service.json"))
        self.assertEqual(driver["registry"]["vision2code_agentic_rl.training.worker.LearnerWorker"], str(self.child))
        self.assertIn(str(vllm), driver["registry"].values())
        self.assertIn(str(self.agent / "OpenHands"), driver["gym_pythonpath"].split(os.pathsep))
        self.assertTrue(driver["make"][-1].startswith(self.env["V2C_RL_DEPENDENCIES"] + "/"))
        for rank in (0, 1, 8):
            sidecar = read(self.receipts / f"reward-{rank}.json")
            self.assertEqual(sidecar["argv"], [str(self.child), "-u", "-m",
                             "vision2code_agentic_rl.rewards.serve_reward", "--config",
                             str(campaign / "configs/dino_service.json"), "--device", "cuda:3",
                             "--rank", str(rank), "--parent-pid", str(sidecar["pid"])])
        effective = read(campaign / "run/effective_config.json")
        gym = effective["env"]["nemo_gym"]
        self.assertEqual(gym["shards"][0]["config_paths"][1], str(campaign / "run/gym_effective.yaml"))
        self.assertEqual((Path(gym["uv_venv_dir"]) / "responses_api_agents/swe_agents/.venv").readlink(), self.agent / "agent_venv")

    def test_prepare_runtime_env_and_overlay_precedence(self):
        config = dict(self.overlay)
        config.pop("runtime")
        config.pop("agent_runtime")
        put(self.site / "paths.json", config)
        env = dict(self.env, V2C_LEARNER_RUNTIME=str(self.learner), V2C_AGENT_RUNTIME=str(self.agent))
        self.cli("rl", "prepare", "--settings", CFG / "rl/qwen27b_base_medium_dinov2.yaml", "--override", "paths.json",
                 "--campaign", "env only", env=env)
        settings = read(self.site / "env only/configs/rl.json")["vision2code_rl"]
        self.assertEqual(settings["runtime"], str(self.learner))
        self.assertEqual(settings["agent_runtime"], str(self.agent))
        put(self.site / "last overlay.json", {"runtime": "last learner", "agent_runtime": "last agent"})
        self.cli("rl", "prepare", "--settings", CFG / "rl/qwen27b_base_medium_dinov2.yaml", "--override", "paths.json",
                 "--override", "last overlay.json", "--campaign", "env overridden", env=env)
        settings = read(self.site / "env overridden/configs/rl.json")["vision2code_rl"]
        self.assertEqual(settings["runtime"], str(self.site / "last learner"))
        self.assertEqual(settings["agent_runtime"], str(self.site / "last agent"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "video probe requires ffmpeg and ffprobe")
    def test_harness_decoder_selection(self):
        # Exercise the actual timestamp/frame decoder with an isolated two-frame clip.
        media = self.site / "small clip.mp4"
        subprocess.run([shutil.which("ffmpeg"), "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=blue:s=80x80:r=2:d=1", "-codec:v", "mpeg4", "-threads", "1", str(media)],
                       check=True, timeout=20)
        env = dict(self.env, V2C_AGENT_PYTHON=str(self.child), LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""))
        for tool in ("ffmpeg", "ffprobe"):
            executable = self.site / f"requested {tool}"
            executable.write_text("#!/bin/sh\necho called >> " + shlex.quote(str(self.site / (tool + ".log"))) +
                                  "\nexec " + shlex.quote(shutil.which(tool)) + ' "$@"\n')
            executable.chmod(0o755)
            env["V2C_" + tool.upper()] = str(executable)
        self.cli("infer", "--input", media.name, "--sample-id", "video-1", "--task", "svg",
                 "--config", "harness config.json", "--output", "video results", env=env)
        decode = read(self.site / "video results/decode/decode_manifest.json")
        self.assertEqual(decode["frame_count"], 2)
        self.assertTrue((self.site / "ffprobe.log").is_file())
        self.assertTrue((self.site / "ffmpeg.log").is_file())
        self.assertEqual(read(self.receipts / "episode-video-1.json")["task"]["input_modality"], "video")

    def test_harness_single_and_batch(self):
        env = dict(self.env, V2C_AGENT_PYTHON=str(self.child))
        pic = self.site / "input image.png"
        Image.new("RGB", (80, 80), "white").save(pic)
        task_prompts = yaml.safe_load((CFG / "harness/task_prompts.yaml").read_text())
        task_prompts["prompts"]["img2html"] = "custom html task"
        put(self.site / "custom prompts.json", task_prompts)
        (self.site / "system template.j2").write_text("custom system text")
        (self.site / "assets dir").mkdir()
        (self.site / "assets dir/three.js").write_text("export {};")
        put(self.site / "batch input.jsonl", {"sample_id": "batch-test", "input_path": pic.name, "task": "html", "task_instruction": "batch instruction"})
        for label in ("single", "batch"):
            sid = label + "-test"
            flags = (["--input", pic.name, "--sample-id", sid, "--task", "html", "--instruction", "single instruction"]
                     if label == "single" else ["--input-jsonl", "batch input.jsonl"])
            out = self.site / (label + " output")
            self.cli("infer", *flags, "--endpoint", "http://example.invalid/v1/chat/completions",
                     "--config", "harness config.json", "--thinking", "xhigh", "--context-tokens", "131072",
                     "--model", "checkpoint name", "--system-prompt", "system template.j2", "--task-prompts",
                     "custom prompts.json", "--concurrency", "3", "--render-concurrency", "2",
                     "--seed", "523", "--output", out.name, env=env)
            receipt = read(self.receipts / ("episode-" + sid + ".json"))
            self.assertEqual(receipt["model"], "checkpoint name")
            self.assertEqual(receipt["seed"], 523)
            self.assertEqual(receipt["config"]["thinking"], True)
            self.assertEqual(receipt["config"]["qwen_reasoning_effort"], "xhigh")
            self.assertEqual(receipt["config"]["context_tokens"], 131072)
            self.assertEqual(receipt["config"]["context_tokenizer"], str(self.site / "tokenizer dir"))
            self.assertEqual(receipt["prompt"], "custom system text")
            self.assertIn("custom html task", receipt["task"]["query"])
            self.assertIn(label + " instruction", receipt["task"]["query"])
            self.assertIn("three.module.js", receipt["task"]["allowed_assets"])
            self.assertEqual(receipt["profile"], self.profile["task_profiles"]["html"])
            self.assertEqual(read(self.receipts / "http.json")["endpoint"], "http://example.invalid/v1/chat/completions")
            result = out / ("samples/" + sid if label == "batch" else "") / "result.json"
            self.assertEqual(read(result)["sample_id"], sid)


if __name__ == "__main__":
    unittest.main()
