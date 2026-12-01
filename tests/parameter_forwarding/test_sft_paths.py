"""SFT launch-boundary checks. Requires Bash, PyYAML and Pydantic v2."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SFT = ROOT / "research/vision2code_sft"
SCRIPTS = SFT / "scripts"
# This subprocess runs in place of a learner or uv. CPU-only config and
# preparation commands execute normally. Training stops before Ray startup.
PROBE = """import json, os, sys
from pathlib import Path

kind, log, *args = sys.argv[1:]
keys = ("V2C_SFT_MODE", "V2C_SFT_DEPLOYMENT", "V2C_SFT_DATA_ROOT",
        "V2C_MODEL_PATH", "V2C_MTP_CONVERSION_ROOT", "V2C_DATASET_HELPER_CACHE",
        "V2C_TE_SP_COMPLETION_SCOPE", "V2C_CP_KV_TRANSPORT", "BLENDER_LEARNER_PYTHON",
        "BLENDER_GYM_PYTHON", "BLENDER_SC_BASE_MODEL_CACHE", "NCCL_SOCKET_IFNAME",
        "NCCL_MIN_NCHANNELS", "V2C_LEARNER_PYTHON", "PYTHONPATH", "LD_LIBRARY_PATH",
        "V2C_LEARNER_RUNTIME", "FONTCONFIG_PATH")
record = {"kind": kind, "args": args, "cwd": os.getcwd(),
          "env": {k: os.environ.get(k) for k in keys}}
with open(log, "a") as stream:
    stream.write(json.dumps(record) + "\\n")
if kind == "uv":
    index = args.index("--python")
    assert args[index + 2] == "python"
    if any(Path(a).name in ("launch.py", "sft_train.py") for a in args):
        sys.exit(0)
    os.execvp(args[index + 1], [args[index + 1], *args[index + 3:]])
if any(Path(a).name == "gpu_launch.py" for a in args):
    sys.exit(0)
os.execv(sys.executable, [sys.executable, *args])
"""


def inspect_driver_registration():
    """Stop the production driver on the exact call that hands its environment to Ray."""
    import runpy
    from types import ModuleType, SimpleNamespace

    def register_module(name, **fields):
        module = ModuleType(name)
        module.__dict__.update(fields)
        sys.modules[name] = module
        if "." in name:
            parent, _, child = name.rpartition(".")
            setattr(sys.modules[parent], child, module)
        return module

    class MasterConfig:
        def __init__(self, **raw):
            self.raw = raw
            self.policy = raw["policy"]
            self.sft = SimpleNamespace(**raw["sft"])

        @classmethod
        def model_validate(cls, raw):
            return cls(**raw)

        def model_dump(self):
            return self.raw

    registry = {}

    def capture(**params):
        forwarded = params["runtime_env"]["env_vars"]
        receipt = {"registry": registry, "address": params["address"],
                   "env": {k: forwarded.get(k) for k in ("V2C_MODEL_PATH", "V2C_SFT_MANIFEST",
                                                          "V2C_SFT_DEPLOYMENT", "BLENDER_RUN_ROOT")}}
        print(json.dumps(receipt))
        raise SystemExit(0)

    for pkg in ("nemo_rl", "nemo_rl.algorithms", "nemo_rl.distributed", "megatron",
                "megatron.core", "megatron.core.datasets"):
        register_module(pkg)
    register_module("nemo_rl.algorithms.sft", MasterConfig=MasterConfig, TimeoutChecker=object)
    register_module("nemo_rl.algorithms.utils", get_tokenizer=lambda *args, **kwargs: None)
    register_module("nemo_rl.distributed.ray_actor_environment_registry",
                    ACTOR_ENVIRONMENT_REGISTRY=registry)
    register_module("dataset_helper_cache", install=lambda: None)
    register_module("megatron.core.datasets.utils", compile_helpers=lambda: None)
    register_module("ray", init=capture)
    sys.path.insert(0, str(SFT))
    sys.argv = sys.argv[2:]
    runpy.run_path(str(SFT / sys.argv[0]), run_name="__main__")


class SFTPaths(unittest.TestCase):
    def setUp(self):
        space = tempfile.TemporaryDirectory(prefix="sft site ")
        self.addCleanup(space.cleanup)
        self.site = Path(space.name)
        self.log = self.site / "invocations.jsonl"
        self.probe = self.site / "record call.py"
        self.probe.write_text(PROBE)
        self.env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "HOME": str(self.site),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def executable(self, name, kind):
        path = self.site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        command = shlex.join([sys.executable, str(self.probe), kind, str(self.log)])
        path.write_text('#!/bin/sh\nexec ' + command + ' "$@"\n')
        path.chmod(0o755)
        return path

    def call(self, *args, **env):
        result = subprocess.run([str(a) for a in args], text=True, capture_output=True,
                                env={**self.env, **env}, cwd=self.site, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def invocations(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def h800(self):
        runtime = self.site / "GPU runtime"
        (runtime / "mcore_fast/lib/python3.13/site-packages").mkdir(parents=True)
        (runtime / "cairo").mkdir()
        exe = self.executable("site tools/custom learner", "learner")
        self.env.update(V2C_LEARNER_RUNTIME=str(runtime),
                        V2C_LEARNER_PYTHON=str(exe),
                        V2C_RL_DEPENDENCIES=str(self.site / "external checkouts"),
                        V2C_CUDA_COMPAT=str(self.site / "cuda compatibility"))
        return runtime, exe

    def test_h800_preparation_and_training_dispatch(self):
        runtime, exe = self.h800()
        for fast, mode, length in [(True, "think", 262144), (False, "no_think", 163840)]:
            with self.subTest(fast=fast, mode=mode):
                (self.site / "training manifest.json").write_text(json.dumps(
                    {"mode": mode, "steps_per_epoch": 13}))
                campaign = self.site / f"campaign {mode}"
                model = self.site / f"model {mode}"
                self.call("bash", SCRIPTS / "prepare_sft.sh",
                          "--model", model.name, "--manifest", "training manifest.json",
                          "--output", campaign.name, "--nodes", 3, "--seq-len", length,
                          "--fast-sft" if fast else "--no-fast-sft")
                cfg = json.loads((campaign / "configs/sft.json").read_text())
                self.assertEqual(cfg["fulltrace_dataset"], str(self.site / "training manifest.json"))
                self.assertEqual(cfg["data"]["train"]["data_path"], cfg["fulltrace_dataset"])
                self.assertEqual(cfg["policy"]["model_name"], str(model))
                self.assertEqual(cfg["policy"]["reference_model_name"], str(model))
                self.assertEqual(cfg["policy"]["tokenizer"]["name"], str(model))
                self.assertEqual(cfg["policy"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"], fast)
                self.assertEqual(cfg["policy"]["max_total_sequence_length"], length)
                self.assertEqual(cfg["checkpointing"]["checkpoint_dir"], str(campaign / "checkpoints"))
                self.assertEqual(cfg["logger"]["log_dir"], str(campaign / "logs"))
                self.assertEqual(cfg["cluster"]["num_nodes"], 3)
                self.assertEqual(cfg["fulltrace_runtime"], str(runtime))
                self.assertEqual(cfg["policy"]["worker_extension_cls_fqn"],
                                 "fast_sft_worker.FastSFTGPUWorker" if fast else "gpu_worker.FullTraceGPUWorker")
                options = ["--campaign", campaign.name, "--runtime-id", "491", "--resume-step", "7",
                           "--target-steps", "7", "--export-only"]
                self.call("bash", SCRIPTS / "train_sft.sh", "--backend", "h800", *options)
                call = self.invocations()[-1]
                self.assertEqual(call["args"], ["-u", str(SFT / "gpu_launch.py"), *options])
                self.assertEqual(call["env"]["V2C_LEARNER_PYTHON"], str(exe))
                self.assertIn(str(self.site / "external checkouts/Gym-workspace/Gym"),
                              call["env"]["PYTHONPATH"].split(os.pathsep))
                self.assertEqual(call["env"]["FONTCONFIG_PATH"], str(runtime / "cairo"))
                self.assertIn(str(self.site / "cuda compatibility"),
                              call["env"]["LD_LIBRARY_PATH"].split(os.pathsep))

    def ppu(self):
        profile = json.loads((SFT / "configs/deployment_ppu_medium_stream8.json").read_text())
        for key in ("data_root", "output_root", "student", "model_cache_root",
                    "pretrained_conversion_cache", "runtime", "dataset_helper_cache_root"):
            profile[key] = str(self.site / (key + " alternate"))
        (Path(profile["pretrained_conversion_cache"]) / "nemo_rl").mkdir(parents=True)
        profile.update(uv=str(self.executable("tool kit/uv", "uv")),
                       cpu_python=str(self.executable("tool kit/cpu python", "cpu")),
                       socket_ifname="test_net_7", collective_channels=4)
        dep = self.site / "deployment profile.json"
        dep.write_text(json.dumps(profile))
        self.env.update(V2C_SFT_DEPLOYMENT=dep.name, JOB_ID="19")
        return profile

    def test_ppu_config_and_launch(self):
        profile = self.ppu()
        for mode in ("think", "no_think"):
            with self.subTest(mode=mode):
                data_dir = Path(profile["data_root"]) / "data" / mode
                data_dir.mkdir(parents=True)
                (data_dir / "manifest.json").write_text(json.dumps(
                    {"mode": mode, "batch_size": 64, "steps_per_epoch": 213}))
                cfg = json.loads(self.call(ROOT / "v2c", "sft", "config", mode))
                self.assertEqual(cfg["policy"]["model_name"], profile["student"])
                self.assertEqual(cfg["policy"]["tokenizer"]["name"], profile["student"])
                self.assertEqual(cfg["data"]["train"]["data_path"], str(data_dir))
                self.assertEqual(cfg["policy"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"],
                                 mode == "think")
                call = self.invocations()[-1]
                self.assertEqual(call["kind"], "cpu")
                self.assertIn(str(SFT / "cli.py"), call["args"])
                self.call("bash", SCRIPTS / "train_sft.sh", "--backend", "ppu", mode)
                call = self.invocations()[-1]
                learner = str(Path(profile["runtime"]) / "learner/bin/python")
                self.assertEqual(call["args"], ["run", "--no-project", "--offline", "--python", learner,
                                                "python", "-B", "-u", str(SFT / "launch.py"), "--entry", "sft"])
                self.assertEqual(call["cwd"], str(Path(profile["output_root"]) / mode / "job_19"))
                self.assertTrue(any(r["kind"] == "cpu" and str(SFT / "settings.py") in r["args"]
                                    for r in self.invocations()))
                expected = {
                    "V2C_SFT_MODE": mode, "V2C_SFT_DEPLOYMENT": str(self.site / "deployment profile.json"),
                    "V2C_SFT_DATA_ROOT": profile["data_root"], "V2C_MODEL_PATH": profile["student"],
                    "V2C_MTP_CONVERSION_ROOT": str(Path(profile["model_cache_root"]) / mode / "mtp13"),
                    "V2C_DATASET_HELPER_CACHE": profile["dataset_helper_cache_root"],
                    "V2C_CP_KV_TRANSPORT": "paired_synchronous", "V2C_TE_SP_COMPLETION_SCOPE": "stream",
                    "BLENDER_LEARNER_PYTHON": learner, "NCCL_MIN_NCHANNELS": "4",
                    "BLENDER_GYM_PYTHON": str(Path(profile["runtime"]) / "gym/bin/python"),
                    "BLENDER_SC_BASE_MODEL_CACHE": profile["pretrained_conversion_cache"],
                    "NCCL_SOCKET_IFNAME": "test_net_7",
                }
                for key, value in expected.items():
                    self.assertEqual(call["env"][key], value, key)

    def test_ppu_prepare_uses_callers_paths(self):
        self.ppu()
        source = self.site / "source split"
        for mode in ("think", "no_think"):
            (source / "data" / mode).mkdir(parents=True)
            (source / "data" / mode / "manifest.json").write_text("{}")
        (source / "inputs").mkdir()
        (source / "inputs/catalogue.json").write_text('{"rows": {}, "task_counts": {}}')
        self.call(ROOT / "v2c", "sft", "prepare", "--source-root", source.name,
                  "--output-root", "approved volume/new overlays", "--data-volume", "approved volume",
                  "--workers", 1, "--limit", 1)
        report = json.loads((self.site / "approved volume/new overlays/report.json").read_text())
        self.assertEqual(report["source_root"], str(source))
        self.assertEqual(report["output_root"], str(self.site / "approved volume/new overlays"))


    def test_ppu_prepare_requires_an_explicit_output_volume(self):
        self.ppu()
        result = subprocess.run([ROOT / "v2c", "sft", "prepare", "--source-root", "source",
                                 "--output-root", "destination"], cwd=self.site, env=self.env,
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--data-volume", result.stderr)
        self.assertFalse((self.site / "destination").exists())

    def test_ppu_prepare_rejects_output_outside_volume(self):
        self.ppu()
        result = subprocess.run([ROOT / "v2c", "sft", "prepare", "--source-root", "source",
                                 "--output-root", "outside", "--data-volume", "permitted"],
                                cwd=self.site, env=self.env, capture_output=True, text=True, timeout=45)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Choose a new data-volume output", result.stderr)
        self.assertFalse((self.site / "outside").exists())

    def test_trajectory_paths_survive_encoder_and_corpus_workdirs(self):
        # Exercise both command parsers, receipt writers and the downstream seal.
        # Stub tokenization/tensor serialization at the numerical boundary.
        import hashlib
        import runpy
        from unittest.mock import MagicMock, patch

        previous_cwd = Path.cwd()
        self.addCleanup(os.chdir, previous_cwd)
        os.chdir(self.site)
        with patch.object(sys, "path", [str(SFT), *sys.path]):
            import fulltrace_encode as encoder
            import fulltrace_corpus as corpus

        source = self.site / "sample data"
        source.mkdir()
        ident = hashlib.sha256(str(source.resolve()).encode()).hexdigest()
        exported = self.site / "trace export"
        (exported / "records").mkdir(parents=True)
        record = exported / "records" / (ident + ".json")
        record.write_text(json.dumps({"id": ident, "task_key": "image", "audit": {"id": ident}}))
        original = self.site / "input.json"
        original.write_text(json.dumps({"records": [{"source_sample": str(source), "source_id": "1",
                                                    "task_key": "image"}]}))
        args = ["fulltrace_data.py", "--output", exported.name, "--input-manifest", original.name]
        # A previously materialized episode follows the real cached-export branch.
        with patch.object(sys, "argv", args):
            runpy.run_path(str(SFT / args[0]), run_name="__main__")
        export_file = exported / "export_manifest.json"
        self.assertEqual(json.loads(export_file.read_text())["records"][0]["record"], str(record))

        model = self.site / "model for encoding"
        model.mkdir()
        encoded = self.site / "encoded data"
        mock_pool = MagicMock()
        mock_pool.return_value.__enter__.return_value.map.side_effect = map
        stats = dict(sequence_tokens=9, supervised_tokens=3, supervision_revision=encoder.POLICY,
                     native_finish_turns_supervised=1, targets_truncated=False,
                     length_terminated_turns_without_synthetic_eos=0)
        torch = MagicMock()
        torch.save.side_effect = lambda _value, stream: stream.write(b"test tensor")
        args = ["fulltrace_encode.py", "--export-manifest", str(export_file),
                "--output", encoded.name, "--model", model.name, "--workers", "1"]
        with (patch.dict(sys.modules, {"transformers": type("Version", (), {"__version__": "test"}),
                                      "torch": torch}), patch.object(sys, "argv", args),
              patch.object(encoder, "ProcessPoolExecutor", mock_pool),
              patch.object(encoder, "encode", return_value={"statistics": stats, "template_sha256": "test"})):
            encoder.main()
        self.assertEqual(mock_pool.call_args.kwargs["initargs"], (str(model),))
        elsewhere = self.site / "sealing directory"
        elsewhere.mkdir()
        os.chdir(elsewhere)
        args = ["fulltrace_corpus.py", "--export-manifest", os.path.relpath(export_file),
                "--encoded", str(encoded), "--output", "sealed data"]
        with patch.object(sys, "argv", args):
            corpus.main()
        for mode in ("think", "no_think"):
            manifest = json.loads((elsewhere / "sealed data" / mode / "manifest.json").read_text())
            row = manifest["rows"][ident]
            self.assertEqual(row["source_record"], str(record))
            self.assertEqual(manifest["source_export_manifest"], str(export_file))
            self.assertTrue(Path(row["file"]).is_absolute())
            self.assertEqual(Path(row["file"]).read_bytes(), b"test tensor")


    def test_h800_driver_selects_external_ray_worker(self):
        _, exe = self.h800()
        campaign = self.site / "training job"
        data = self.site / "sealed manifest.json"
        data.write_text(json.dumps({"mode": "think", "steps_per_epoch": 1,
                                    "unique_samples": 1, "rows": {"a": {}}, "order": ["a"] * 64,
                                    "batch_size": 64, "real_presentations": 1, "padding": 63,
                                    "complete": True,
                                    "supervision_revision": "complete_native_outputs_and_finish_v1"}))
        model = self.site / "policy weights"
        self.call("bash", SCRIPTS / "prepare_sft.sh", "--manifest", data, "--output", campaign,
                  "--model", model)
        receipt = json.loads(self.call(sys.executable, __file__, "--inspect-driver", "gpu_driver.py",
                                       "--campaign", campaign, "--ray-address", "ray.test:18010"))
        self.assertEqual(receipt["address"], "ray.test:18010")
        self.assertEqual(receipt["registry"], {"fast_sft_worker.FastSFTGPUWorker": str(exe)})
        self.assertEqual(receipt["env"]["V2C_SFT_MANIFEST"], str(data))
        self.assertEqual(receipt["env"]["V2C_MODEL_PATH"], str(model))
        self.assertEqual(receipt["env"]["BLENDER_RUN_ROOT"], str(campaign))

    def test_ppu_driver_selects_external_ray_worker(self):
        profile = self.ppu()
        data = Path(profile["data_root"]) / "data"
        (data / "think").mkdir(parents=True)
        (data / "READY.json").write_text(json.dumps({"batching": {"think": {}}}))
        (data / "think/manifest.json").write_text(json.dumps({
            "mode": "think", "batch_size": 64, "steps_per_epoch": 213,
            "unique_samples": profile["expected_samples"], "order": [], "rows": {},
            "supervision_revision": profile["supervision_policy"], "selection_identity": "probe",
            "source_manifest_sha256": "probe", "padding": 0, "max_sequence_length": 163840}))
        learner = str(Path(profile["runtime"]) / "learner/bin/python")
        job = Path(profile["output_root"]) / "think/job_19"
        receipt = json.loads(self.call(sys.executable, __file__, "--inspect-driver", "sft_train.py",
                                       "--ray-address", "ray.test:18011", V2C_SFT_MODE="think",
                                       BLENDER_LEARNER_PYTHON=learner, BLENDER_RUN_ROOT=str(job),
                                       V2C_MODEL_PATH=profile["student"]))
        self.assertEqual(receipt["address"], "ray.test:18011")
        self.assertEqual(receipt["registry"], {"fast_worker.FastSFTWorker": learner})
        identity = json.loads((job / "identity.json").read_text())
        self.assertEqual(identity["student"], profile["student"])
        self.assertEqual(identity["config"]["data"]["train"]["data_path"], str(data / "think"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--inspect-driver"]:
        inspect_driver_registration()
    else:
        unittest.main()
