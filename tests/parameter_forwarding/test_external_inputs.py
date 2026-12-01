"""Test site-supplied inputs at the legacy benchmark and sandbox boundaries."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "research/vision2code_bench"


class ExternalInputs(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="external inputs ")
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name)

    def test_legacy_prepare_freezes_cli_profiles(self):
        # Stand in for the historical checkout, which is distributed separately.
        checkout = self.site / "historical checkout"
        old_project = checkout / "research/svg_agentic_rl"
        for dirname in ["configs", "scripts"]:
            (old_project / dirname).mkdir(parents=True)
        (old_project / "configs/placeholder").touch()
        recorder = old_project / "scripts/agent.sh"
        recorder.write_text(
            'printf "%s\\n" "$3" "$4" "$V2C_DINOV2_LARGE" "$V2C_DINOV3_LARGE" > "$5"\n'
        )
        gym = checkout / "3rdparty/Gym-workspace/Gym"
        (gym / "nemo_gym").mkdir(parents=True)
        (checkout / "nemo_rl").mkdir()
        for name in ["nemo_rl/__init__.py", "pyproject.toml", "uv.lock"]:
            (checkout / name).touch()
        for command in [
            ["init", "-q"], ["add", "."],
            ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
             "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"],
        ]:
            subprocess.run(["git", *command], cwd=checkout, check=True)
        config = json.loads((BENCH / "configs/local.example.json").read_text())
        config = {k: str(self.site / k) for k in config}
        config["nemo_rl"] = str(checkout)
        configs = {"site.json": config, "harness.json": {"shell_base": str(self.site / "shell")},
                   "launcher.json": {"scoring_python": str(self.site / "score python")}}
        for name, obj in configs.items():
            (self.site / name).write_text(json.dumps(obj))
        output = self.site / "frozen campaign"
        subprocess.run([
            sys.executable, "-B", str(BENCH / "scripts/prepare_run.py"),
            "--kind", "videos", "--output", output, "--model", "model id",
            "--endpoint", "http://127.0.0.1:9123/v1", "--no-thinking",
            "--config", "site.json", "--harness-config", "harness.json",
            "--launch-config", "launcher.json",
        ], cwd=self.site, check=True, capture_output=True)
        launch = json.loads((output / "launch.json").read_text())
        self.assertEqual(launch["scoring_python"], str(self.site / "score python"))
        self.assertEqual(launch["data_root"], config["data_root"])
        self.assertEqual(launch["endpoint"], "http://127.0.0.1:9123/v1")
        self.assertEqual(launch["model"], "model id")
        self.assertEqual(json.loads((output / "harness.json").read_text())["shell_base"],
                         str(self.site / "shell"))
        self.assertEqual((output / "cohort.json").read_text().splitlines(), [
            config["data_root"], str(output / "source/RL/research/svg_agentic_rl/configs/vision2code_harness_v2_benchmarks.yaml"),
            config["dinov2_large"], config["dinov3_large"],
        ])

    def test_historical_controller_and_observer_receive_same_python(self):
        script = BENCH / "scripts/train_medium_after_evaluation.py"
        evaluation = self.site / "completed campaign"
        evaluation.mkdir()
        (evaluation / "plan.json").write_text("{}")
        training = self.site / "training campaign"
        for d in ["pipeline", "checkpoint_observer"]:
            (training / "training" / d).mkdir(parents=True)
        python = str(self.site / "training python")
        probe = """
import runpy, sys
from unittest.mock import patch
sys.argv = sys.argv[1:]
main = runpy.run_path(sys.argv[0])['main']
with patch.dict(main.__globals__, evaluation_finished=lambda *_: {'passed': True}), patch('subprocess.Popen') as start:
    start.return_value.pid = 100
    main()
"""
        subprocess.run([sys.executable, "-B", "-c", probe, str(script), "--training-root", training,
                        "--evaluation-root", evaluation, "--training-python", python], check=True)
        receipts = training / "training/after_non_thinking_evaluation"
        for name, script_name in [("training_launcher.json", "train_fulltrace_campaign.py"),
                                  ("checkpoint_observer_launcher.json", "watch_fulltrace_checkpoints.py")]:
            argv = json.loads((receipts / name).read_text())["argv"]
            self.assertEqual(argv[argv.index("--python") + 1], python)
            self.assertEqual(Path(argv[-3]).name, script_name)
            self.assertEqual(argv[-2:], ["--root", str(training)])

    def test_identity_config_is_loaded_from_external_file(self):
        manifest = self.site / "sandbox identities.json"
        manifest.write_text(json.dumps({"pairs": [{"uid": 12345000, "gid": 12345000, "source": "history"}]}))
        lease_root = self.site / "leases"
        config = json.loads((ROOT / "nemo_rl_runtime/fixed_uid_gid_pool.json").read_text())
        config.update(manifest_path=str(manifest), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                      allowed_sources=["history"], lease_root=str(lease_root))
        cfg = self.site / "site policy.json"
        cfg.write_text(json.dumps(config))
        # Capture the constructor argument. This boundary requires no host accounts or privileges.
        probe = """
from unittest.mock import patch
from nemo_rl_runtime import uid_gid_pool as pool
with patch.object(pool,'IdentityPool') as ctor:
    pool.get_identity_pool()
    print(ctor.call_args.args[0].model_dump_json())
"""
        proc = subprocess.run([sys.executable, "-B", "-c", probe], cwd=self.site, env={
            **os.environ, "PYTHONPATH": str(ROOT), "NEMO_RL_UID_GID_POOL_CONFIG": str(cfg),
        }, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(proc.stdout), config)


if __name__ == "__main__":
    unittest.main()
