"""Exercise the public dispatcher across its working-directory change."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class DispatchPaths(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="v2c dispatch ")
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name)
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.site),
            "V2C_STATE_ROOT": "job state",
            "V2C_RL_DEPENDENCIES": "external deps",
            "V2C_AGENT_RUNTIME": "agent stack",
            "PYTHONPATH": "extra modules",
        }

    def launch(self, args, **env):
        proc = subprocess.run(
            [str(ROOT / "v2c"), *args], cwd=self.site,
            env={**self.env, **env}, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_agent_runtime_cache_and_import_paths(self):
        keys = ["TMPDIR", "XDG_CACHE_HOME", "UV_CACHE_DIR", "PYTHONPATH"]
        child = f"import os,json; print(json.dumps([os.environ[k] for k in {keys!r}]))"
        result = self.launch(["harness", "python", "--", "-c", child])
        for value, folder in zip(result[:3], ["tmp", "cache", "uv_cache"]):
            self.assertEqual(Path(value), self.site / "job state" / folder)
            self.assertTrue(Path(value).is_dir())
        for module in ["agent stack/OpenHands", "external deps/Gym-workspace/Gym", "extra modules"]:
            self.assertIn(str(self.site / module), result[3].split(os.pathsep))

    def test_worker_uses_caller_dependency_directory(self):
        child = ("import json; from vision2code_agentic_rl.paths import dependency_root; "
                 "print(json.dumps(str(dependency_root())))")
        result = self.launch(["python", "-c", child])
        self.assertEqual(Path(result), self.site / "external deps")

    def test_explicit_agent_python_survives_chdir(self):
        python = self.site / "bin with space" / "python"
        python.parent.mkdir()
        python.symlink_to(sys.executable)
        result = self.launch(
            ["python", "-c", "import json,sys; print(json.dumps(sys.argv[1:]))",
             "target with spaces", "--tag=a b"],
            V2C_AGENT_PYTHON="./bin with space/python", V2C_UV_BIN="no-such-uv",
        )
        self.assertEqual(result, ["target with spaces", "--tag=a b"])

    def test_uv_and_python_paths_reach_harness_child(self):
        uv = self.site / "bin tools" / "uv"
        uv.parent.mkdir()
        uv.write_text(
            "#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
        )
        uv.chmod(0o755)
        result = self.launch(
            ["harness", "python", "--", "-m", "some_module", "a b"],
            V2C_UV_BIN="./bin tools/uv", V2C_AGENT_PYTHON="./agent python/bin/python",
        )
        self.assertEqual(result, [
            "run", "--no-project", "--offline", "--python",
            str(self.site / "agent python/bin/python"),
            "python", "-B", "-m", "some_module", "a b",
        ])

    def test_sft_profile_crosses_output_directory_change(self):
        uv = self.site / "uv entry"
        uv.write_text(
            "#!/usr/bin/env python3\nimport json,os,sys\n"
            "print(json.dumps([os.getcwd(),os.environ['V2C_SFT_DEPLOYMENT'],sys.argv[1:]]))\n"
        )
        uv.chmod(0o755)
        profile = self.site / "profiles" / "ppu deployment.json"
        profile.parent.mkdir()
        output = self.site / "sft output"
        profile.write_text(json.dumps({
            "output_root": str(output), "uv": str(uv),
            "cpu_python": str(self.site / "cpu python"),
        }))
        result = self.launch(
            ["sft", "config", "think"], V2C_SFT_DEPLOYMENT="profiles/ppu deployment.json",
        )
        self.assertEqual(result, [str(output), str(profile), [
            "run", "--no-project", "--offline", "--python",
            str(self.site / "cpu python"), "python", "-B",
            str(ROOT / "research/vision2code_sft/cli.py"), "config", "think",
        ]])


if __name__ == "__main__":
    unittest.main()
