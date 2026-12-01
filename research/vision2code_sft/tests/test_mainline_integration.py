"""Regression tests: resolved PPU config, native supervision policy, and single NeMo source."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from recipe import configuration_dict
from settings import PROJECT, REPOSITORY, load_deployment


def canonical_config(value):
    value = json.loads(json.dumps(value))
    value["policy"]["model_name"] = "<student>"
    value["policy"]["tokenizer"]["name"] = "<student>"
    value["data"]["train"]["data_path"] = "<split>"
    value["logger"]["log_dir"] = "<run>/logs"
    value["checkpointing"]["checkpoint_dir"] = "<run>/checkpoints"
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _sample_manifest(mode: str) -> dict:
    return {
        "mode": mode,
        "batch_size": 64,
        "steps_per_epoch": 213,
        "unique_samples": 13577,
        "padding": 55,
        "supervision_revision": "all_native_llm_outputs_v1",
        "order": ["s0", "s1"],
        "rows": ["s0", "s1"],
    }


class MainlineIntegrationTests(unittest.TestCase):
    def test_both_configs_match_running_release(self):
        deployment = load_deployment()
        expected = json.loads(
            (PROJECT / "tests/fixtures/current_config_digests.json").read_text()
        )
        for mode in ("think", "no_think"):
            with self.subTest(mode=mode):
                manifest = _sample_manifest(mode)
                actual = configuration_dict(
                    deployment.output_root / mode / "test", manifest
                )
                self.assertEqual(actual["policy"]["model_name"], str(deployment.student))
                self.assertEqual(actual["policy"]["tokenizer"]["name"], str(deployment.student))
                self.assertEqual(actual["data"]["train"]["data_path"], str(deployment.data_root / "data" / mode))
                self.assertEqual(expected[mode], canonical_config(actual))

    def test_shuffle_and_mask_manifest_pinned(self):
        import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sft_data"
            out = Path(tmp) / "sft_out"
            digests = {}
            for mode in ("think", "no_think"):
                m_dir = root / "data" / mode
                m_dir.mkdir(parents=True)
                content = json.dumps(_sample_manifest(mode), sort_keys=True).encode()
                (m_dir / "manifest.json").write_bytes(content)
                digests[mode] = hashlib.sha256(content).hexdigest()
            (root / "data/READY.json").write_text(
                json.dumps({"manifest_sha256": digests})
            )
            cfg = load_deployment().model_dump(mode="json")
            cfg["data_root"] = str(root)
            cfg["output_root"] = str(out)
            cfg["manifest_sha256"] = digests
            dep_path = Path(tmp) / "dep.json"
            dep_path.write_text(json.dumps(cfg))
            with (
                patch.dict(os.environ, V2C_SFT_DEPLOYMENT=str(dep_path)),
                patch.object(prepare, "ROOT", root),
            ):
                prepare.publish()

    def test_wrong_horizon_rejected_before_optimizer(self):
        c = load_deployment()
        manifest = _sample_manifest("think")
        manifest["steps_per_epoch"] += 1
        with self.assertRaisesRegex(ValueError, "horizon"):
            configuration_dict(c.output_root / "test", manifest)

    def test_outputs_cannot_overwrite_inputs(self):
        cfg = load_deployment().model_dump(mode="json")
        cfg["output_root"] = cfg["data_root"]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "invalid.json"
            path.write_text(json.dumps(cfg))
            with patch.dict(os.environ, V2C_SFT_DEPLOYMENT=str(path)):
                with self.assertRaisesRegex(ValueError, "separate"):
                    load_deployment()

    def test_one_nemo_source(self):
        self.assertEqual((PROJECT / "compat/sdk22/nemo_rl").resolve(), REPOSITORY)
        import nemo_rl.algorithms

        self.assertTrue(
            Path(nemo_rl.algorithms.__file__).resolve().is_relative_to(REPOSITORY)
        )


if __name__ == "__main__":
    unittest.main()
