# SPDX-License-Identifier: Apache-2.0
"""Learner-environment validation of all 12 Vision2Code RL presets against NeMo-RL SingleController & Score Centering."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from vision2code_agentic_rl.paths import PROJECT_ROOT
from vision2code_agentic_rl.rewards.depth import DepthConfig
from vision2code_agentic_rl.training.config import validate_async_settings
from vision2code_agentic_rl.training.rl_config import load_rl_settings, prepare_rl


class TestLearnerScoreCenteringConfigs(unittest.TestCase):
    def test_all_12_presets_pass_nemo_rl_single_controller_validation(self) -> None:
        presets = sorted((PROJECT_ROOT / "configs/rl").glob("*.yaml"))
        self.assertEqual(len(presets), 12)
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"mtp.layers.0.weight": "m.safetensors"}})
            )
            (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))

            data_dir = tmp_path / "v21_data/release"
            data_dir.mkdir(parents=True)
            train_jsonl = data_dir / "train.jsonl"
            train_jsonl.write_text('{"sample_id": "t0", "task_group": "img2svg"}\n')
            train_sha = hashlib.sha256(train_jsonl.read_bytes()).hexdigest()
            (data_dir / "manifest.json").write_text(
                json.dumps({"records": 4000, "train_sha256": train_sha})
            )

            val_dir = tmp_path / "v21_data/validation128"
            val_dir.mkdir(parents=True)
            val_jsonl = val_dir / "validation.jsonl"
            val_jsonl.write_text(
                "\n".join(
                    json.dumps({"sample_id": f"v{i}", "task_group": "img2svg"})
                    for i in range(128)
                )
                + "\n"
            )
            val_sha = hashlib.sha256(val_jsonl.read_bytes()).hexdigest()
            (val_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "records": 128,
                        "validation_sha256": val_sha,
                        "training_sha256": train_sha,
                        "task_counts": {"img2svg": 128},
                    }
                )
            )

            dinov2_dir = tmp_path / "dinov2"
            dinov2_dir.mkdir()
            (dinov2_dir / "config.json").write_text(
                json.dumps(
                    {"model_type": "dinov2", "hidden_size": 1024, "num_hidden_layers": 24}
                )
            )
            dinov3_dir = tmp_path / "dinov3"
            dinov3_dir.mkdir()
            (dinov3_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "dinov3_vit",
                        "hidden_size": 1024,
                        "num_hidden_layers": 24,
                        "patch_size": 16,
                    }
                )
            )
            depth_dir = tmp_path / "depth"
            depth_dir.mkdir()
            (depth_dir / "config.json").write_text(
                json.dumps({"model_type": "depth_anything"})
            )
            (depth_dir / "preprocessor_config.json").write_text(
                json.dumps({"image_processor_type": "DPTImageProcessor"})
            )
            (depth_dir / "model.safetensors").write_bytes(b"weights")

            for preset in presets:
                with self.subTest(preset=preset.stem):
                    settings = load_rl_settings(preset)
                    reward_cfg = settings.reward_config
                    if reward_cfg.dinov3_model is not None:
                        reward_cfg = reward_cfg.model_copy(
                            update={"dinov3_model": dinov3_dir}
                        )
                    if reward_cfg.depth is not None:
                        reward_cfg = reward_cfg.model_copy(
                            update={"depth": DepthConfig(model=depth_dir, batch_size=32)}
                        )
                    patched = settings.model_copy(
                        update={
                            "model": model_dir,
                            "data": data_dir,
                            "evaluation_data": val_dir,
                            "dino_model": dinov2_dir,
                            "reward_config": reward_cfg,
                        }
                    )
                    resolved = prepare_rl(patched, tmp_path / f"c_{preset.stem}")
                    validate_async_settings(resolved)
                    self.assertTrue(resolved["loss_fn"]["score_centering"])
                    self.assertEqual(
                        resolved["policy"]["max_total_sequence_length"], 163840
                    )


if __name__ == "__main__":
    unittest.main()
