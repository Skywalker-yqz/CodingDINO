"""Zero-loss DP padding and resumed optimizer cursors in gradient audits."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from mtp_runtime import collect_after_step


def worker(local_targets):
    model = torch.nn.Module()
    model.mtp = torch.nn.Linear(2, 2, bias=False)
    model.mtp.weight.main_grad = torch.zeros_like(model.mtp.weight)
    return SimpleNamespace(
        model=model,
        rank=100,
        cfg={"train_global_batch_size": 64},
        scheduler=SimpleNamespace(num_steps=256),
        _mtp_local_counts=torch.tensor([local_targets] * 4),
        _mtp_global_counts=torch.tensor([205125] * 4),
    )


class GradientReceiptsTest(unittest.TestCase):
    def test_zero_target_dp_shard_uses_restored_global_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {"BLENDER_RUN_ROOT": temporary}):
                collect_after_step(worker(0))
            receipt = json.loads(
                (Path(temporary) / "mtp_gradients/rank_100_step_4.json").read_text()
            )
            self.assertTrue(receipt["passed"])
            self.assertEqual(receipt["global_step"], 4)
            self.assertEqual(receipt["squared_norm"], 0)
            self.assertEqual(receipt["local_batch_target_counts"], [0] * 4)

    def test_supervised_mtp_shard_still_requires_nonzero_gradients(self):
        with self.assertRaisesRegex(ValueError, "all its gradients are zero"):
            collect_after_step(worker(10))

    def test_lora_audit_checks_adapters_without_requiring_frozen_base_gradients(self):
        sample = worker(10)
        sample.model.mtp.weight.requires_grad_(False)
        sample.model.mtp.adapter = torch.nn.Linear(2, 2, bias=False)
        sample.model.mtp.adapter.weight.main_grad = torch.ones(2, 2)
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {"BLENDER_RUN_ROOT": temporary}):
                collect_after_step(sample)
            receipt = json.loads(
                (Path(temporary) / "mtp_gradients/rank_100_step_4.json").read_text()
            )
            self.assertTrue(receipt["passed"])
            self.assertEqual(receipt["squared_norm"], 4.0)


if __name__ == "__main__":
    unittest.main()
