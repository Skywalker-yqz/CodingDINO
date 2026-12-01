# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Completed SFT updates must not wait for per-rank performance files."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch


class PerformanceReturnTest(unittest.TestCase):
    def test_worker_returns_metrics_when_shared_file_access_is_unavailable(
        self,
    ) -> None:
        expected = {
            "global_loss": torch.tensor([0.2]),
            "grad_norm": torch.tensor([0.1]),
            "all_mb_metrics": {"num_unmasked_tokens": [31]},
        }
        base_train = Mock(return_value=expected)

        class BaseWorker:
            def train(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                return base_train(*args, **kwargs)

        mtp = SimpleNamespace(
            clear_step=Mock(), collect_after_step=Mock(), prepare_step=Mock()
        )
        modules = {
            "ray": SimpleNamespace(remote=lambda cls: cls),
            "nemo_rl.models.policy.workers.megatron_policy_worker": SimpleNamespace(
                MegatronPolicyWorkerImpl=BaseWorker
            ),
            "mtp_runtime": mtp,
        }
        spec = importlib.util.spec_from_file_location(
            "fast_sft_performance_test_worker",
            Path(__file__).parents[1] / "fast_sft_worker.py",
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
            worker = object.__new__(module.FastSFTGPUWorker)
            worker.vision_cache = SimpleNamespace(materialize=Mock())
            worker.mtp_enabled = False
            worker.rank = 7
            worker.scheduler = SimpleNamespace(num_steps=3200)
            worker.cfg = {"train_global_batch_size": 64}
            data = object()
            with (
                patch.object(Path, "open", side_effect=AssertionError("shared I/O")),
                patch.object(Path, "mkdir", side_effect=AssertionError("shared I/O")),
                patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=1024),
                patch.object(torch.cuda, "max_memory_reserved", return_value=2048),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(total_memory=8192),
                ),
            ):
                result = worker.train(data=data, gbs=64)
        self.assertIs(result, expected)
        self.assertEqual(result["all_mb_metrics"], {"num_unmasked_tokens": [31]})
        base_train.assert_called_once_with(data=data, gbs=64)
        worker.vision_cache.materialize.assert_called_once_with(data)
        mtp.prepare_step.assert_not_called()
        mtp.collect_after_step.assert_not_called()
        mtp.clear_step.assert_not_called()
        performance = result["sft_performance"]
        self.assertEqual(performance["rank"], 7)
        self.assertEqual(performance["step"], 50)
        self.assertEqual(performance["peak_allocated_bytes"], 1024)
        self.assertEqual(performance["peak_reserved_bytes"], 2048)
        self.assertEqual(performance["total_device_bytes"], 8192)
        self.assertGreaterEqual(
            performance["worker_seconds"], performance["vision_materialize_seconds"]
        )

    def test_policy_preserves_all_rank_records_and_keeps_loss_metrics_separate(
        self,
    ) -> None:
        # Policy dispatch has optional framework dependencies, unlike the worker stub.
        from nemo_rl.models.policy.lm_policy import Policy

        for with_performance in (False, True):
            with self.subTest(with_performance=with_performance):
                records = []
                for rank in range(128):
                    record = {
                        "global_loss": torch.tensor([0.2]),
                        "grad_norm": torch.tensor([0.1]),
                        "all_mb_metrics": {"num_unmasked_tokens": [31]},
                    }
                    if with_performance:
                        record["sft_performance"] = {"rank": rank, "step": 50}
                    records.append(record)
                policy = object.__new__(Policy)
                policy.cfg = {
                    "train_global_batch_size": 64,
                    "train_micro_batch_size": 1,
                }
                policy.flops_tracker = None
                policy._shard_for_train = Mock(return_value=[])
                policy._report_sharded_payload = Mock()
                policy.worker_group = SimpleNamespace(
                    run_all_workers_sharded_data=Mock(return_value=[]),
                    get_all_worker_results=Mock(return_value=records),
                    shutdown=Mock(return_value=True),
                )
                result = policy.train({}, Mock())
                self.assertIs(result["loss"], records[0]["global_loss"])
                self.assertEqual(
                    result["all_mb_metrics"], {"num_unmasked_tokens": [31] * 128}
                )
                if with_performance:
                    self.assertEqual(
                        result["sft_performance"],
                        [{"rank": rank, "step": 50} for rank in range(128)],
                    )
                else:
                    self.assertNotIn("sft_performance", result)


if __name__ == "__main__":
    unittest.main()
