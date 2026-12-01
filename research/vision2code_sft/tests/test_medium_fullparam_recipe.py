# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify full-parameter medium-thinking SFT recipes (H800 160k/256k + PPU SDK22)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from fulltrace_recipe import (
    DEFAULT_MODEL,
    DEFAULT_TEMPLATE,
    TEMPLATE_160K,
    TEMPLATE_256K,
    configuration,
)
from settings import PROJECT, load_deployment


class MediumFullParamRecipeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = {
            "mode": "think_medium",
            "batch_size": 64,
            "steps_per_epoch": 120,
            "unique_samples": 7680,
            "padded_samples": 7680,
        }

    def test_default_template_is_160k_fullparam_medium(self) -> None:
        self.assertEqual(DEFAULT_TEMPLATE, TEMPLATE_160K)
        self.assertTrue(TEMPLATE_160K.exists())
        self.assertTrue(TEMPLATE_256K.exists())

    def test_h800_160k_and_256k_fullparam_recipes(self) -> None:
        cases = [
            (TEMPLATE_160K, 163840),
            (TEMPLATE_256K, 262144),
        ]
        for template, expected_seq_len in cases:
            with self.subTest(template=template.name), tempfile.TemporaryDirectory() as tmp:
                manifest_path = Path(tmp) / "manifest.json"
                manifest_path.write_text(json.dumps(self.manifest))
                campaign = Path(tmp) / "campaign"
                cfg = configuration(
                    template,
                    manifest_path,
                    campaign,
                    nodes=16,
                    model_path=DEFAULT_MODEL,
                )
                policy = cfg["policy"]
                megatron = policy["megatron_cfg"]
                self.assertFalse(megatron["peft"]["enabled"])
                self.assertFalse(policy["automodel_cfg"]["lora_cfg"]["enabled"])
                self.assertEqual(megatron["mtp_num_layers"], 3)
                self.assertEqual(megatron["tensor_model_parallel_size"], 4)
                self.assertEqual(megatron["pipeline_model_parallel_size"], 2)
                self.assertEqual(megatron["context_parallel_size"], 2)
                self.assertTrue(megatron["optimizer"]["bf16"])
                self.assertFalse(megatron["optimizer"]["fp16"])
                self.assertEqual(megatron["optimizer"]["params_dtype"], "bfloat16")
                self.assertTrue(
                    megatron["distributed_data_parallel_config"]["grad_reduce_in_fp32"]
                )
                self.assertEqual(
                    policy["worker_extension_cls_fqn"],
                    "fast_sft_worker.FastSFTGPUWorker",
                )
                self.assertEqual(policy["max_total_sequence_length"], expected_seq_len)
                self.assertEqual(cfg["data"]["max_input_seq_length"], expected_seq_len)
                kw = policy["tokenizer"]["chat_template_kwargs"]
                self.assertTrue(kw["enable_thinking"])
                self.assertTrue(kw["preserve_thinking"])
                self.assertEqual(kw["reasoning_effort"], "medium")

    def test_lora_template_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_template = Path(tmp) / "bad_lora.yaml"
            raw = yaml.safe_load(TEMPLATE_160K.read_text())
            raw["policy"]["megatron_cfg"]["peft"]["enabled"] = True
            bad_template.write_text(yaml.safe_dump(raw))
            manifest_path = Path(tmp) / "manifest.json"
            manifest_path.write_text(json.dumps(self.manifest))
            with self.assertRaisesRegex(ValueError, "Full-parameter SFT is required"):
                configuration(
                    bad_template,
                    manifest_path,
                    Path(tmp) / "campaign",
                )

    def test_ppu_medium_stream8_deployment_loads(self) -> None:
        ppu_path = PROJECT / "configs/deployment_ppu_medium_stream8.json"
        self.assertTrue(ppu_path.exists())
        with patch.dict(os.environ, {"V2C_SFT_DEPLOYMENT": str(ppu_path)}):
            dep = load_deployment()
        self.assertEqual(dep.collective_channels, 8)
        self.assertEqual(dep.activation_gather_completion, "stream")
        self.assertEqual(dep.context_kv_transport, "paired_synchronous")
        self.assertTrue(dep.progress_observations)
        self.assertIn("think", dep.manifest_sha256)


if __name__ == "__main__":
    unittest.main()
