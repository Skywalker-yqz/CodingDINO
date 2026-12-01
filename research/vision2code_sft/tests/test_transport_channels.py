# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deployment compatibility and bounded collective-channel configuration."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from settings import Deployment, shell_environment


class TransportChannelsTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((PROJECT / "configs/deployment.json").read_text())

    def test_old_deployments_keep_one_channel(self):
        self.config.pop("collective_channels", None)
        self.assertEqual(Deployment.model_validate(self.config).collective_channels, 1)

    def test_supported_counts_are_explicit(self):
        for count in [1, 2, 4, 8]:
            with self.subTest(count=count):
                self.config["collective_channels"] = count
                self.assertEqual(Deployment.model_validate(self.config).collective_channels, count)

    def test_unsupported_counts_rejected(self):
        for count in [0, -1, 3, 16, "AUTO"]:
            with self.subTest(count=count):
                self.config["collective_channels"] = count
                with self.assertRaises(ValueError):
                    Deployment.model_validate(self.config)

    def test_transport_changes_only_explicit_channels(self):
        for count in [1, 2, 4, 8]:
            env = dict(os.environ, V2C_COLLECTIVE_CHANNELS=str(count),
                       V2C_TRANSPORT_PROFILE="socket", V2C_SOCKET_IFNAME="eth0",
                       BLENDER_RUN_ROOT="/opt/vision2code/profile-test")
            script = 'source "$1"; printf "%s %s %s %s %s %s" "$NCCL_MIN_NCHANNELS" "$NCCL_MAX_NCHANNELS" "$NCCL_IB_DISABLE" "$NCCL_NTHREADS" "$V2C_PARAM_GATHER_MAX_OUTPUT_BYTES" "$V2C_MTP_LOGIT_CHUNK"'
            proc = subprocess.run(["bash", "-euc", script, "test", str(PROJECT / "network_profile.sh")],
                                  env=env, text=True, capture_output=True, check=True)
            self.assertEqual(proc.stdout.split(), [str(count), str(count), "1", "64", "67108864", "1024"])

    def test_helper_cache_defaults_outside_task_runs(self):
        self.config.pop("dataset_helper_cache_root", None)
        deployment = Deployment.model_validate(self.config)
        with patch("settings.load_deployment", return_value=deployment), patch.dict(os.environ, {"V2C_SFT_MODE": "no_think"}):
            actual = shell_environment()["V2C_DATASET_HELPER_CACHE"]
        self.assertEqual(actual, str(deployment.output_root / "cache/dataset_helpers"))

    def test_helper_cache_explicit_shared_pool_survives_new_output(self):
        shared = "/opt/vision2code/shared/qualified-helper-cache"
        self.config["dataset_helper_cache_root"] = shared
        self.config["output_root"] = "/opt/vision2code/new-experiment"
        deployment = Deployment.model_validate(self.config)
        with patch("settings.load_deployment", return_value=deployment), patch.dict(os.environ, {"V2C_SFT_MODE": "no_think"}):
            actual = shell_environment()["V2C_DATASET_HELPER_CACHE"]
        self.assertEqual(actual, shared)

    def test_completion_scope_legacy_default_and_supported_values(self):
        self.config.pop("activation_gather_completion", None)
        self.assertEqual(Deployment.model_validate(self.config).activation_gather_completion, "device")
        for scope in ("device", "stream"):
            self.config["activation_gather_completion"] = scope
            deployment = Deployment.model_validate(self.config)
            with patch("settings.load_deployment", return_value=deployment), patch.dict(os.environ, {"V2C_SFT_MODE": "no_think"}):
                self.assertEqual(shell_environment()["V2C_TE_SP_COMPLETION_SCOPE"], scope)

    def test_unknown_completion_scope_rejected_by_schema(self):
        for scope in ("async", "none", None, 1):
            self.config["activation_gather_completion"] = scope
            with self.assertRaises(ValueError):
                Deployment.model_validate(self.config)

    def test_install_rejects_unknown_scope_before_gpu_imports(self):
        import te_sp_transport
        with patch.dict(os.environ, {"V2C_TE_SP_COMPLETION_SCOPE": "async"}):
            with self.assertRaises(ValueError):
                te_sp_transport.install()

    def test_cached_worker_cannot_silently_switch_scope(self):
        import te_sp_transport
        with patch.object(te_sp_transport, "_CONTRACT", {"completion_scope": "device"}), patch.dict(os.environ, {"V2C_TE_SP_COMPLETION_SCOPE": "stream"}):
            with self.assertRaises(RuntimeError):
                te_sp_transport.install()

    def test_shell_rejects_unknown_counts(self):
        env = dict(os.environ, V2C_COLLECTIVE_CHANNELS="16",
                   BLENDER_RUN_ROOT="/opt/vision2code/profile-test")
        proc = subprocess.run(["bash", str(PROJECT / "network_profile.sh")],
                              env=env, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Unsupported collective channel count", proc.stderr)


if __name__ == "__main__":
    unittest.main()
