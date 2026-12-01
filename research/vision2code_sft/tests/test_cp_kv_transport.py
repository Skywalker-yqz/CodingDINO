# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed admission and binding of the qualified paired CP adapter."""
import unittest
from types import SimpleNamespace
import torch
from cp_kv_transport import gather_kv,install
from settings import PROJECT,Deployment
import json

class PairedCPTests(unittest.TestCase):
    def test_old_deployments_keep_functional_backend(self):
        d=json.loads((PROJECT/'configs/deployment.json').read_text())
        c=Deployment.model_validate(d)
        self.assertEqual(c.context_kv_transport,'functional');self.assertFalse(c.progress_observations)
    def test_paired_backend_is_explicit(self):
        d=json.loads((PROJECT/'configs/deployment.json').read_text());d.update(context_kv_transport='paired_synchronous',progress_observations=True)
        c=Deployment.model_validate(d);self.assertEqual(c.context_kv_transport,'paired_synchronous');self.assertTrue(c.progress_observations)
    def test_unknown_backend_is_rejected(self):
        d=json.loads((PROJECT/'configs/deployment.json').read_text());d['context_kv_transport']='automatic'
        with self.assertRaises(ValueError):Deployment.model_validate(d)
    def test_cpu_inputs_fail_before_a_communicator_is_used(self):
        with self.assertRaisesRegex(ValueError,'CUDA/PPU'):gather_kv(torch.ones(4),torch.ones(4),None)
    def test_mismatched_inputs_fail_before_a_communicator_is_used(self):
        with self.assertRaisesRegex(ValueError,'match'):gather_kv(torch.ones(4),torch.ones(5),None)
    def test_binding_preserves_the_reference_function(self):
        import sequence_metadata
        original=sequence_metadata.cp_forward
        core=SimpleNamespace();model=SimpleNamespace(named_modules=lambda:[('language_model.layers.0.self_attention.core_attention',core)])
        receipt=install(model)
        self.assertIs(core.forward.__self__,core);self.assertIs(sequence_metadata.cp_forward,original)
        self.assertEqual(receipt['policy'],'paired_kv_synchronous_bounded_v1');self.assertEqual(len(receipt['modules']),1)
    def test_empty_model_fails_admission(self):
        with self.assertRaisesRegex(ValueError,'No CP'):install(SimpleNamespace(named_modules=lambda:[]))
