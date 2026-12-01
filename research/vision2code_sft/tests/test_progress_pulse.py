# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only observations belong to an exact rank and training call."""
import os,json,time,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from progress_pulse import pulse

class ProgressPulseTests(unittest.TestCase):
    def test_exact_call_receipt_and_thread_cleanup(self):
        worker=SimpleNamespace(rank=0,_efficiency_calls=2,_collective_profile=SimpleNamespace(counts={'gather':1}))
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,BLENDER_RUN_ROOT=directory):
            path=Path(directory)/'progress_pulse/rank_0_call_3.json'
            with pulse(worker):
                for _ in range(200):
                    if path.exists():break
                    time.sleep(.001)
                self.assertTrue(path.exists());row=json.loads(path.read_text())
                self.assertEqual(row['rank'],0);self.assertEqual(row['training_call'],3)
                self.assertTrue(row['no_gpu_calls_from_observer']);self.assertEqual(row['pid'],os.getpid())
            self.assertEqual(len(list(path.parent.glob('*.json'))),1)
    def test_other_ranks_do_not_start_an_observer(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,BLENDER_RUN_ROOT=directory):
            with pulse(SimpleNamespace(rank=1)):pass
            self.assertFalse((Path(directory)/'progress_pulse').exists())
