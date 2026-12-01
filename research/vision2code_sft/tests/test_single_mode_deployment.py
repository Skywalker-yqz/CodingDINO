# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-mode V3 datasets retain the same strict input admission checks."""
import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from settings import PROJECT,load_deployment

class SingleModeDeploymentTests(unittest.TestCase):
    def load(self,modes):
        config=json.loads((PROJECT/'configs/deployment.json').read_text())
        config['manifest_sha256']=modes
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'deployment.json';path.write_text(json.dumps(config))
            with patch.dict(os.environ,{'V2C_SFT_DEPLOYMENT':str(path)}):
                return load_deployment()
    def test_single_no_think_is_admitted(self):
        self.assertEqual(set(self.load({'no_think':'a'*64}).manifest_sha256),{'no_think'})
    def test_both_modes_remain_compatible(self):
        self.assertEqual(len(self.load({'think':'a'*64,'no_think':'b'*64}).manifest_sha256),2)
    def test_empty_modes_are_rejected(self):
        with self.assertRaises(ValueError):self.load({})
    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):self.load({'plain':'a'*64})
