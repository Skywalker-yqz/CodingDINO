"""SFT dispatch is independent of the generation harness working tree."""
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


class CliDispatchTests(unittest.TestCase):
    def setUp(self):
        tool = Path(__file__).resolve().parents[3] / 'tools/vision2code.py'
        self.main = runpy.run_path(str(tool))['main']
        self.manifest = {
            'checkout': '/tmp/nemo-code',
            'sft_project': '/tmp/nemo-code/research/vision2code_sft',
            'sft_config': '/tmp/sft-profile.json',
        }
        self.profile = {
            'output_root': '/tmp/sft-output', 'uv': '/tmp/uv',
            'cpu_python': 'python3',
        }

    def test_sft_dispatch_does_not_read_harness_fingerprint(self):
        def read_text(path, *args, **kwargs):
            if path.name == 'active_stack.json':
                return json.dumps(self.manifest)
            if str(path) == self.manifest['sft_config']:
                return json.dumps(self.profile)
            self.fail(f'SFT unexpectedly read unrelated file: {path}')
        with (
            patch.object(Path, 'read_text', read_text),
            patch.object(Path, 'mkdir'),
            patch('os.chdir'),
            patch('os.execve', side_effect=SystemExit(0)) as execute,
            patch.object(sys, 'argv', ['v2c', 'sft', 'config', 'think']),
            patch.dict('os.environ', {'PYTHONHOME': '/invalid-parent-runtime'}),
            self.assertRaises(SystemExit) as stopped,
        ):
            self.main()
        self.assertEqual(stopped.exception.code, 0)
        executable, argv, env = execute.call_args.args
        self.assertEqual(executable, self.profile['uv'])
        self.assertEqual(argv[-3:], [
            '/tmp/nemo-code/research/vision2code_sft/cli.py', 'config', 'think'])
        self.assertEqual(env['PYTHONPATH'], self.manifest['sft_project'])
        self.assertNotIn('PYTHONHOME', env)

    def test_harness_dispatch_still_rejects_changed_source(self):
        def read_text(path, *args, **kwargs):
            if path.name == 'active_stack.json':
                return json.dumps(self.manifest)
            if path.name == 'harness_source_manifest.json':
                return json.dumps({'files': {'sentinel.py': 'wrong-digest'}})
            self.fail(f'Unexpected configuration read: {path}')
        with (
            patch.object(Path, 'read_text', read_text),
            patch.object(Path, 'read_bytes', return_value=b'changed source'),
            patch.object(sys, 'argv', ['v2c', 'status']),
            patch('os.execve') as execute,
            self.assertRaisesRegex(SystemExit, 'Harness source changed'),
        ):
            self.main()
        execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()
