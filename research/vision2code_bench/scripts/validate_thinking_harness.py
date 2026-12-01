"""Run in the frozen actor environment before scheduling any GPU tasks."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from svg_agentic_rl.harness.vision2code_harness_v2.config import load_config
from svg_agentic_rl.harness.vision2code_harness_v3.agent import ModelClient


root = Path(sys.argv[1])
path = root / 'configs/bench_harness.json'
config = load_config(path)
identity = json.loads((root / 'evaluation_identity.json').read_text())
controls = ModelClient.request_controls(SimpleNamespace(config=config))
assert controls['thinking_token_budget'] == identity['thinking_budget_tokens']
assert controls['chat_template_kwargs'] == {
    'enable_thinking': True, 'preserve_thinking': True, 'reasoning_effort': 'medium'}
assert config.context_tokens == identity['context_tokens']
(root / 'native_harness_configuration_verified.json').write_text(json.dumps({
    'passed': True, 'harness_class': type(config).__module__,
    'config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    'request_controls': controls,
}, indent=2) + '\n')
