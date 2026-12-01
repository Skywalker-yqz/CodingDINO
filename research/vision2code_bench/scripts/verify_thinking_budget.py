"""Verify native thinking-budget enforcement before any benchmark actor starts."""

import concurrent.futures
import hashlib
import json
import time
from urllib.request import ProxyHandler, Request, build_opener


def check_response(response, budget):
    usage = response['usage']
    reasoning = usage['completion_tokens_details']['reasoning_tokens']
    message = response['choices'][0]['message']
    if not isinstance(reasoning, int) or not 0 < reasoning <= budget:
        raise ValueError(f'Thinking budget {budget} violated or unverified: {reasoning}')
    if not (message.get('content') or message.get('tool_calls')):
        raise ValueError('Thinking probe did not transition to an answer')
    return dict(passed=True, thinking_budget_tokens=budget, reasoning_tokens=reasoning,
                completion_tokens=usage['completion_tokens'],
                finish_reason=response['choices'][0]['finish_reason'])


def verify_services(root, folder, endpoints):
    config = json.loads((root / 'configs/bench_harness.json').read_text())
    identity = json.loads((root / 'evaluation_identity.json').read_text())
    native = json.loads((root / 'native_harness_configuration_verified.json').read_text())
    if (not native['passed'] or native['config_sha256'] != hashlib.sha256(
            (root / 'configs/bench_harness.json').read_bytes()).hexdigest()):
        raise ValueError('Frozen native harness validation changed')
    budget = config['thinking_budget_tokens']
    if (config.get('qwen_reasoning_effort') != 'medium'
            or config.get('thinking') is not True
            or budget != identity['thinking_budget_tokens']):
        raise ValueError('Native harness and serving identity disagree on medium budget')

    def probe(item):
        index, endpoint = item
        payload = dict(
            model='Qwen3.5-27B', temperature=config['temperature'], top_p=config['top_p'],
            max_tokens=budget + 2048, **native['request_controls'],
            messages=[dict(role='user', content=(
                'Compute the sum of the squares of the first 200 positive integers. '
                'In your private reasoning, work through each of the 200 squares and '
                'running sums individually and double-check them. In the final answer, '
                'give only the resulting number.'))],
        )
        path = folder / f'thinking_budget_probe_{index}.json'
        record = dict(endpoint=endpoint, request=payload, started=time.time())
        path.write_text(json.dumps(record, indent=2) + '\n')
        opener = build_opener(ProxyHandler({}))
        request = Request(endpoint, data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with opener.open(request, timeout=300) as response:
            result = json.load(response)
        record.update(response=result, finished=time.time())
        path.write_text(json.dumps(record, indent=2) + '\n')
        record['verification'] = check_response(result, budget)
        path.write_text(json.dumps(record, indent=2) + '\n')
        return record['verification']

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        proofs = list(pool.map(probe, enumerate(endpoints)))
    (folder / 'thinking_budget_verified.json').write_text(
        json.dumps(dict(passed=True, thinking_budget_tokens=budget, services=proofs),
                   indent=2) + '\n')
