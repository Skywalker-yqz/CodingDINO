"""Measure native context limits and batch throughput on the isolated TP4 pair."""

import argparse
import asyncio
import base64
import copy
import json
import statistics
import time
from pathlib import Path

import aiohttp
from svg_agentic_rl.harness.common.completion_http import request_completion
from svg_agentic_rl.harness.common.server_context import ServerContextLimit


def request_template_kwargs(root):
    """Exercise the exact thinking mode used by the prepared service."""
    plan = json.loads((root / 'plan.json').read_text())
    command = json.loads(Path(plan['template_command']).read_text())
    kwargs = json.loads(command[command.index('--default-chat-template-kwargs') + 1])
    if not isinstance(kwargs, dict) or type(kwargs.get('enable_thinking')) is not bool:
        raise ValueError('Qualification requires an explicit service thinking mode')
    return kwargs


async def post(session, endpoint, payload):
    async with session.post(endpoint, json=payload) as response:
        response.raise_for_status()
        return await response.json()


async def metrics(session, base):
    async with session.get(base + '/metrics') as response:
        response.raise_for_status()
        body = await response.text()
    result = {}
    for line in body.splitlines():
        if not line.startswith('vllm:') or not any(k in line for k in [
                'num_preemptions_total', 'kv_cache_usage_perc', 'prefix_cache_hits_total',
                'prefix_cache_queries_total']):
            continue
        key = line.split('{', 1)[0].split(' ', 1)[0]
        result[key] = result.get(key, 0) + float(line.rsplit(' ', 1)[1])
    return result


async def counted_request(session, base, model, desired, *, identity, template_kwargs, image=None):
    def request(repeats):
        content = [{'type': 'text', 'text': f'Workload {identity}. ' + ' buffer' * repeats
                   + '\nContinue counting integers from one. Do not discuss the padding.'}]
        if image is not None:
            content.append({'type': 'image_url', 'image_url': {'url': image}})
        return dict(model=model, messages=[{'role': 'user', 'content': content}],
                    chat_template_kwargs=copy.deepcopy(template_kwargs))

    empty = (await post(session, base + '/tokenize', request(0)))['count']
    calibration = (await post(session, base + '/tokenize', request(1024)))['count']
    per_repeat = (calibration - empty) / 1024
    repeats = max(0, round((desired - empty) / per_repeat))
    for _ in range(4):
        payload = request(repeats)
        measured = (await post(session, base + '/tokenize', payload))['count']
        if abs(measured - desired) <= 2:
            return payload, measured
        repeats += round((desired - measured) / per_repeat)
    raise RuntimeError('Could not construct a measured context probe')


async def actual_completion(session, endpoint, payload, context):
    rejections = []
    for _ in range(3):
        try:
            result = await request_completion(session, endpoint, payload, server_context_budget=True)
            usage = result['usage']
            if usage['prompt_tokens'] + usage['completion_tokens'] > context:
                raise ValueError('Actual server usage exceeded the qualified budget')
            return result, rejections
        except ServerContextLimit as error:
            if error.context_tokens != context:
                raise ValueError('The service loaded a different context limit') from error
            rejections.append(dict(prompt_tokens=error.prompt_tokens, exact=error.exact,
                                   requested_max_tokens=payload['max_tokens']))
            left = context - error.prompt_tokens
            if left <= 0:
                return None, rejections
            if not error.exact or left >= payload['max_tokens']:
                raise RuntimeError('Server counting and generation disagree') from error
            payload['max_tokens'] = left
    raise RuntimeError('Context adjustment failed to converge')


async def benchmark_service(session, service, address, context, model, image, output, template_kwargs):
    base = f'http://{address}:{service["port"]}'
    endpoint = base + '/v1/chat/completions'
    near, measured = await counted_request(session, base, model, context - 512,
                                          identity='near-boundary', image=image, template_kwargs=template_kwargs)
    near.update(max_tokens=16384, temperature=0, seed=20261116)
    result, rejections = await actual_completion(session, endpoint, near, context)
    assert result is not None and rejections and result['usage']['prompt_tokens'] == measured
    overflow, too_many = await counted_request(session, base, model, context + 128,
                                               identity='over-boundary', image=image, template_kwargs=template_kwargs)
    overflow.update(max_tokens=16, temperature=0, seed=20261116)
    refused, over_rejections = await actual_completion(session, endpoint, overflow, context)
    assert refused is None and over_rejections[-1]['prompt_tokens'] == too_many
    context_receipt = dict(profile=service['name'], passed=True, near_actual_usage=result['usage'],
                           near_rejections=rejections, overflow_actual_prompt=too_many,
                           overflow_rejections=over_rejections,
                           request_chat_template_kwargs=template_kwargs)
    (output / f'{service["name"]}_context.json').write_text(json.dumps(context_receipt, indent=2) + '\n')
    print(json.dumps(context_receipt), flush=True)

    # Unique prefixes exercise separate trajectories. A second sweep reuses each
    # prefix, as the append-only harness does, rather than sampling new prompts.
    payloads = []
    for index in range(32):
        payload = dict(model=model, messages=[{'role': 'user', 'content':
            f'Case {index}: ' + ' buffer' * 32700 + '\nList positive integers separated by commas.'}],
            chat_template_kwargs=copy.deepcopy(template_kwargs), max_tokens=256,
            min_tokens=256, ignore_eos=True, temperature=0, seed=20261116 + index,
            return_token_ids=True)
        payloads.append(payload)
    rounds = []
    for concurrency in [8, 12, 16, 32]:
        before = await metrics(session, base)
        semaphore = asyncio.Semaphore(concurrency)
        durations = []

        async def one(payload):
            async with semaphore:
                began = time.monotonic()
                response, refused = await actual_completion(session, endpoint, copy.deepcopy(payload), context)
                assert response is not None and not refused
                durations.append(time.monotonic() - began)
                return response

        began = time.monotonic()
        responses = await asyncio.gather(*(one(p) for p in payloads))
        elapsed = time.monotonic() - began
        after = await metrics(session, base)
        generated = sum(r['usage']['completion_tokens'] for r in responses)
        assert generated == len(payloads) * 256
        row = dict(profile=service['name'], max_num_seqs=service['max_num_seqs'],
                   client_concurrency=concurrency, requests=len(responses), seconds=elapsed,
                   generated_tokens=generated, generated_tokens_per_second=generated / elapsed,
                   median_request_seconds=statistics.median(durations),
                   p95_request_seconds=sorted(durations)[int(.95 * (len(durations) - 1))],
                   metrics_before=before, metrics_after=after,
                   prompt_tokens=[r['usage']['prompt_tokens'] for r in responses],
                   token_ids=[r['choices'][0].get('token_ids') for r in responses])
        rounds.append(row)
        (output / f'{service["name"]}_rounds.json').write_text(json.dumps(rounds, indent=2) + '\n')
        print(json.dumps({k: v for k, v in row.items() if k not in ['prompt_tokens', 'token_ids']}), flush=True)
    return dict(service=service, context=context_receipt, rounds=rounds)


async def run(root, probe_image, server_address):
    ready = json.loads((root / 'ready.json').read_text())
    template_kwargs = request_template_kwargs(root)
    output = root / 'benchmark'
    output.mkdir(exist_ok=False)
    image = 'data:image/png;base64,' + base64.b64encode(probe_image.read_bytes()).decode()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=1800), trust_env=False) as session:
        results = await asyncio.gather(*(benchmark_service(session, s, server_address,
            ready['context_tokens'], 'Qwen3.5-27B', image, output, template_kwargs) for s in ready['services']))
    reference, candidate = results
    matching = all(reference['rounds'][0]['token_ids'][i] is not None
        and reference['rounds'][0]['token_ids'][i] == candidate['rounds'][-1]['token_ids'][i]
        for i in range(32))
    if not matching:
        raise RuntimeError('Greedy tokens differ between the qualified batch profiles')
    result = dict(passed=True, context_budget_validated=True, context_tokens=ready['context_tokens'],
                  exact_greedy_sequences=32, results=results,
                  request_chat_template_kwargs=template_kwargs)
    (root / 'benchmark_verified.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, exact_greedy_sequences=32)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--probe-image', type=Path, required=True)
    parser.add_argument('--server-address', required=True)
    args = parser.parse_args()
    asyncio.run(run(args.root.resolve(), args.probe_image.resolve(), args.server_address))


if __name__ == '__main__':
    main()
