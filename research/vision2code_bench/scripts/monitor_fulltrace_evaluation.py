"""Observe prepared evaluation campaigns and native vLLM cache counters."""

import argparse
import concurrent.futures
import datetime
import fcntl
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


def read(path):
    for attempt in range(5):
        try:
            return json.loads(path.read_text())
        except OSError as error:
            if error.errno not in {2, 116} or attempt == 4:
                raise
        except json.JSONDecodeError:
            if attempt == 4:
                raise
        time.sleep(0.2 * (attempt + 1))


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def metrics(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=5) as response:
            body = response.read().decode()
        values = {}
        for line in body.splitlines():
            if not line.startswith('vllm:'):
                continue
            name = line.split('{', 1)[0].split(' ', 1)[0]
            if name not in {
                'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total',
                'vllm:kv_cache_usage_perc', 'vllm:num_preemptions_total',
                'vllm:num_requests_running', 'vllm:num_requests_waiting',
            }:
                continue
            values[name] = values.get(name, 0) + float(line.rsplit(' ', 1)[1])
        return {'url': url, 'metrics': values}
    except (OSError, ValueError) as error:
        return {'url': url, 'error': repr(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--campaign', type=Path, action='append', required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / 'monitor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    previous = {}
    while True:
        snapshot = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'campaigns': []}
        for base in args.campaign:
            row = {'root': str(base)}
            snapshot['campaigns'].append(row)
            if not (base / 'plan.json').exists():
                row['state'] = 'NOT_PREPARED'
                continue
            try:
                plan = read(base / 'plan.json')
                row['controller'] = read(base / 'status.json') if (base / 'status.json').exists() else None
                row['models'] = []
                for model in plan['models']:
                    run = Path(model['campaign'])
                    counts, failures, valid = Counter(), Counter(), 0
                    for path in run.glob('results/samples/*/result.json'):
                        result = read(path)
                        counts[result['score']['status']] += 1
                        episode = result.get('episode') or {}
                        valid += bool(episode.get('submitted_ref') and not episode.get('failure')
                                      and episode.get('submission_mode') == 'agent_finish')
                        if episode.get('failure'):
                            failures[episode['failure']] += 1
                    item = {'name': model['name'], 'checkpoint_step': plan['checkpoint_step'],
                            'processed': sum(counts.values()), 'explicit_finish': valid,
                            'statuses': dict(counts), 'failures': dict(failures), 'tasks': []}
                    row['models'].append(item)
                    urls = []
                    for receipt in sorted((run / 'node_submissions').glob('rank_*.json')):
                        task_id = read(receipt)['task_id']
                        with opener.open(plan['sofy_url'] + f'/v1/tasks/{task_id}', timeout=10) as response:
                            task = json.load(response)
                        rank = int(receipt.stem.split('_')[-1])
                        item['tasks'].append({'rank': rank, 'task_id': task_id, 'state': task['state']})
                        ready = run / f'bench_nodes/{rank}/ready.json'
                        if task['state'] != 'RUNNING' or not ready.exists():
                            continue
                        address = task['placement']['master']['addr']
                        for endpoint in read(ready)['endpoints']:
                            urls.append(f'http://{address}:{urlsplit(endpoint).port}/metrics')
                    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                        observed = list(pool.map(metrics, urls))
                    for observed_row in observed:
                        values = observed_row.get('metrics', {})
                        hits = values.get('vllm:prefix_cache_hits_total')
                        queries = values.get('vllm:prefix_cache_queries_total')
                        if hits is None or queries is None:
                            continue
                        observed_row['prefix_hit_rate_cumulative'] = hits / queries if queries else None
                        prior = previous.get(observed_row['url'])
                        if prior and queries > prior[1] and hits >= prior[0]:
                            observed_row['prefix_hit_rate_interval'] = (hits - prior[0]) / (queries - prior[1])
                        previous[observed_row['url']] = (hits, queries)
                    item['serving'] = observed
            except (OSError, ValueError, KeyError) as error:
                row['error'] = repr(error)
        write(args.root / 'latest.json', snapshot)
        with (args.root / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(snapshot, ensure_ascii=False) + '\n')
        print(json.dumps(snapshot, ensure_ascii=False), flush=True)
        if args.once:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
