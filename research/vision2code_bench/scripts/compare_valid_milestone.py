"""Freeze the first N valid submissions and compare identical samples with references."""

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path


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


def valid(row):
    score, episode = row['score'], row.get('episode') or {}
    value = score.get('dino')
    return (score['status'] == 'scored' and score.get('execution_success') is True
            and isinstance(value, (int, float)) and math.isfinite(value)
            and bool(episode.get('submitted_ref')) and not episode.get('failure')
            and episode.get('submission_mode') == 'agent_finish')


def scorer(run):
    config = read(run / 'configs/bench.json')
    return (config['dino_model'], hashlib.sha256(Path(config['dino_preprocessor']).read_bytes()).hexdigest())


def compare(current, roots, expected_scorer):
    for root in roots:
        if scorer(root) != expected_scorer:
            raise ValueError('DINO scorer differs: ' + str(root))
    rows = []
    for row in current:
        files = [root / 'results/samples' / row['sample_id'] / 'result.json' for root in roots]
        files = [f for f in files if f.exists()]
        item = {'sample_id': row['sample_id'], 'benchmark': row['benchmark'],
                'current_valid': valid(row), 'current_status': row['score']['status'],
                'current_dino': row['score'].get('dino')}
        rows.append(item)
        if not files:
            item['reference_missing'] = True
            continue
        if len(files) != 1:
            raise ValueError('Ambiguous reference for ' + row['sample_id'])
        reference = read(files[0])
        item.update(reference_path=str(files[0]), reference_status=reference['score']['status'],
                    reference_valid=valid(reference), reference_dino=reference['score'].get('dino'),
                    same_input_and_prompt=all(row.get(key) == reference.get(key)
                                             for key in ['input_sha256', 'user_prompt_sha256', 'task_prompt_sha256']))
    summary = []
    for name in ['ALL', *sorted({row['benchmark'] for row in rows})]:
        selected = [r for r in rows if name == 'ALL' or r['benchmark'] == name]
        matched = [r for r in selected if r.get('same_input_and_prompt')]
        paired = [r for r in matched if r['current_valid'] and r['reference_valid']]
        differences = [r['current_dino'] - r['reference_dino'] for r in paired]
        summary.append(dict(benchmark=name, selected_n=len(selected), matched_n=len(matched),
                            reference_missing=sum(r.get('reference_missing', False) for r in selected),
                            paired_valid_n=len(paired),
                            current_valid=sum(r['current_valid'] for r in matched),
                            reference_valid=sum(r['reference_valid'] for r in matched),
                            current_mean=statistics.mean(r['current_dino'] for r in paired) if paired else None,
                            reference_mean=statistics.mean(r['reference_dino'] for r in paired) if paired else None,
                            delta=statistics.mean(differences) if differences else None,
                            wins=sum(d > 0 for d in differences), losses=sum(d < 0 for d in differences)))
    return {'summary': summary, 'samples': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, action='append', required=True)
    parser.add_argument('--temperature-reference', type=Path, required=True)
    parser.add_argument('--valid-target', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output / 'comparison.json').exists():
        return
    expected_scorer = scorer(args.current)
    while True:
        snapshot = []
        for path in args.current.glob('results/samples/*/result.json'):
            row = read(path)
            snapshot.append((path.stat().st_mtime_ns, row))
        complete = sorted((entry for entry in snapshot if valid(entry[1])),
                          key=lambda entry: (entry[0], entry[1]['sample_id']))
        write(args.output / 'status.json', dict(state='WAITING_FOR_VALID_SUBMISSIONS',
              valid=len(complete), processed=len(snapshot), target=args.valid_target, time=time.time()))
        if len(complete) >= args.valid_target:
            selected = complete[:args.valid_target]
            cutoff = selected[-1][0]
            terminal = [row for stamp, row in snapshot if stamp <= cutoff
                        and row['score']['status'] in {'scored', 'not_submitted', 'missing_input', 'infrastructure_error'}]
            cohort = [row for _, row in selected]
            report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          metric='DINOv2 matched-frame cosine; provisional, not six official metrics',
                          current=str(args.current), target=args.valid_target,
                          selection='First valid scored submissions by result completion mtime, then sample_id',
                          cutoff_mtime_ns=cutoff, selected_ids=[row['sample_id'] for row in cohort],
                          terminal_statuses=dict(Counter(row['score']['status'] for row in terminal)),
                          baseline=compare(cohort, args.baseline, expected_scorer),
                          temperature_reference=compare(cohort, [args.temperature_reference], expected_scorer),
                          completion_baseline=compare([row for row in terminal if row['input_available']],
                                                      args.baseline, expected_scorer),
                          caveats=['First-completed selection bias remains',
                                   'Historical baseline has different context and call budgets',
                                   'Canceled temperature1 run may lack reference outcomes; missing is not zero'])
            baseline_rows = {r['sample_id']: r for r in report['baseline']['samples']
                             if r.get('same_input_and_prompt') and r.get('reference_valid')}
            common = [r for r in report['temperature_reference']['samples']
                      if r.get('same_input_and_prompt') and r.get('reference_valid')
                      and r['sample_id'] in baseline_rows]
            report['three_way_common_valid'] = []
            for name in ['ALL', *sorted({r['benchmark'] for r in common})]:
                group = [r for r in common if name == 'ALL' or r['benchmark'] == name]
                if group:
                    report['three_way_common_valid'].append(dict(
                        benchmark=name, n=len(group),
                        temperature06_mean=statistics.mean(r['current_dino'] for r in group),
                        temperature1_mean=statistics.mean(r['reference_dino'] for r in group),
                        baseline_mean=statistics.mean(baseline_rows[r['sample_id']]['reference_dino'] for r in group)))
            write(args.output / 'comparison.json', report)
            write(args.output / 'status.json', dict(state='COMPARISON_READY', valid=args.valid_target,
                                                  time=time.time(), evaluation_continues=True))
            print(json.dumps({key: report[key]['summary'] for key in ['baseline', 'temperature_reference']}), flush=True)
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
