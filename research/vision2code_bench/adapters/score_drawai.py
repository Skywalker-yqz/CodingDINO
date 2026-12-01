"""Run pinned official DrawAI scoring on immutable explicit SVG submissions."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = '75790ed231a0f064cfbbe3e28d0db632234777eb'
EMPTY_SVG_SHA256 = '900fbe934249ad120004bd24adf66aad8817d89586273c0cc50e187bddebb601'
RENDERER_SHA256 = '88d73141de5fe5cc0bff903cf3090a6d6b80608106c7ed6f5174ad013c65bfca'
RULE_UNDEFINED = {'candidate_transform_undefined', 'candidate_external_dependency_undefined',
                  'candidate_empty_canvas_undefined'}


def empty_canvas_undefined(row, failure, repo):
    """Recognize one proven empty SVG rejected before the browser can launch."""
    source = Path(row['source']).resolve()
    expected = f'DrawAI Chromium renderer failed for {source}: could not infer canvas size'
    if failure.get('error_type') != 'RuntimeError' or failure.get('error') != expected:
        return False
    if hashlib.sha256(source.read_bytes()).hexdigest() != EMPTY_SVG_SHA256:
        return False
    renderer = repo/'src/drawai_evaluation/renderer.py'
    return hashlib.sha256(renderer.read_bytes()).hexdigest() == RENDERER_SHA256


def write(path, value):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def collect(index, output, repo, model, rule_only):
    definitions = json.loads((repo/'docs/evaluation/metric_catalog.json').read_text())['metrics']
    rules = [d for d in definitions if d['method'] == 'rule']
    assert len(definitions) == 39 and len(rules) == 9
    candidates = {r['bench_id']: r for p in (output/'official').glob('**/rule_based_eval.json') for r in [json.loads(p.read_text())]}
    full = {r['candidate']['bench_id']: r for p in (output/'official').glob('**/full_evaluation.json') for r in [json.loads(p.read_text())]}
    batch_path = output/'official/batch_evaluation_summary.json'
    batch = json.loads(batch_path.read_text()) if batch_path.exists() else {}
    failures = {r['target_id'].split('/')[-1]:r for r in batch.get('rule',{}).get('results',[])
                if r['status']=='failed'}
    rows = []
    for row in index:
        ident = row['original_id']
        item = dict(sample_id=row['sample_id'], original_id=ident, model=model, status=row['status'], metrics={})
        if row['status'] == 'exported':
            if ident in candidates:
                item['status'] = 'rule_scored'
                item['metrics'] = {d['metric_id']: candidates[ident]['metrics'].get(d['rule_key']) for d in rules}
            else:
                item['status'] = 'scorer_pending_or_error'
                if ident in failures:
                    item['rule_error'] = failures[ident]
                    if "ValueError: could not convert string to float: '%g'" in failures[ident].get('error',''):
                        item['status'] = 'candidate_transform_undefined'
                    elif failures[ident].get('error_type') == 'ValueError' and failures[ident].get('error','').startswith('embed remote resources before evaluation: '):
                        item['status'] = 'candidate_external_dependency_undefined'
                    elif empty_canvas_undefined(row, failures[ident], repo):
                        item['status'] = 'candidate_empty_canvas_undefined'
            if ident in full:
                values = full[ident]['metrics']
                assert len(values) == len({v['metric_id'] for v in values}) == 39
                item.update(status='full_scored', metrics={v['metric_id']:v['score'] if v['status']=='scored' else None for v in values})
        for key, value in item['metrics'].items():
            assert value is None or (not isinstance(value, bool) and isinstance(value, (int,float)) and math.isfinite(value)), key
        rows.append(item)
    (output/'per_sample.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    keys = sorted({k for r in rows for k in r['metrics']})
    means, counts = {}, {}
    for key in keys:
        values = [r['metrics'][key] for r in rows if r['metrics'].get(key) is not None]
        means[key] = statistics.mean(values) if values else None
        counts[key] = len(values)
    complete = {r['original_id'] for r in rows} == {f'{i:04d}' for i in range(1,81)}
    complete = complete and all(r['status'] in ({'rule_scored','full_scored','not_submitted','missing_input'} | RULE_UNDEFINED if rule_only else {'full_scored','not_submitted','missing_input'}) for r in rows)
    summary = dict(benchmark='drawai_bench', model=model, records=len(rows), official_commit=PIN,
        scoring='official9rules' if rule_only else 'official39criteria', complete=complete,
        metric_valid_mean=means, metric_valid_n=counts,
        model_not_submitted=sum(r['status']=='not_submitted' for r in rows),
        rule_scored=sum(r['status'] in {'rule_scored','full_scored'} for r in rows),
        full39_scored=sum(r['status']=='full_scored' for r in rows),
        undefined_candidate_rule_n=sum(r['status'] in RULE_UNDEFINED for r in rows),
        rule_errors=[dict(sample_id=r['sample_id'],status=r['status'],error=r['rule_error']) for r in rows if 'rule_error' in r],
        rule_directions={d['metric_id']:d['direction'] for d in definitions},
        protocol_note='Released scores.py Overall averages all applicable criteria per candidate, then candidates (0-100); paper describes equal weighting of Fidelity and Editability. Preserve released-code aggregate and label this difference. No aggregate Overall is produced from rule-only results.')
    full_summary = output/'official/full_evaluation_summary.json'
    if not rule_only and full_summary.is_file():
        python = repo/'.venv/bin/python'
        result = subprocess.run([str(python),'-m','drawai_evaluation.scores','--evaluation-root',str(output/'official')],check=True,capture_output=True,text=True)
        summary['original_official_aggregate'] = json.loads(result.stdout)
    write(output/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/vision2code/img_to_svg/drawai_bench/raw')
    parser.add_argument('--repo', type=Path, default=ROOT/'repos/DrawAI')
    parser.add_argument('--rule-only', action='store_true')
    parser.add_argument('--collect-only', action='store_true')
    parser.add_argument('--codex-bin', type=Path)
    parser.add_argument('--host-codex-home', type=Path)
    parser.add_argument('--browser', type=Path)
    parser.add_argument('--rule-concurrency', type=int, default=32)
    parser.add_argument('--method', default='vision2code_harness_v1')
    args = parser.parse_args()
    repo = args.repo.resolve()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() == PIN
    assert re.fullmatch(r'[A-Za-z0-9_.-]+', args.model), 'Use a stable model ID without separators'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = [r for r in json.loads(args.index.read_text()) if r['benchmark']=='drawai_bench']
    assert index and len({r['original_id'] for r in index}) == len(index)
    assert all(re.fullmatch(r'00(?:[0-7][0-9]|80)',r['original_id']) and r['original_id']!='0000' for r in index)
    entries = []
    for row in index:
        if row['status'] != 'exported':
            continue
        assert row['submitted'] and not row.get('failure') and Path(row['source']).suffix.lower()=='.svg'
        entries.append(dict(bench_id=row['original_id'],method=args.method,model=args.model,candidate_svg=str(Path(row['source']).resolve(strict=True)),status='completed'))
    candidates = output/'candidates.jsonl'
    candidates.write_text(''.join(json.dumps(r)+'\n' for r in entries))
    write(output/'provenance.json', dict(index=str(args.index.resolve()), index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest(), official_commit=PIN, rule_only=args.rule_only))
    code = 0
    if entries and not args.collect_only:
        command = [str(repo/'.venv/bin/python'),'-m','drawai_evaluation.batch','--candidates',str(candidates),'--dataset',str(args.dataset.resolve()),'--output-root',str(output/'official'),'--rule-concurrency',str(args.rule_concurrency),'--rubric-concurrency','40','--reasoning-effort','high']
        if args.rule_only:
            command.append('--rule-only')
        for flag, value in [('--codex-bin',args.codex_bin),('--host-codex-home',args.host_codex_home)]:
            if value is not None:
                command.extend([flag,str(value.resolve())])
        env = os.environ.copy()
        if args.browser:
            env['DRAWAI_SVG_RENDERER_BROWSER'] = str(args.browser.resolve(strict=True))
        with (output/'official_run.log').open('a') as log:
            code = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    report = collect(index,output,repo,args.model,args.rule_only)
    print(json.dumps({k:report[k] for k in ['model','records','rule_scored','full39_scored','complete']}))
    if code:
        raise SystemExit(code)


if __name__ == '__main__':
    main()
