"""Prepare copies in official evaluator layout; preserve original immutable sources."""
import argparse,json,shutil
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--agent',required=True);p.add_argument('--limit',type=int);a=p.parse_args()
 rows=[r for r in json.loads(a.index.read_text()) if r['benchmark']=='3dharnessbench'];rows=rows[:a.limit] if a.limit else rows
 model=a.output/'Single-view/w_texture'/a.agent;model.mkdir(parents=True,exist_ok=True);coverage=[]
 for r in rows:
  coverage.append(dict(sample_id=r['sample_id'],submitted=r['submitted'],status=r['status']))
  dest=model/r['original_id'];dest.mkdir(parents=True,exist_ok=True);source=dest/'_source'
  receipt=json.loads(Path(r['receipt']).read_text());episode=receipt['episode']
  usage=dict(attempt_count=1,api_calls=episode['model_calls'],agent_seconds=episode['timings'].get('model_seconds'),tokens=dict(input=None,input_cached=None,cache_write=None,output=episode['output_tokens'],reasoning=None,total=None),cost_usd=None,source_receipt=r['receipt'],note='One harness episode; model-only active seconds; output count from episode ledger. Missing provider fields remain null.')
  (dest/'usage.json').write_text(json.dumps(usage,indent=2)+'\n')
  if not r['submitted']:
   (dest/'_submission_failure.json').write_text(json.dumps({'sample_id':r['sample_id'],'status':r['status'],'receipt':r.get('receipt')}))
   continue
  shutil.copytree(r['source_dir'],source,dirs_exist_ok=True)
  entry=Path(r['source']).name
  wrapper='import os, sys, runpy\nfrom pathlib import Path\n' + 'source = Path(__file__).resolve().parent / "_source"\n' + 'sys.path.insert(0, str(source))\nos.chdir(source)\n' + f'runpy.run_path(str(source / {entry!r}), run_name="__main__")\n' + f'# Original artifact SHA256: {r["artifact_sha256"]}\n'
  (dest/f'{r["original_id"]}.py').write_text(wrapper)
 (model/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n');print(model)
if __name__=='__main__':main()
