"""Map immutable submissions to official Compass paths; preserve failed attempt denominator."""
import argparse,json,shutil
from pathlib import Path
from render_failure import candidate_execution_failure

def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--renders',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',required=True);a=p.parse_args()
 records={r['task_id']:r for r in map(json.loads,(a.data/'raw/all/v2v/records.jsonl').read_text().splitlines())};coverage=[]
 for name in ['inputs','generated']:(a.output/name).mkdir(parents=True,exist_ok=True)
 for row in json.loads(a.index.read_text()):
  if row['benchmark']!='code2video_compass_v2v':continue
  ident=row['original_id'];record=records[ident];target=a.data/'materialized'/ident/'target.mp4'
  # Older exported indices determined availability from the local media tree.
  input_available = row['input_available'] if 'input_available' in row else target.is_file()
  if not input_available:
   coverage.append(dict(id=ident, status='input_missing'))
   continue
  if not target.is_file():
   raise FileNotFoundError(f"Frozen Compass input {ident} is marked available but is missing: {target}")
  if row['status']=='infrastructure_error':
   coverage.append(dict(id=ident,status='infrastructure_error',excluded_from_metric_domain=True,receipt=row.get('receipt')));continue
  inp=a.output/'inputs'/ident;inp.mkdir(parents=True,exist_ok=True)
  shutil.copy2(target,inp/'keyclip.mp4');(inp/'annotation.json').write_text(json.dumps({'global_description':record['global_description'],'events':record['events']}))
  (inp/'prompt').mkdir(exist_ok=True);(inp/'prompt/v2v.txt').write_text(record['prompt'])
  llm=a.output/'generated'/a.model/'results/v2v'/ident/'LLM';llm.mkdir(parents=True,exist_ok=True)
  if row.get('receipt'):
   receipt=json.loads(Path(row['receipt']).read_text());(llm/'meta.json').write_text(json.dumps({'usage':{'completion_tokens':row.get('output_tokens')}}))
  video=a.renders/row['benchmark']/ident/'render.mp4';audit=video.parent/'render_receipt.json'
  status=row['status']
  if row['submitted'] and not(video.is_file() and audit.is_file()):status='candidate_execution_failure' if candidate_execution_failure(video.parent/'render_error.json',row['artifact_sha256']) else 'render_error'
  if row['submitted'] and video.is_file() and audit.is_file():
   assert json.loads(audit.read_text())['artifact_sha256']==row['artifact_sha256'];(llm/'project/out').mkdir(parents=True,exist_ok=True);shutil.copy2(video,llm/'project/out/render.mp4');status='rendered'
  coverage.append(dict(id=ident,status=status,submitted=row['submitted']))
 (a.output/'coverage.json').write_text(json.dumps(coverage,indent=2))
if __name__=='__main__':main()
