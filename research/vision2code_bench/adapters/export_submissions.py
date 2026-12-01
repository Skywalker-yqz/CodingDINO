"""Export immutable explicit submissions and exact matched renders for official scorers."""
import argparse,hashlib,json
from pathlib import Path
from recovery_receipts import resolve_receipt
from io_retry import read_json

def read_blob(store,ref):
 sha=ref['sha256'];p=store/'objects'/sha[:2]/sha
 data=p.read_bytes()
 if len(data)!=ref['size'] or hashlib.sha256(data).hexdigest()!=sha:raise ValueError(f'Corrupt blob: {p}')
 return data

def export(run,output,sample_ids=None):
 rows=read_json(run/'cohort.json');index=[]
 if sample_ids is not None:rows=[r for r in rows if r['sample_id'] in sample_ids]
 for row in rows:
  receipt=run/'results/samples'/row['sample_id']/'result.json'
  record={k:row[k] for k in ('sample_id','benchmark','original_id','input_path','input_available','input_sha256')}
  record.update(status='pending',submitted=False)
  if not receipt.exists():index.append(record);continue
  local_override=run/'recovery_overrides.json'
  receipt,recovery=resolve_receipt(receipt,manifest=local_override if local_override.exists() else None)
  if recovery:record['infrastructure_recovery']=recovery
  result=read_json(receipt);episode=result.get('episode');record['harness_score_status']=result['score']['status'];record['receipt']=str(receipt)
  if result['score']['status']=='infrastructure_error':
   record.update(status='infrastructure_error',diagnostics=result['score'].get('diagnostics',[]));index.append(record);continue
  if not episode:record.update(status='missing_input' if result['score']['status']=='missing_input' else 'generation_error',error=result.get('error'));index.append(record);continue
  record.update(model_calls=episode['model_calls'],output_tokens=episode['output_tokens'],tool_counts=episode['tool_counts'],elapsed_seconds=episode['elapsed_seconds'],failure=episode['failure'])
  if not episode['submitted_ref']:record['status']='not_submitted';index.append(record);continue
  store=receipt.parent/'store';artifact=json.loads(read_blob(store,episode['submitted_ref']));render=json.loads(read_blob(store,episode['last_render']))
  if render['status']!='ok' or render['artifact_ref']!=episode['submitted_ref']:raise ValueError('Submission/render mismatch')
  target=output/row['benchmark']/row['original_id'];target.mkdir(parents=True,exist_ok=True)
  source=target/'source';source.mkdir(exist_ok=True)
  for name,blob in {**artifact['assets'],**artifact['files']}.items():
   path=source/name
   if not path.resolve().is_relative_to(source.resolve()):raise ValueError('Unsafe artifact path')
   path.parent.mkdir(parents=True,exist_ok=True);data=read_blob(store,blob)
   if path.exists() and path.read_bytes()!=data:raise ValueError('Existing exported source differs')
   path.write_bytes(data)
  images=[]
  for i,img in enumerate(render['images']):
   path=target/f'render_{i:04d}.png';path.write_bytes(read_blob(store,img['blob']));images.append(dict(path=str(path),observation_id=img['observation_id']))
  (target/'render.json').write_text(json.dumps(render,indent=2)+'\n')
  record.update(status='exported',submitted=True,source=str(source/artifact['entrypoint']),source_dir=str(source),artifact_sha256=episode['submitted_ref']['sha256'],rendered_images=images)
  (target/'provenance.json').write_text(json.dumps(record,indent=2)+'\n');index.append(record)
 output.mkdir(parents=True,exist_ok=True);(output/'index.json').write_text(json.dumps(index,indent=2)+'\n')
 print(json.dumps({'total':len(index),'exported':sum(r['submitted'] for r in index),'pending':sum(r['status']=='pending' for r in index)}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.run,a.output)
