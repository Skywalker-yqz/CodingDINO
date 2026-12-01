from paths import REPOS, MODELS
"""Run official local Compass scripts with pinned local weights; no cloud judges."""
import argparse,json,subprocess,sys,os,queue,gzip,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

def tokenizer_cache(evaluation, models):
 """Preseed the official inner tokenizer before concurrent VBench imports."""
 source=evaluation/'04_motion_smoothness/third_party/VBench/vbench2_beta_trustworthiness/third_party/ViCLIP/bpe_simple_vocab_16e6.txt.gz'
 content=source.read_bytes()
 expected='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
 if hashlib.sha256(content).hexdigest()!=expected:raise ValueError('Pinned official ViCLIP tokenizer checksum mismatch')
 gzip.decompress(content)
 cache=models/'vbench_cache_pinned_clip'
 destination=cache/'ViCLIP/bpe_simple_vocab_16e6.txt.gz'
 destination.parent.mkdir(parents=True,exist_ok=True)
 if not destination.exists():
  temporary=destination.with_name(destination.name+f'.{os.getpid()}.tmp')
  with temporary.open('xb') as stream:stream.write(content)
  temporary.replace(destination)
 if hashlib.sha256(destination.read_bytes()).hexdigest()!=expected:raise ValueError('Corrupt pinned VBench tokenizer cache')
 return cache

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--workers',type=int,default=1);p.add_argument('--metrics',nargs='+',default=['01','02','03','04','05','06','08','09','10']);a=p.parse_args()
 N=Path(__file__).resolve().parents[1];E=REPOS/'Code2Video-Compass/evaluation';M=MODELS;a.output.mkdir(parents=True,exist_ok=True)
 coverage=json.loads((a.root/'coverage.json').read_text())
 if all(row['status']=='input_missing' for row in coverage):
  from empty_compass_domain import evidence
  proof=evidence(a.root.parent)
  (a.output/'empty_domain.json').write_text(json.dumps(proof,indent=2)+'\n')
  print('No available Compass inputs; metric domain excluded without assigning scores.',flush=True)
  return
 pinned_cache=tokenizer_cache(E,M)
 extra={'02':['--checkpoint',str(M/'teowu__DOVER/DOVER_plus_plus.pth')], '03':['--predictor',str(M/'aesthetic_predictor_v2_5.pth'),'--encoder',str(M/'google__siglip-so400m-patch14-384')], '04':['--checkpoint',str(M/'lalala125__AMT/amt-s.pth')], '05':['--viclip-checkpoint',str(M/'OpenGVLab__VBench_Used_Models/ViClip-InternVid-10M-FLT.pth'),'--bpe',str(E/'04_motion_smoothness/third_party/VBench/vbench2_beta_trustworthiness/third_party/ViCLIP/bpe_simple_vocab_16e6.txt.gz')], '06':['--qwen-model',str(M/'Qwen__Qwen3-VL-Embedding-8B')], '10':['--checkpoint',str(M/'facebook__cotracker3/scaled_offline.pth')]}
 devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
 if not 1<=a.workers<=len(devices):p.error('--workers must fit allocated CUDA_VISIBLE_DEVICES')
 if len(a.metrics)!=len(set(a.metrics)):p.error('Metrics must be unique')
 gpu_slots=queue.Queue()
 for device in devices[:a.workers]:gpu_slots.put(device)
 def score(metric,dependency=None):
  if dependency is not None:dependency.result()
  folder=next(E.glob(metric+'_*'));args=[sys.executable,str(folder/'run.py'),'--test-root',str(a.root/'generated'),'--output',str(a.output/(metric+'.json'))]+extra.get(metric,[])
  if metric in ('05','06','08','09','10'):args+=['--input-root',str(a.root/'inputs')]
  if metric in ('09','10'):args+=['--alignment',str(a.output/'08.json')]
  if a.limit and metric!='01':args+=['--limit',str(a.limit)]
  device=gpu_slots.get()
  try:
   child_env={**os.environ,'CUDA_VISIBLE_DEVICES':device}
   if metric=='05':child_env['VBENCH_CACHE_DIR']=str(pinned_cache)
   with (a.output/(metric+'.log')).open('w') as log:r=subprocess.run(args,cwd=folder,stdout=log,stderr=subprocess.STDOUT,env=child_env)
  finally:gpu_slots.put(device)
  payload=json.loads((a.output/(metric+'.json')).read_text()) if (a.output/(metric+'.json')).exists() else {}
  errors=payload.get('n_errors',len(payload.get('errors',[])))
  return dict(metric=metric,returncode=r.returncode,metric_errors=errors,command=args)
 statuses=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures={metric:pool.submit(score,metric) for metric in a.metrics if metric not in ('09','10')}
  for metric in a.metrics:
   if metric in ('09','10'):futures[metric]=pool.submit(score,metric,futures.get('08'))
  for future in as_completed(futures.values()):
   result=future.result();statuses.append(result);statuses.sort(key=lambda x:a.metrics.index(x['metric']))
   (a.output/'stages.json').write_text(json.dumps(statuses,indent=2));print(result['metric'],result['returncode'],flush=True)
 if any(x['returncode'] or x['metric_errors'] for x in statuses):raise SystemExit(2)
if __name__=='__main__':main()
