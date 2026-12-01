from paths import REPOS, MODELS
"""Score full-timeline submitted renders through the official AnimWeb pipeline."""
import argparse,json,subprocess,sys,shutil,os,queue
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from render_failure import candidate_execution_failure
from official_asset_cache import seed

def prepare_clip_cache():
 # The pinned official clip.load("ViT-B/32") uses this default pathname.
 # Seed it before subprocesses can race to download/truncate the same file.
 return seed(MODELS/'clip-vit-b32.pt',Path.home()/'.cache/clip/ViT-B-32.pt',
             '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af')

def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--renders',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--world-size',type=int,default=1);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
 repo=REPOS/'AnimWeb';a.output.mkdir(parents=True,exist_ok=True);rows=[r for r in json.loads(a.index.read_text()) if r['benchmark']=='animweb_bench_official'][a.rank::a.world_size];coverage=[]
 if any(r['submitted'] for r in rows):prepare_clip_cache()
 devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
 if not 1<=a.workers<=len(devices):p.error('--workers must fit allocated GPUs')
 gpu_slots=queue.Queue()
 for device in devices[:a.workers]:gpu_slots.put(device)
 def score(r):
  ident=r['original_id'];video=a.renders/r['benchmark']/ident/'render.mp4';receipt=video.parent/'render_receipt.json';entry=dict(id=ident,status=r['status'],submitted=r['submitted'])
  if r['submitted']:
   if not(video.is_file() and receipt.is_file()):entry['status']='candidate_execution_failure' if candidate_execution_failure(video.parent/'render_error.json',r['artifact_sha256']) else 'render_error'
   else:
    audit=json.loads(receipt.read_text());assert audit['artifact_sha256']==r['artifact_sha256'];dest=a.output/ident/a.model;dest.mkdir(parents=True,exist_ok=True)
    target=dest/'rendered_video.mp4'
    if not target.exists():shutil.copy2(video,target)
    command=[sys.executable,str(repo/'evaluate.py'),'--data',str(a.data),'--result',str(a.output),'--model',a.model,'--task-id',ident,'--device','0','--ground-truth-root',str(a.output.parent/'animweb_reference_cache')]
    device=gpu_slots.get()
    try:
     with (dest/'official_evaluation.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':device})
    finally:gpu_slots.put(device)
    entry['status']='scored' if result.returncode==0 else 'scorer_error';entry['returncode']=result.returncode
  return entry
 order={r['original_id']:i for i,r in enumerate(rows)}
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for future in as_completed([pool.submit(score,r) for r in rows]):
   entry=future.result();coverage.append(entry);coverage.sort(key=lambda r:order[r['id']])
   (a.output/f'coverage_{a.rank}.json').write_text(json.dumps(coverage,indent=2));print(entry['id'],entry['status'],flush=True)
 if any(r['status'] in ('scorer_error','render_error') for r in coverage):raise SystemExit(2)
if __name__=='__main__':main()
