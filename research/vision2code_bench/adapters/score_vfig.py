from paths import REPOS, MODELS
"""Run official VFIG local metric functions; exclude cloud judge construction/calls."""
import argparse,importlib.util,json,math,os,sys
from pathlib import Path

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--limit',type=int);a=p.parse_args()
 sys.modules["kernels"] = None
 for key in ('OPENAI_API_KEY','GEMINI_API_KEY'):os.environ.pop(key,None)
 root=Path(__file__).resolve().parents[1];m=module('official_vfig',REPOS/'VFig/eval/eval_metrics_gemini_gpt_white.py');clean=module('official_vfig_clean',REPOS/'VFig/eval/code_cleanliness.py')
 for attr,repo in [('DINO_CKPT','facebook/dinov2-base'),('CLIP_CKPT','openai/clip-vit-base-patch32'),('SIGLIP_CKPT','google/siglip2-so400m-patch14-384')]:setattr(m,attr,str(a.models/repo.replace('/','__')))
 rows=[r for r in json.loads(a.index.read_text()) if r['benchmark']=='vfig'];rows=rows[:a.limit] if a.limit else rows
 a.output.mkdir(parents=True,exist_ok=True);bundle=m.load_bundle(m.torch.device(a.device));results=[]
 previous={}
 if (a.output/'per_sample.jsonl').exists():
  for line in (a.output/'per_sample.jsonl').read_text().splitlines():
   try:
    item=json.loads(line);previous[item['sample_id']]=item
   except ValueError:pass
 with (a.output/'per_sample.jsonl').open('w') as log:
  for r in rows:
   if previous.get(r['sample_id'],{}).get('status')=='scored':
    score=previous[r['sample_id']];results.append(score);log.write(json.dumps(score,allow_nan=False)+'\n');log.flush();continue
   score={'sample_id':r['sample_id'],'split':'OOD' if r['original_id'].startswith('ood_') else 'ID','status':r['status'],'render_success':False}
   if r['submitted']:
    try:
     if len(r['rendered_images'])!=1:raise ValueError('VFIG expects exactly one render')
     ref=m.load_image_rgb(Path(r['input_path']));gen=m.resize_to_match(m.load_image_rgb(Path(r['rendered_images'][0]['path'])),ref);score['render_success']=True
     with m.torch.inference_mode():
      score.update(ssim=m.compute_ssim(ref,gen),lpips=float(bundle.lpips_model(m.torch_image_for_lpips(ref,bundle.device),m.torch_image_for_lpips(gen,bundle.device)).item()),dino=m.cosine(m.embed_dino(bundle,ref),m.embed_dino(bundle,gen)),clip=m.cosine(m.embed_clip(bundle,ref),m.embed_clip(bundle,gen)),siglip=m.cosine(m.embed_siglip(bundle,ref),m.embed_siglip(bundle,gen)))
     score['visualsim']=(score['dino']+score['clip']+score['siglip'])/3;score['clean']=clean.compute_cleanliness(Path(r['source']).read_text());score['status']='scored'
     if any(not math.isfinite(score[k]) for k in ('ssim','lpips','dino','clip','siglip','visualsim')):raise ValueError('Nonfinite local score')
    except Exception as exc:score.update(status='scorer_error',error=str(exc))
   results.append(score);log.write(json.dumps(score,allow_nan=False)+'\n');log.flush();print(score['sample_id'],score['status'],flush=True)
 summary={}
 for split in ('all','ID','OOD'):
  rs=[r for r in results if split=='all' or r['split']==split];valid=[r for r in rs if r['status']=='scored'];entry={'attempted':len(rs),'rendered':sum(r['render_success'] for r in rs),'scored':len(valid),'scorer_errors':sum(r['status']=='scorer_error' for r in rs)}
  entry['render_rate']=entry['rendered']/len(rs) if rs else None
  for metric in ('ssim','lpips','dino','clip','siglip','visualsim','clean'):
   vals=[r[metric] for r in valid if r.get(metric) is not None];entry[metric]=sum(vals)/len(vals) if vals else None
  summary[split]=entry
 (a.output/'summary.json').write_text(json.dumps({'method':'Official VFIG metric functions, same-size bicubic RGB on white, LPIPS Alex, DINOv2-base, CLIP-B/32, SigLIP2-so400m-patch14-384; exact submitted harness PNG reused; cloud judges disabled','aggregation':'Mean over scored pairs; attempted/rendered/scored reported; absent submissions not scored','validation_only':bool(a.limit),'scores':summary},indent=2)+'\n')
 if any(r['status']=='scorer_error' for r in results):raise SystemExit(2)
if __name__=='__main__':main()
