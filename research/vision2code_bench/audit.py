"""Check actual prepared cohorts, stable sampling, references and media decoding."""
import concurrent.futures
import json
from pathlib import Path
import random
import subprocess

from PIL import Image

from prepare import DATA, ROOT, PATHS, SEED, dump, sha

EXPECTED = {'3dcodebench':212,'3dharnessbench':100,'animation2code':214,'animation2web':214,
            '4dcodebench':200,'code2video_compass_v2v':60,'cc_hard':128,'vfig':598,'drawai_bench':80}
FFPROBE=DATA.parent/'runtime/bin/ffprobe'


def inspect(path):
    if not path.is_file():return dict(path=str(path),status='missing')
    try:
        if path.suffix.lower() in ['.png','.jpg','.jpeg','.webp']:
            with Image.open(path) as im:
                im.load();info={'width':im.width,'height':im.height}
        elif path.suffix.lower()=='.mp4':
            r=subprocess.run([str(FFPROBE),'-v','error','-show_entries','format=duration:stream=codec_type,width,height','-of','json',str(path)],capture_output=True,text=True,timeout=30,check=True)
            info=json.loads(r.stdout)
            assert float(info['format']['duration'])>0
            assert any(s.get('codec_type')=='video' for s in info['streams'])
        else:info={}
        return dict(path=str(path),status='ok',bytes=path.stat().st_size,sha256=sha(path),info=info)
    except Exception as error:
        return dict(path=str(path),status='error',error=str(error))


def main():
    report={'seed':SEED,'benchmarks':{},'structural_errors':[]}
    all_inputs=set()
    for name,relative in PATHS.items():
        root=DATA/relative
        rows=[json.loads(l) for l in (root/'full/manifest.jsonl').read_text().splitlines()]
        sub=[json.loads(l) for l in (root/'subset32/manifest.jsonl').read_text().splitlines()]
        ids=[r['id'] for r in rows];subids=[r['id'] for r in sub]
        expected=sorted(random.Random(SEED).sample(sorted(ids),min(32,len(ids))))
        errors=[]
        missing_references=[]
        if len(ids)!=EXPECTED[name]:errors.append('unexpected cohort size')
        if len(set(ids))!=len(ids):errors.append('duplicate IDs')
        if subids!=expected:errors.append('subset differs from deterministic sample')
        byid={r['id']:r for r in rows}
        if any(r!=byid[r['id']] for r in sub):errors.append('subset row differs from full')
        for r in rows:
            for field in ['inputs','private_references']:
                for role,rel in r[field].items():
                    p=DATA/rel
                    if not p.resolve().is_relative_to(DATA):errors.append('asset escapes data root')
                    link=root/'full/samples'/r['id']/('input' if field=='inputs' else 'private')/role
                    if not link.is_symlink() or link.resolve()!=p.resolve():errors.append('sample link mismatch')
                    if field=='inputs':all_inputs.add(p)
                    elif not p.is_file():missing_references.append(str(p))
        summary=json.loads((root/'summary.json').read_text())
        report['benchmarks'][name]={**summary,'structural_errors':errors,'actual_missing_reference_paths':missing_references}
        report['structural_errors'].extend([name+': '+e for e in errors])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        media=list(pool.map(inspect,sorted(all_inputs)))
    dump((ROOT/'receipts').resolve()/'input_integrity.json',media)
    report['input_files']=len(media)
    report['input_file_failures']=[r for r in media if r['status']!='ok']
    bad={r['path'] for r in report['input_file_failures']}
    media_by_path={r['path']:r for r in media}
    for name,relative in PATHS.items():
        rows=[json.loads(l) for l in (DATA/relative/'full/manifest.jsonl').read_text().splitlines()]
        report['benchmarks'][name]['decoded_ready']=sum(all(str(DATA/p) not in bad for p in r['inputs'].values()) for r in rows)
        subset_ids=set(json.loads((DATA/relative/'subset32/ids.json').read_text()))
        report['benchmarks'][name]['subset_decoded_ready']=sum(r['id'] in subset_ids and all(str(DATA/p) not in bad for p in r['inputs'].values()) for r in rows)
        if name=='code2video_compass_v2v':
            interval_errors=[]
            for row in rows:
                m=media_by_path[str(DATA/row['inputs']['target.mp4'])]
                if m['status']=='ok':
                    start,end=row['metadata']['interval']
                    actual=float(m['info']['format']['duration'])
                    if start is None or end is None or abs(actual-(end-start))>0.25:
                        interval_errors.append({'id':row['id'],'official_interval':[start,end],'actual_duration':actual})
            report['benchmarks'][name]['interval_errors']=interval_errors
            report['benchmarks'][name]['decoded_ready']-=len(interval_errors)
            report['benchmarks'][name]['subset_decoded_ready']-=sum(r['id'] in subset_ids for r in interval_errors)
    report['sources']={}
    for p in sorted((ROOT/'sources').iterdir()):
        if (p/'.git').exists():
            r=subprocess.run(['git','-C',str(p),'rev-parse','HEAD'],capture_output=True,text=True,check=True)
            report['sources'][p.name]=r.stdout.strip()
    report['complete_public_inputs']=not report['input_file_failures']
    report['valid_compass_intervals']=not report['benchmarks']['code2video_compass_v2v']['interval_errors']
    report['complete_public_references']=not any(v['actual_missing_reference_paths'] for v in report['benchmarks'].values())
    report['official_full_compass_released']=False
    report['scope']='data preparation only; no model evaluation or GPU job started'
    dump((ROOT/'receipts').resolve()/'audit.json',report)
    for n,r in report['benchmarks'].items():print(n,r['count'],r['decoded_ready'],r['subset_count'],r['structural_errors'])
    if report['structural_errors']:raise SystemExit(1)


if __name__=='__main__':main()
