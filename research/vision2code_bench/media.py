"""Acquire externally hosted reference videos without changing task membership."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

from download import fetch
from prepare import DATA, ROOT, dump, sha

RUNTIME = (ROOT/'data').resolve().parent/'runtime'
ENV = {**os.environ, 'PATH': str(RUNTIME/'bin')+os.pathsep+os.environ['PATH'], 'PYTHONDONTWRITEBYTECODE': '1'}


def real_case(clip):
    root=DATA/'video2code/4dcodebench/raw/real';out=root/'videos'/f'{clip["case"]}.mp4'
    log=(ROOT/'receipts').resolve()/'4d_external_logs'/f'{clip["case"]}.log';log.parent.mkdir(exist_ok=True)
    url=clip['download']
    probes=(ROOT/'receipts').resolve()/'4d_public_cdn_probe.json'
    if probes.exists():
        candidate=next((p for p in json.loads(probes.read_text()) if p['case']==clip['case'] and p.get('status')==200),None)
        if candidate:
            # Same public Pexels asset ID and exact filename from the official recipe.
            # Preserve the official page URL and the actually used CDN URL separately.
            url=candidate['url']
    try:
        if not out.exists():
            fetch(url, root/'downloads'/clip['file'])
            cmd=[str(RUNTIME/'bin/python'),str(root/'scripts/prepare_videos.py'),'--downloads',str(root/'downloads'),'--out',str(root/'videos'),clip['case']]
            with log.open('w') as f:
                subprocess.run(cmd,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
        probe(out)
        return dict(id=clip['case'],status='ok',path=str(out),sha256=sha(out),source=clip['download'],download_url=url)
    except Exception as exc:
        return dict(id=clip['case'],status='error',error=str(exc),source=clip['download'],log=str(log))


def probe(path):
    r=subprocess.run([str(RUNTIME/'bin/ffprobe'),'-v','error','-show_entries','format=duration','-of','json',str(path)],capture_output=True,text=True,timeout=30,check=True)
    duration=float(json.loads(r.stdout)['format']['duration'])
    if duration<=0:raise ValueError('Non-positive video duration')
    return duration


def compass_case(row):
    root=DATA/'video2code/code2video_compass_v2v';p=root/'materialized'/row['task_id'];p.mkdir(parents=True,exist_ok=True)
    log=p/'media_download.log';source=p/'source.mp4';out=p/'target.mp4'
    try:
        if not out.exists():
            if not source.exists():
                cmd=[str(RUNTIME/'bin/python'),'-m','yt_dlp','--no-playlist','--socket-timeout','20','--retries','1','--fragment-retries','1','--merge-output-format','mp4','--remux-video','mp4','-f','bv*+ba/b','-o',str(p/'source.%(ext)s'),row['reference_url']]
                with log.open('w') as f:
                    subprocess.run(cmd,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=240,check=True)
            start=row.get('keyclip_start_s');end=row.get('keyclip_end_s')
            if start is None or end is None or end<=start:raise ValueError('Missing or invalid official clip interval')
            if probe(source)+0.25<end:raise ValueError('Source is shorter than the official clip endpoint')
            # Preserve source resolution and cadence; the exact interval is part of the task.
            partial=p/'target.partial.mp4'
            cmd=[str(RUNTIME/'bin/ffmpeg'),'-nostdin','-v','error','-y','-i',str(source),'-ss',str(start),'-t',str(end-start),'-map','0:v:0','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(partial)]
            with log.open('a') as f:subprocess.run(cmd,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=300,check=True)
            if abs(probe(partial)-(end-start))>0.25:raise ValueError('Extracted clip duration differs from the official interval')
            partial.replace(out)
        duration=probe(out)
        if abs(duration-(row['keyclip_end_s']-row['keyclip_start_s']))>0.25:
            raise ValueError('Saved clip duration differs from the official interval')
        return dict(id=row['task_id'],status='ok',path=str(out),sha256=sha(out),duration=duration,source=row['reference_url'],interval=[row.get('keyclip_start_s'),row.get('keyclip_end_s')])
    except Exception as exc:
        return dict(id=row['task_id'],status='error',error=str(exc),source=row['reference_url'],log=str(log))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=['4d_real','compass']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.name=='4d_real':
        rows=json.loads((DATA/'video2code/4dcodebench/raw/real/scripts/link_only_clips.json').read_text());fn=real_case
    else:
        rows=[json.loads(l) for l in (DATA/'video2code/code2video_compass_v2v/raw/preview/v2v/records.jsonl').read_text().splitlines()];fn=compass_case
    result=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(fn,rows):
            result.append(row);print(row['id'],row['status'],flush=True)
            dump((ROOT/'receipts').resolve()/(args.name+'_media.json'),result)
