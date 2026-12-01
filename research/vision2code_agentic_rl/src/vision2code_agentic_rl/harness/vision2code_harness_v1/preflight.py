"""Render real programs through every static/temporal backend before GPU launch."""

import argparse
import asyncio
import json
from pathlib import Path
from .config import Vision2CodeConfig
from .backend import UnifiedHarness
from vision2code.core.store import Store, atomic, canonical
from vision2code.core.types import Observation, Result
from vision2code.task_registry import domain


SOURCES={
 'svg':'<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128"><rect x="10" y="30" width="30" height="40" fill="red"><animate attributeName="x" from="10" to="80" dur="1s" fill="freeze"/></rect></svg>',
 'html':'<!doctype html><html><body style="margin:0;background:white"><div id="box" style="position:absolute;top:30px;width:30px;height:40px;background:red"></div><script>window.__VISION2CODE_SET_TIME__=t=>document.getElementById("box").style.left=(10+70*t)+"px";window.__VISION2CODE_SET_TIME__(0);window.__VISION2CODE_READY__=true;</script></body></html>',
 'threejs':'''<!doctype html><html><body style="margin:0"><script type="module">
import * as THREE from './three.module.js';
const scene=new THREE.Scene();scene.background=new THREE.Color('white');
const camera=new THREE.PerspectiveCamera(45,1,0.1,100);camera.position.set(0,0,5);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setSize(128,128);document.body.appendChild(renderer.domElement);
const box=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshBasicMaterial({color:'red'}));scene.add(box);
window.__VISION2CODE_SET_TIME__=t=>{box.position.x=t;box.rotation.y=t;renderer.render(scene,camera);};
window.__VISION2CODE_SET_TIME__(0);window.__VISION2CODE_READY__=true;
</script></body></html>''',
 'blender':'''import bpy
bpy.ops.mesh.primitive_cube_add(size=2)
obj=bpy.context.object
mat=bpy.data.materials.new('red');mat.diffuse_color=(1,0,0,1);obj.data.materials.append(mat)
obj.scale=(1,1,1);obj.keyframe_insert(data_path='scale',frame=1)
obj.scale=(1,1,0.2);obj.keyframe_insert(data_path='scale',frame=25)
bpy.context.scene.render.fps=24
bpy.context.scene.frame_set(1)
''',
 'chart':'''import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(2,2))
ax.set_xlim(0,2);ax.set_ylim(0,2)
ax.scatter([0.3+VISION2CODE_TIME],[1],s=1000,c='red')
''',
}


async def run(args):
    c=Vision2CodeConfig.model_validate_json(args.config.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for kind in args.kinds:
        store=Store(args.output/kind/'store');h=UnifiedHarness(store,c.runtime_profiles)
        dialect='python' if kind=='chart' else 'native'
        spec=domain(kind,dialect=dialect)
        assets={}
        if kind=='threejs':assets={'three.module.js':store.put(c.threejs_asset.read_bytes(),'text/javascript')}
        ref=store.artifact(kind,spec['entrypoint'],{spec['entrypoint']:SOURCES[kind]},assets=assets,dialect=dialect)
        for mode in ('image','video'):
            if kind == 'svg':
                import re
                source = re.sub(r'<animate\b[^>]*/>', '', SOURCES[kind]) if mode == 'image' else SOURCES[kind]
                ref = store.artifact(kind, spec['entrypoint'], {spec['entrypoint']: source}, dialect=dialect)
            profile=c.task_profiles[('video_' if mode=='video' else '')+kind]
            execution=await h.execute(kind,ref,{'runtime_profile':profile})
            ex=store.json(execution,Result)
            obs=[Observation(id=f'f{i}',width=128,height=128,time_seconds=t,readiness='webgl' if kind=='threejs' else 'document')
                 for i,t in enumerate([0,1] if mode=='video' else [0])]
            rendered=await h.render(kind,ref,{'execution_ref':execution,'observations':obs})
            ren=store.json(rendered,Result)
            distinct=len({im.blob.sha256 for im in ren.images})
            passed=ex.status=='ok' and ren.status=='ok' and len(ren.images)==len(obs) and (mode=='image' or distinct==2)
            receipt=dict(kind=kind,mode=mode,passed=passed,execution=ex.model_dump(mode='json'),render=ren.model_dump(mode='json'))
            receipts.append(receipt)
            atomic(args.output/'results.json',canonical(receipts))
            print(json.dumps(dict(kind=kind,mode=mode,passed=passed,execution=ex.status,render=ren.status,distinct=distinct)),flush=True)
    if not all(r['passed'] for r in receipts):raise SystemExit(1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kinds',nargs='+',choices=list(SOURCES),default=list(SOURCES))
    asyncio.run(run(p.parse_args()))


if __name__=='__main__':main()
