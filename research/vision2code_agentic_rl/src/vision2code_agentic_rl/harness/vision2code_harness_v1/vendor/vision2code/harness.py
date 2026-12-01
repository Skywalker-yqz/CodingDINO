from __future__ import annotations

from vision2code.core.async_io import run_io

import ast
import asyncio
import base64
import hashlib
import io
import json
import time
from pathlib import Path

from PIL import Image, ImageStat

from .core.store import Store, digest
from .core.types import (Artifact, Blob, Diagnostic, ExecutionParams, ImageInput,
                         Observation, RenderParams, Result)


class Harness:
    """The single execute/render dispatch surface used by recipes and model tools."""

    def __init__(self, store: Store, runtime_profiles: dict):
        self.store, self.profiles = store, runtime_profiles
        self._locks = {}

    def _profile(self, name, task_type):
        p = self.profiles.get(name)
        if p is None or task_type not in p.get('task_types', []):
            raise ValueError('Runtime profile not allowed for task type')
        return p

    def runtime_identity(self, profile):
        paths = [*Path(__file__).parent.joinpath('runtime').glob('*.py'),
                 *Path(__file__).parent.joinpath('_vendor/blender').glob('*.py'),
                 Path(__file__).parent/'_vendor/browser_metrics.py', Path(__file__).with_name('static.py'),Path(__file__)]
        sources = {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        runtime = Path(profile.get('base', '/tmp/vision2code-runtime-v2'))/'manifest.json'
        if profile.get('config',{}).get('jail'):
            runtime=Path(profile['config']['jail'])/'runtime_manifest.json'
        manifest = hashlib.sha256(runtime.read_bytes()).hexdigest() if runtime.exists() else 'not_installed'
        render_manifest=Path(profile['render_base'])/'manifest.json' if profile.get('render_base') else None
        render_identity=hashlib.sha256(render_manifest.read_bytes()).hexdigest() if render_manifest and render_manifest.exists() else None
        return digest({'profile':profile,'sources':sources,'runtime_manifest':manifest,'render_runtime_manifest':render_identity})

    def _result(self, op, task_type, artifact, runtime, params, status='ok', **kw):
        return Result(operation=op, task_type=task_type, status=status, artifact_ref=artifact,
                      runtime_identity=runtime, params_hash=digest(params), **kw)

    async def execute(self, task_type, artifact, execution_params):
        params = ExecutionParams.model_validate(execution_params)
        a = (await run_io(self.store.verify_artifact, artifact, task_type))
        profile = self._profile(params.runtime_profile, task_type)
        identity = (await run_io(self.runtime_identity, profile))
        key = digest(['execute',artifact,params,identity])
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = (await run_io(self.store.cache_get, 'execute', key))
            if cached:
                return cached
            start = time.monotonic()
            from .static import check
            issue=check(task_type,(await run_io(self.store.read, a.files[a.entrypoint])).decode(),a.dialect)
            if issue:
                result=self._result('execute',task_type,artifact,identity,params,'failed',
                    diagnostics=[Diagnostic(code=issue,kind='input')])
            elif sum(b.size for b in a.files.values()) > profile.get('max_source_bytes', 2_000_000):
                result = self._result('execute',task_type,artifact,identity,params,'failed',
                    diagnostics=[Diagnostic(code='source_byte_budget',kind='input')])
            elif task_type in ('ascii','chart'):
                result = await self._figure('execute',a,artifact,params,profile,identity)
            elif task_type == 'blender':
                result = await self._blender(a, artifact, params, profile, identity)
            else:
                if task_type in ('html','threejs') and a.dialect not in ('native','html'):
                    result = self._result('execute',task_type,artifact,identity,params,'unknown',
                        diagnostics=[Diagnostic(code='build_runtime_not_installed',message='TS/R3F requires a locked isolated bundler profile')])
                else:
                    result = await self._jail('execute',a,artifact,params,profile,identity,
                        [Observation(readiness='webgl' if task_type=='threejs' else 'document')])
            result.seconds = time.monotonic()-start
            result.extensions['runtime_profile'] = params.runtime_profile
            ref = (await run_io(self.store.put_json, result))
            # Infrastructure failures are recorded but are never durable success-cache entries.
            if result.status == 'ok':(await run_io(self.store.cache_put, 'execute',key,ref))
            return ref

    async def render(self, task_type, artifact, render_params):
        params = RenderParams.model_validate(render_params)
        a = (await run_io(self.store.verify_artifact, artifact,task_type))
        execution = (await run_io(self.store.json, params.execution_ref,Result))
        if execution.operation != 'execute' or execution.artifact_ref != artifact or execution.task_type != task_type:
            raise ValueError('Execution evidence belongs to another artifact or operation')
        profile = self._profile(execution.extensions['runtime_profile'],task_type)
        identity = (await run_io(self.runtime_identity, profile))
        if identity != execution.runtime_identity:
            raise ValueError('Runtime changed since execution')
        key = digest(['render',artifact,params,identity])
        lock = self._locks.setdefault(key,asyncio.Lock())
        async with lock:
            cached = (await run_io(self.store.cache_get, 'render',key))
            if cached:return cached
            start = time.monotonic()
            if execution.status != 'ok':
                # render implicitly executes new source. Surface that failure so
                # the caller can repair it without a second execute just for logs.
                result = self._result('render',task_type,artifact,identity,params,execution.status,
                    diagnostics=execution.diagnostics or [Diagnostic(
                        code='execution_not_verified',
                        message='Execution did not succeed; inspect the referenced execution before rendering.')])
            elif task_type in ('ascii','chart'):
                result = await self._figure('render',a,artifact,params,profile,identity,execution)
            elif task_type == 'blender':
                result = await self._blender_render(a,artifact,params,execution,profile,identity)
            else:
                result = await self._jail('render',a,artifact,params,profile,identity,params.observations)
            result.seconds = time.monotonic()-start
            result.extensions['runtime_profile'] = execution.extensions['runtime_profile']
            result.extensions['execution_ref'] = params.execution_ref.model_dump()
            result.extensions['observations'] = [o.model_dump() for o in params.observations]
            ref = (await run_io(self.store.put_json, result))
            if result.status == 'ok':(await run_io(self.store.cache_put, 'render',key,ref))
            return ref

    async def _figure(self,op,a,ref,params,profile,identity,execution=None):
        from .runtime import jail_runtime
        if a.task_type=='chart' and a.dialect!=profile.get('dialect'):
            raise ValueError('Chart dialect/runtime mismatch')
        cfg={'base':profile.get('render_base',profile['base']) if op=='render' else profile['base'],'trusted_worker_source':str(Path(__file__).parent/'runtime/figure_worker.py'),
             'timeout_sec':getattr(params,'timeout_seconds',120),'jail_memory_bytes':profile.get('memory_bytes',2*1024**3)}
        proof_key=digest([identity,cfg['base']]);proofs=getattr(self,'_figure_proofs',{});self._figure_proofs=proofs
        ready=proofs.get(proof_key)
        if not ready:
            ready=await asyncio.to_thread(jail_runtime.environment,cfg)
            if ready['status']=='ready':proofs[proof_key]={'status':'ready'}
        if ready['status']!='ready':return self._result(op,a.task_type,ref,identity,params,'unknown',diagnostics=[Diagnostic(code=ready['reason'])])
        payload={'operation':op,'task_type':a.task_type,'entrypoint':a.entrypoint,'dialect':a.dialect,
                 'runtime_options':profile.get('options',{}),'observations':[o.model_dump() for o in getattr(params,'observations',[])],
                 'files':{p:base64.b64encode((await run_io(self.store.read, b))).decode() for p,b in {**a.files,**a.assets}.items()}}
        if op=='render' and a.task_type=='chart':
            if 'figure.png' not in execution.artifacts:
                return self._result(op,a.task_type,ref,identity,params,'unknown',diagnostics=[Diagnostic(code='missing_compiled_figure')])
            payload['compiled_png']=base64.b64encode((await run_io(self.store.read, execution.artifacts['figure.png']))).decode()
        raw=await asyncio.to_thread(jail_runtime.execute,payload,cfg)
        status=raw.get('status','unknown');status=status if status in ('ok','failed') else 'unknown'
        artifacts={name:(await run_io(self.store.put, base64.b64decode(v['data'],validate=True),v['media_type'])) for name,v in raw.get('artifacts',{}).items()}
        images=[];metrics={}
        for o in raw.get('observations',[]):
            image=(await run_io(self.store.put, base64.b64decode(o['png'],validate=True),'image/png'))
            images.append(ImageInput(blob=image,role='candidate_render',observation_id=o['observation_id']))
            metrics[o['observation_id']]=o['metrics']
        if status=='ok' and op=='render' and not images:status='unknown'
        return self._result(op,a.task_type,ref,identity,params,status,images=images,artifacts=artifacts,
             diagnostics=[] if status=='ok' else [Diagnostic(code=raw.get('reason','figure_worker_failed'),message=raw.get('message',raw.get('diagnostic',''))[-3000:],kind='model' if status=='failed' else 'infrastructure')],
             extensions={'metrics':metrics,'execution_metrics':raw.get('metrics',{}),'isolation':'chroot_unique_uid_seccomp','isolation_probe':'passed'})

    async def _jail(self, op, a, ref, params, profile, identity, observations):
        from .runtime import jail_runtime
        base = Path(profile.get('base','/tmp/vision2code-runtime-v2'))
        try:
            ready = await asyncio.to_thread(jail_runtime.environment,{'base':str(base)})
            if ready['status'] != 'ready':
                return self._result(op,a.task_type,ref,identity,params,'unknown',
                    diagnostics=[Diagnostic(code=ready['reason'])])
            files = {p:base64.b64encode((await run_io(self.store.read, b))).decode() for p,b in {**a.files,**a.assets}.items()}
            payload = {'task_type':a.task_type,'entrypoint':a.entrypoint,'files':files,
                       'observations':[o.model_dump() for o in observations],
                       'settle_ms':getattr(params,'settle_ms',350), 'svg_renderer':profile.get('svg_renderer','cairo')}
            temporal = profile.get('temporal')
            worker = {}
            if temporal:
                payload['temporal'] = temporal
                worker['trusted_worker_source'] = str(Path(__file__).parent/'runtime'/'temporal_worker.py')
            raw = await asyncio.to_thread(jail_runtime.execute_render,payload,
                    {'base':str(base),'timeout_sec':getattr(params,'timeout_seconds',profile.get('timeout_seconds',120)),'jail_memory_bytes':profile.get('memory_bytes',2*1024**3),'cpu_seconds':profile.get('cpu_seconds',45),**worker})
            status = raw.get('status')
            if status != 'ok':
                kind = 'model' if status=='failed' else 'infrastructure'
                return self._result(op,a.task_type,ref,identity,params,'failed' if status=='failed' else 'unknown',
                    diagnostics=[Diagnostic(code=raw.get('reason','jail_failed'),message=raw.get('message',raw.get('diagnostic',''))[-3000:],kind=kind)],
                    artifacts={'worker_response':(await run_io(self.store.put_json, raw))})
            images=[];metrics={}
            for o in raw['observations']:
                data=base64.b64decode(o.pop('png'),validate=True)
                image=(await run_io(self.store.put, data,'image/png'))
                # Decode only bounded, locally produced PNGs and preserve their original pixels.
                with Image.open(io.BytesIO(data)) as im:
                    if im.width*im.height>4096**2:raise ValueError('Oversized renderer output')
                    stat=ImageStat.Stat(im.convert('RGB'))
                    o['metrics']['pixel_stddev']=sum(stat.stddev)/3
                images.append(ImageInput(blob=image,role='candidate_render',observation_id=o['observation_id']))
                metrics[o['observation_id']]=o['metrics']
            return self._result(op,a.task_type,ref,identity,params,images=images,extensions={'metrics':metrics,'isolation':'chroot_unique_uid_seccomp','isolation_probe':'passed','runtime_metrics':raw.get('_runtime_metrics',{}),**({'temporal':raw['temporal']} if 'temporal' in raw else {})})
        except Exception as exc:
            return self._result(op,a.task_type,ref,identity,params,'unknown',
                diagnostics=[Diagnostic(code=type(exc).__name__,message=str(exc)[-2400:])])

    def _blender_config(self,profile, resolution=None):
        from ._vendor.blender.compat import BlenderConfig
        config=dict(profile['config'])
        if resolution:config['resolution']=resolution
        return BlenderConfig.model_validate(config)

    async def _blender(self,a,ref,params,profile,identity):
        from ._vendor.blender.executor import BlenderExecutor
        config=self._blender_config(profile)
        source=(await run_io(self.store.read, a.files[a.entrypoint])).decode()
        workspace={name:(await run_io(self.store.read, blob)).decode() for name,blob in a.files.items()}
        try:
            for name,text in workspace.items():
                if name.endswith('.py'):ast.parse(text,filename=name)
        except SyntaxError as e:
            return self._result('execute','blender',ref,identity,params,'failed',
                diagnostics=[Diagnostic(code='python_syntax',message=str(e),kind='model')])
        folder=self.store.root/'work'/'blender'/digest([ref,params,identity])
        try:
            assets={name:(await run_io(self.store.read, blob)) for name,blob in a.assets.items()}
            report=await BlenderExecutor(config).execute({'id':'build','scope':'object','requirements':{},'targets':[],'image_size':[512,512]},source,folder,
                workspace=workspace,assets=assets,entrypoint=a.entrypoint)
            artifacts={p.name:(await run_io(self.store.put, (await run_io(p.read_bytes)),'image/png' if p.suffix=='.png' else 'application/octet-stream'))
                       for p in folder.iterdir() if p.is_file() and p.name in ('color.png','white.png','alternate.png','silhouette.png','scene.blend','execution.json','execution.log')}
            status='ok' if report.get('status')=='ok' else 'failed'
            return self._result('execute','blender',ref,identity,params,status,artifacts=artifacts,
                extensions={'report':report,'isolation':'chroot_uid_seccomp','scope':'object','supported_assets':'native_workspace_v2',
                            'workspace_entrypoint':a.entrypoint,'source_files':list(a.files),'asset_files':list(a.assets)})
        except Exception as exc:
            return self._result('execute','blender',ref,identity,params,'unknown',
                diagnostics=[Diagnostic(code=type(exc).__name__,message=str(exc)[-2000:])])

    async def _blender_render(self,a,ref,params,execution,profile,identity):
        from ._vendor.blender.executor import BlenderExecutor
        if 'scene.blend' not in execution.artifacts:
            return self._result('render','blender',ref,identity,params,'unknown',diagnostics=[Diagnostic(code='missing_scene')])
        images=[];reports={}
        for o in params.observations:
            if o.actions:
                return self._result('render','blender',ref,identity,params,'unknown',diagnostics=[Diagnostic(code='unsupported_blender_observation')])
            folder=self.store.root/'work'/'views'/digest([ref,o,identity])
            config=self._blender_config(profile,max(o.width,o.height))
            view=o.camera
            if view and not {'azimuth','elevation','zoom','projection'}<=view.keys():
                return self._result('render','blender',ref,identity,params,'unknown',diagnostics=[Diagnostic(code='unsupported_camera_fields')])
            try:
                # Reopen the actual delivered scene; source code is not executed in view mode.
                report=await BlenderExecutor(config).execute({'id':'view','scope':'scene','requirements':{},'targets':[],'image_size':[o.width,o.height], 'time_seconds':o.time_seconds, 'frame':o.frame},
                    (await run_io(self.store.read, a.files[a.entrypoint])).decode(),folder,mode='view',
                    scene=self.store.path(execution.artifacts['scene.blend']),view=view)
                if report.get('status')!='ok':
                    return self._result('render','blender',ref,identity,params,'failed',extensions={'report':report})
                with Image.open(folder/'color.png') as im:
                    if config.background == 'white':
                        # Preserve world illumination; composite transparent film
                        # onto exact white after the scene's color management.
                        rgba=im.convert('RGBA')
                        background=Image.new('RGBA',rgba.size,'white')
                        background.alpha_composite(rgba)
                        rendered=background.convert('RGB')
                    else:
                        rendered=im.convert('RGB')
                    encoded=io.BytesIO();rendered.save(encoded,format='PNG')
                    std=sum(ImageStat.Stat(rendered).stddev)/3
                image=(await run_io(self.store.put, encoded.getvalue(),'image/png'))
                images.append(ImageInput(blob=image,role='candidate_render',observation_id=o.id))
                reports[o.id]={'pixel_stddev':std,'camera':report.get('camera'),'reopen_verified':True,
                               'background':config.background}
            except Exception as exc:
                return self._result('render','blender',ref,identity,params,'unknown',diagnostics=[Diagnostic(code=type(exc).__name__,message=str(exc)[-2000:])])
        return self._result('render','blender',ref,identity,params,images=images,extensions={'metrics':reports,'isolation':'chroot_uid_seccomp'})
