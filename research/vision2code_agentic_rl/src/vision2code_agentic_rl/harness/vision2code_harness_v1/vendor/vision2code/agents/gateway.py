from vision2code.core.async_io import run_io
"""Version-bound observations and transactional native files for all agent engines."""
import asyncio
import base64
import fnmatch
import io
import json
from pathlib import Path

from PIL import Image, ImageChops

from ..core.store import atomic, canonical, digest
from ..core.types import Artifact, Blob, Result, Task
from ..tools import ToolGateway
from .patch import apply as apply_patch
from .domains import domain, validate
from .observations import difference_stats, workspace_path


def schema(name, properties, required=()):
    return {'type':'function','function':{'name':name,'description':DESCRIPTIONS.get(name,name),
            'parameters':{'type':'object','properties':properties,'required':list(required),'additionalProperties':False}}}


DESCRIPTIONS = {
 'read_file':'Read UTF-8 source, supplied read-only text assets, analysis scripts or immutable logs. Use 1-based offset/limit for lines, or zero-based start_char/max_chars to expand a long numeric line. Default output is capped at 8192 bytes; no underlying evidence is discarded.',
 'apply_patch':'Transactionally add, update or delete native source or analysis helper files using *** Begin Patch / *** Add File: path / *** Update File: path / @@ / *** End Patch. A rejected patch applies no changes. Add lines start with +; update hunks need exact matching context.',
 'shell_command':'Run a bounded shell in an offline private workspace. Use quoted heredocs, cat, sed, grep or python3.12. No host files, credentials or network. Native target rendering must use execute/render, never Shell. Crops and analysis plots are allowed but are not verified renders. Failed commands commit no source changes. Output is a short preview plus a full log reference; set output_chars up to 8192 when planned measurements need their values in this same response.',
 'render':'Execute if necessary and render the CURRENT artifact under fixed task observations. Returns the rendered pixels, immutable image names, hashes and revision. Blender also returns camera projection and scene bounds.',
 'view_image':'View up to 8 labeled crops in one image. Use regions=[{path,bbox:[x0,y0,x1,y1],label}] for independent crops; a top-level path supplies the default for regions without a path. compare_current=true pairs target and current rendered code, with optional compare_bboxes. Set include_diff=true to add a difference image and full/crop MAE and RMSE in the same response. Coordinates are original source pixels; returned panels map collage pixels back to source. Legacy path/paths/bbox still work.',
 'img_diff':'Compare two equal-size images, return an absolute pixel difference image and MAE/RMSE diagnostics. These metrics do not certify fidelity.',
 'restore_candidate':'Restore a 1-based candidate index from prior render results without execution. Source, execution and images are restored together.',
 'finish':'Submit the existing, edited entrypoint path with a successful render of its current revision. Returns no training acceptance.',
}


class AgentGateway(ToolGateway):
    def __init__(self, harness, task_ref, artifact_ref, directory, profile, limits):
        super().__init__(harness,task_ref,artifact_ref,directory,{'actions':limits.get('max_tool_calls',32),'executions':limits.get('max_executions',limits.get('max_renders',6))})
        self.profile=profile; self.limits=limits
        policy=limits.get('quality_stop',{})
        if policy.get('enabled') and (policy.get('mode')!='production' or self.task.split not in ('train','adaptation_dev')):
            raise ValueError('Online quality stopping is restricted to production train/adaptation_dev')
        self.state.setdefault('revision',0); self.state.setdefault('images',{})
        self.state.setdefault('candidates',[]); self.state.setdefault('analysis',{})
        self.state.setdefault('render_count',0)
        from .bootstrap import image_paths,install
        for path,img in image_paths(self.task):
            self.state['images'][path]=img.blob.model_dump()
        install(self)
        if self.task.input_modality == 'video':
            from .video_input import install as install_video
            install_video(self)
        self.save()

    def declarations(self):
        string={'type':'string'};integer={'type':'integer','minimum':1}
        return [
          schema('read_file',{'file_path':string,'offset':integer,'limit':integer,'start_char':{'type':'integer','minimum':0},'max_chars':{'type':'integer','minimum':1,'maximum':8192}},['file_path']),
          schema('list_dir',{'dir_path':string},['dir_path']),schema('grep_files',{'pattern':string,'include':string},['pattern']),
          schema('apply_patch',{'input':string},['input']),schema('shell_command',{'command':string,'output_chars':{'type':'integer','minimum':256,'maximum':8192}},['command']),
          schema('execute',{'task_type':{'const':self.task.task_type}},['task_type']),
          schema('render',{'task_type':{'const':self.task.task_type},**({'timestamps':{'type':'array','items':{'type':'number','minimum':0},'minItems':1,'maxItems':32,'description':'Optional actual reference times. Omit to render the complete declared scoring timeline.'}} if self.task.input_modality=='video' else {})},['task_type']),
          schema('reward',{'task_type':{'const':self.task.task_type}},['task_type']),
          schema('view_image',{'path':string,'paths':{'type':'array','items':string,'minItems':1,'maxItems':8},'observation_id':string,'bbox':{'type':'array','items':{'type':'integer'},'minItems':4,'maxItems':4},'max_size':{'type':'integer','minimum':128,'maximum':2048},'regions':{'type':'array','minItems':1,'maxItems':8,'items':{'type':'object','properties':{'path':string,'bbox':{'type':'array','items':{'type':'integer'},'minItems':4,'maxItems':4},'label':string},'additionalProperties':False}},'compare_current':{'type':'boolean'},'include_diff':{'type':'boolean'},'compare_bboxes':{'type':'array','maxItems':3,'items':{'type':'array','items':{'type':'integer'},'minItems':4,'maxItems':4}},'columns':{'type':'integer','minimum':1,'maximum':4}}),
          schema('img_diff',{'paths':{'type':'array','items':string,'minItems':2,'maxItems':2}},['paths']),
          schema('restore_candidate',{'index':integer},['index']),
          schema('finish',{'message':{'type':'string','enum':[self.store.verify_artifact(self.workspace.current).entrypoint],'description':'Submit exactly this entrypoint filename; do not put a completion summary here.'}},['message'])]

    def files(self):
        a=self.store.verify_artifact(self.workspace.current)
        return {p:self.store.read(b).decode() for p,b in a.files.items()}

    def commit(self,files):
        # Validate the complete transaction before creating a new immutable version.
        validate(files,self.task.task_type,self.task.output_dialect)
        a=self.store.verify_artifact(self.workspace.current)
        if set(files)&set(a.assets):raise ValueError('Source cannot overwrite provided assets')
        entry=a.entrypoint if a.entrypoint in files else domain(self.task.task_type, dialect=self.task.output_dialect)['entrypoint']
        if entry not in files:raise ValueError('Native entrypoint is missing: '+entry)
        ref=self.store.artifact(self.task.task_type,entry,files,assets=a.assets,dialect=a.dialect,dependencies=a.dependencies)
        if ref != self.workspace.current:
            self.workspace.current=ref;self.state['revision']+=1
            self.state.pop('last_execute',None);self.state.pop('last_render',None)
        return {'status':'ok','artifact_ref':ref.model_dump(),'revision':self.state['revision'],'files':list(files)}

    def image_result(self,im,name):
        data=io.BytesIO();im.save(data,format='PNG');blob=self.store.put(data.getvalue(),'image/png')
        self.state['images'][name]=blob.model_dump()
        return {'path':name,'blob':blob.model_dump()}

    def candidates_summary(self):
        return [{'index':i+1,'revision':c['revision'],'artifact_ref':c['artifact_ref']}
                for i,c in enumerate(self.state['candidates'])
                if self.store.json(Blob.model_validate(c['render_ref']),Result).status=='ok']

    async def _call(self,name,args):
        before=self.workspace.current;analysis_before=digest(self.state['analysis'])
        try:result=await self._dispatch(name,args)
        except Exception as exc:
            result={'status':'unknown','diagnostics':[{'code':type(exc).__name__,'message':str(exc)[:1000]}]}
        result.setdefault('artifact_ref',self.workspace.current.model_dump())
        result.setdefault('revision',self.state['revision'])
        result['code_changed']=before!=self.workspace.current
        result['workspace_changed']=result['code_changed'] or analysis_before!=digest(self.state['analysis'])
        return result

    async def _dispatch(self,name,args):
        if name=='restore_candidate':
            index=args['index']
            if type(index)!=int or not 1<=index<=len(self.state['candidates']):raise ValueError('Unknown candidate index')
            c=self.state['candidates'][index-1]
            ex=(await run_io(self.store.json, Blob.model_validate(c['execution_ref']),Result))
            ren=(await run_io(self.store.json, Blob.model_validate(c['render_ref']),Result))
            if ex.status!='ok' or ren.status!='ok' or any(x.artifact_ref.model_dump()!=c['artifact_ref'] for x in (ex,ren)) or ren.extensions.get('execution_ref')!=c['execution_ref']:
                raise ValueError('Candidate lacks matching successful execution/render')
            self.workspace.current=Blob.model_validate(c['artifact_ref']);self.state['revision']+=1
            self.state['last_execute']=c['execution_ref'];self.state['last_render']=c['render_ref']
            return {'status':'ok','artifact_ref':c['artifact_ref'],'revision':self.state['revision'],'restored_candidate':index,'render_ref':c['render_ref']}
        # ToolGateway.call already checked and reserved the slot for explicit execute.
        exhausted=self.state['render_count']>=self.limits.get('max_renders',6) or (
            name!='execute' and self.state['executions']>=self.budget['executions']
        )
        if exhausted and name in ('apply_patch','shell_command','execute','render') and not (name=='render' and self.state.get('last_execute') and self.state['render_count']<self.limits.get('max_renders',6)):
            return {'status':'failed','code':'search_execution_budget_exhausted','workspace_changed':False,
                    'feedback':'No further mutations/execution. Use read_file/view_image or restore_candidate, then finish an already verified version.',
                    'candidates':(await run_io(self.candidates_summary))}
        if self.state.get('terminal'):
            return {'status':'ok', 'terminal':self.state['terminal'], 'workspace_changed':False}
        files=(await run_io(self.files))
        if name=='invalid_action':
            return {'status':'failed','diagnostics':[{'code':'invalid_tool_action','message':args.get('error','Invalid action; no changes applied')}],'workspace_changed':False,'revision':self.state['revision']}
        if name=='list_dir':
            from ..core.types import safe_relative
            path=workspace_path(args.get('dir_path',args.get('path','.')))
            if path not in ('.',''):safe_relative(path)
            a=(await run_io(self.store.verify_artifact, self.workspace.current))
            readonly=set(a.assets)|set(self.state.get('input_texts',{}))
            names=set(files)|readonly|set(self.state['images'])|set(self.state['analysis'])|set(self.state.get('logs',{}))
            return {'status':'ok','files':sorted(p for p in names if path in ('.','') or p.startswith(path+'/')),'readonly_assets':sorted(readonly),'revision':self.state['revision']}
        if name=='read_file':
            path=workspace_path(args['file_path']);text=files.get(path)
            logs=self.state.get('logs',{})
            if path not in logs:
                # Accept the exact full content hash as well as the short displayed
                # filename, only for an existing log at the same action index.
                import re
                match=re.fullmatch(r'_logs/shell_([0-9]+)_([0-9a-f]{64})\.txt',path)
                if match:
                    action,sha=match.groups();alias=f'_logs/shell_{action}_{sha[:12]}.txt'
                    if alias in logs and logs[alias]['sha256']==sha:path=alias
            if path in logs:text=(await run_io(self.store.read, Blob.model_validate(logs[path]))).decode(errors='replace')
            if text is None and path in self.state['analysis']:text=base64.b64decode(self.state['analysis'][path]).decode()
            if text is None:
                artifact = await run_io(self.store.verify_artifact, self.workspace.current)
                reference = artifact.assets.get(path)
                if reference is None and path in self.state.get('input_texts', {}):
                    reference = Blob.model_validate(self.state['input_texts'][path])
                if reference is not None:
                    raw = await run_io(self.store.read, reference)
                    try:text = raw.decode('utf-8')
                    except UnicodeDecodeError as exc:
                        raise ValueError('Provided asset is binary, not UTF-8 text; use view_image for images') from exc
            if text is None:raise ValueError('Text file is not visible to this episode')
            if 'start_char' in args:
                begin=args['start_char'];length=args.get('max_chars',4096)
                if type(begin)!=int or begin<0 or type(length)!=int or not 1<=length<=8192:raise ValueError('Invalid character range')
                chunk=text[begin:begin+length]
                return {'status':'ok','text':chunk,'start_char':begin,'next_char':begin+len(chunk) if begin+len(chunk)<len(text) else None,'total_chars':len(text),'revision':self.state['revision']}
            offset=args.get('offset',1);limit=args.get('limit',120)
            if type(offset)!=int or type(limit)!=int or offset<1 or limit<1:raise ValueError('Positive integer line range required')
            output='\n'.join(f'{i}: {line}' for i,line in enumerate(text.splitlines(),1) if offset<=i<offset+limit)
            return {'status':'ok','text':output.encode()[:8192].decode(errors='replace'),'revision':self.state['revision'],'total_lines':len(text.splitlines()),'byte_limit_reached':len(output.encode())>8192,'requested_line_range':[offset,offset+limit-1]}
        if name=='grep_files':
            import re
            regex=re.compile(args['pattern']);found=[]
            for path,text in files.items():
                if not fnmatch.fnmatch(path,args.get('include','*')):continue
                found.extend(f'{path}:{i}: {line[:300]}' for i,line in enumerate(text.splitlines(),1) if regex.search(line))
            return {'status':'ok','matches':found[:30],'total_matches':len(found),'refine_search':len(found)>30}
        if name=='apply_patch':
            scratch={p:base64.b64decode(b).decode('utf-8') for p,b in self.state['analysis'].items() if p.endswith(('.py','.txt','.json','.csv','.md'))}
            import re
            patch=re.sub(r'(?m)^(\*\*\* (?:Add|Update|Delete) File: )/tmp/work/',r'\1',args['input'])
            patched=apply_patch({**files,**scratch},patch,self.task.task_type,validate_result=False)
            native={p:v for p,v in patched.items() if Path(p).suffix.lower() in domain(self.task.task_type, dialect=self.task.output_dialect)['extensions']}
            extra={p:v for p,v in patched.items() if p not in native}
            if any(p in self.state['images'] or p in self.state.get('input_texts',{}) or p in self.store.verify_artifact(self.workspace.current).assets for p in extra):raise ValueError('Read-only path')
            if any(len(v.encode())>16777216 for v in extra.values()):raise ValueError('Analysis file byte limit')
            response=(await run_io(self.commit, native))
            self.state['analysis']={**{p:v for p,v in self.state['analysis'].items() if p not in scratch},**{p:base64.b64encode(v.encode()).decode() for p,v in extra.items()}}
            return response
        if name=='shell_command':
            if 'output_chars' in args and (type(args['output_chars'])!=int or not 256<=args['output_chars']<=8192):raise ValueError('output_chars must be 256..8192')
            from ..runtime import jail_runtime
            inputs={p:base64.b64encode(text.encode()).decode() for p,text in files.items()}
            inputs.update(self.state['analysis'])
            a=(await run_io(self.store.verify_artifact, self.workspace.current))
            inputs.update({p:base64.b64encode((await run_io(self.store.read, b))).decode() for p,b in a.assets.items()})
            inputs.update({p:base64.b64encode((await run_io(self.store.read, Blob.model_validate(b)))).decode() for p,b in self.state['images'].items()})
            inputs.update({p:base64.b64encode((await run_io(self.store.read, Blob.model_validate(b)))).decode() for p,b in self.state.get('input_texts',{}).items()})
            cfg={'base':self.limits.get('shell_base','/tmp/vision2code-runtime-v2'),'timeout_sec':15,'trusted_worker_source':str(Path(__file__).with_name('shell_worker.py'))}
            result=await asyncio.to_thread(jail_runtime.execute,{'files':inputs,'readonly':list(set(a.assets)|set(self.state['images'])|set(self.state.get('input_texts',{}))),'source_extensions':domain(self.task.task_type, dialect=self.task.output_dialect)['extensions'],'command':args['command']},cfg)
            if result.get('status')!='ok':raise RuntimeError(json.dumps(result))
            from .observations import save_log
            log=(await run_io(save_log, self,result,args.get('output_chars')))
            if result['exit_code']!=0:return {'status':'failed','exit_code':result['exit_code'],**log,'workspace_changed':False,'revision':self.state['revision']}
            before=self.workspace.current
            try:response=(await run_io(self.commit, result['sources']))
            except ValueError as exc:return {'status':'failed',**log,'diagnostic':str(exc),'workspace_changed':False,'revision':self.state['revision']}
            self.state['analysis']=result['analysis']
            return {**response,**log,'workspace_changed':before!=self.workspace.current}
        if name in ('execute','render','reward'):
            if args['task_type']!=self.task.task_type:raise ValueError('Task type is fixed')
            if name=='execute':
                result=await super()._call(name,{'task_type':self.task.task_type,'execution_params':{'runtime_profile':self.profile}})
                if self.task.task_type=='blender':
                    feedback=(await run_io(self.blender_execution_feedback, result))
                    result={**result,'extensions':{k:v for k,v in result['extensions'].items() if k!='report'},
                            'execution_feedback':feedback}
                if self.limits.get('render_policy'):result['budget_remaining']=self.remaining_budget()
                return result
            if name=='reward':
                if self.limits.get('offline_scoring'):
                    return {'status':'ok','quality_scoring':'deferred_until_episode_end','feedback':'Inspect actual pixels and submit when satisfied. Offline evaluation does not direct this search.'}
                return await super()._call(name,{'task_type':self.task.task_type,'reward_params':{'profile':self.task.task_type+'_v1'}})
            if self.state['render_count']>=self.limits.get('max_renders',6):raise ValueError('Render budget exhausted')
            from .video_input import render_observations, render_feedback
            observations=render_observations(self,args)
            if not self.state.get('last_execute'):
                if self.state['executions']>=self.budget['executions']:raise ValueError('Execution budget exhausted')
                self.state['executions']+=1
                await super()._call('execute',{'task_type':self.task.task_type,'execution_params':{'runtime_profile':self.profile}})
            result=await super()._call('render',{'task_type':self.task.task_type,'render_params':{'execution_ref':self.state['last_execute'],'observations':[o.model_dump() for o in observations]}})
            self.state['render_count']+=1
            images=[]
            for i,img in enumerate(result['images']):
                path=f'render_r{self.state["revision"]}_{self.state["render_count"]}_{i}.png'
                self.state['images'][path]=img['blob'];images.append({'path':path,'blob':img['blob']})
                self.state.setdefault('image_bindings',{})[path]={'artifact_ref':self.workspace.current.model_dump(),'revision':self.state['revision'],'render_ref':result['result_ref'],'observation_id':img['observation_id']}
            candidate={'artifact_ref':self.workspace.current.model_dump(),'execution_ref':self.state['last_execute'],'render_ref':result['result_ref'],'revision':self.state['revision']}
            self.state['candidates'].append(candidate)
            response={**result,'visible_images':images,'revision':self.state['revision'],'candidates':(await run_io(self.candidates_summary))}
            if self.task.input_modality=='video':
                response.update(await run_io(render_feedback,self,result,images,observations))
            if self.task.task_type=='blender':
                execution=(await run_io(self.store.json, Blob.model_validate(self.state['last_execute'])))
                feedback=(await run_io(self.blender_execution_feedback, execution))
                if result['status']=='ok':
                    feedback.pop('camera',None)  # Render metrics already describe the observed camera.
                response['execution_feedback']=feedback
            if result['status']=='ok' and (
                self.state['render_count']>=self.limits.get('max_renders',6)
                or self.state['executions']>=self.budget['executions']
            ):
                response['feedback']='Search limit reached. Inspect this version or restore a successful candidate, then finish.'
            if self.limits.get('render_policy'):response['budget_remaining']=self.remaining_budget()
            # Persist the render before a possibly paid judge request. Resume only the judge,
            # never re-execute code, increment budgets, or append a duplicate candidate.
            self.state['current_artifact']=self.workspace.current.model_dump()
            self.state['pending_render']={'response':response,'candidate_index':len(self.state['candidates'])-1}
            (await run_io(self.save))
            return await self.finish_render_review()
        if name=='view_image':
            from .observations import view
            from .observation_jobs import run_observation
            return await run_observation(view,self,args)
        if name=='img_diff':
            paths=args.get('paths') or [args.get('path','')]
            if not paths or len(paths)>8:raise ValueError('Expected 1-8 visible images')
            from ..core.types import safe_relative
            paths=[workspace_path(p) for p in paths]
            ims=[]
            for p in paths:
                safe_relative(p)
                if p in self.state['images']:raw=(await run_io(self.store.read, Blob.model_validate(self.state['images'][p])))
                elif p in self.state['analysis']:raw=base64.b64decode(self.state['analysis'][p],validate=True)
                elif p in (await run_io(self.store.verify_artifact, self.workspace.current)).assets:raw=(await run_io(self.store.read, (await run_io(self.store.verify_artifact, self.workspace.current)).assets[p]))
                else:raise ValueError('Image is not in the workspace: '+p)
                with Image.open(io.BytesIO(raw)) as src:
                    if src.width*src.height>16777216:raise ValueError('Image pixel limit')
                    ims.append(src.convert('RGB'))
            if len(ims)!=2 or ims[0].size!=ims[1].size:raise ValueError('Difference requires two equal-size images')
            im=ImageChops.difference(*ims)
            metrics=difference_stats(im)
            output=(await run_io(self.image_result, im,f'observation_{self.state["actions"]}.png'))
            return {'status':'ok','visible_images':[output],'source_paths':paths,'metrics':metrics,'revision':self.state['revision']}
        if name=='finish':
            path=workspace_path(args['message'])
            if (self.state['revision']==0 and not self.state.get('bootstrap_ref')) or path not in files:raise ValueError('Submit an existing edited native entrypoint')
            if not self.state.get('last_render'):raise ValueError('Current revision has not been rendered; call render then inspect it')
            rendered=(await run_io(self.store.json, Blob.model_validate(self.state['last_render']),Result))
            if rendered.status!='ok' or rendered.artifact_ref!=self.workspace.current:raise ValueError('No successful current-version render')
            if self.task.input_modality=='video' and {o.id for o in self.task.observations}!={im.observation_id for im in rendered.images}:
                raise ValueError('Partial-time observation cannot verify finish; render the complete declared timeline')
            a=(await run_io(self.store.verify_artifact, self.workspace.current))
            if path!=a.entrypoint:
                ref=(await run_io(self.store.put_json, a.model_copy(update={'entrypoint':path})))
                # A changed entrypoint is a changed artifact; it needs fresh observations.
                raise ValueError('Submit the entrypoint '+a.entrypoint+' or render a matching artifact')
            self.state['submitted_ref']=self.workspace.current.model_dump()
            return {'status':'ok','artifact_ref':self.workspace.current.model_dump(),'training_ready':False}
        raise ValueError('Unknown tool')

    def blender_execution_feedback(self, result):
        report = result['extensions'].get('report', {})
        feedback = {'status': result['status'], 'diagnostics': result['diagnostics']}
        if 'camera' in report:
            feedback['camera'] = report['camera']
        if result['status'] != 'ok':
            feedback['stage'] = report.get('error_stage', report.get('execution_stage'))
            feedback['error'] = report.get('error', '')[-2000:]
            feedback['validation_errors'] = [str(x)[:300] for x in report.get('validation_errors', [])[:5]]
        logs = self.state.setdefault('logs', {})
        if report:
            ref = self.store.put_json(report)
            path = f'_logs/blender_report_{ref.sha256[:16]}.json'
            logs[path] = ref.model_dump()
            feedback['report_file'] = path
        if log := result['artifacts'].get('execution.log'):
            path = f"_logs/blender_{log['sha256'][:16]}.txt"
            logs[path] = log
            feedback['output_file'] = path
        return feedback

    async def finish_render_review(self):
        pending=self.state['pending_render']
        response=dict(pending['response'])
        if self.state.get('terminal'):response['terminal']=self.state['terminal']
        self.state.pop('pending_render',None)
        return response

    def remaining_budget(self):
        return {'executions':max(0,self.budget['executions']-self.state.get('executions',0)),
                'renders':max(0,self.limits.get('max_renders',6)-self.state.get('render_count',0)),
                'instruction':'Use shared execute/render only. At zero allowance, finish the unchanged currently verified code; old images cannot verify edits.'}

    async def resume_pending(self,name,arguments):
        if name=='render' and self.state.get('pending_render'):
            return await self.finish_render_review()
        return None
