from vision2code.core.async_io import run_io
"""Domain-neutral model tools and durable idempotent operation receipts."""
import asyncio
import json
import re
import copy
from pathlib import Path

from .core.store import atomic,canonical,digest
from .core.types import Blob,Candidate,ExecutionParams,RenderParams,Task
from .core.workspace import Workspace

TOOL_VERSION='vision2code.tools.v1'


class ToolGateway:
    def __init__(self,harness,task_ref,artifact_ref,directory,budget=None):
        self.harness,self.store,self.task_ref=harness,harness.store,task_ref
        self.task=self.store.json(task_ref,Task)
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/'tool_state.json';self.lock=asyncio.Lock()
        self.budget=budget or {'actions':32,'executions':6}
        implementation=digest({'tools':Path(__file__).read_text(),'profiles':harness.profiles,
                               'workspace':Path(__file__).with_name('core').joinpath('workspace.py').read_text()})
        if self.path.exists():
            self.state=json.loads(self.path.read_text())
            if self.state['task_ref']!=task_ref.model_dump() or self.state['budget']!=self.budget:
                raise ValueError('Tool state belongs to a different task/budget')
            if self.state.get('implementation')!=implementation:raise ValueError('Tool implementation changed; create a new episode version')
        else:
            self.state={'task_ref':task_ref.model_dump(),'current_artifact':artifact_ref.model_dump(),
                        'budget':self.budget,'actions':0,'executions':0,'pending':None,'version':TOOL_VERSION,'implementation':implementation}
            self.save()
        self.workspace=Workspace(self.store,Blob.model_validate(self.state['current_artifact']))

    def save(self):atomic(self.path,canonical(self.state))

    def declarations(self):
        obj=lambda properties,required: {'type':'object','properties':properties,'required':required,'additionalProperties':False}
        blob=Blob.model_json_schema()
        # Schemas and handlers are shared with the upper-level recipes.
        specs={
            'read_files':obj({'paths':{'type':'array','items':{'type':'string'}}},['paths']),
            'write_files':obj({'base_ref':blob,'files':{'type':'object','additionalProperties':{'type':'string'}}},['base_ref','files']),
            'apply_patch':obj({'base_ref':blob,'edits':{'type':'array','items':obj({'path':{'type':'string'},'old':{'type':'string'},'new':{'type':'string'}},['path','old','new'])}},['base_ref','edits']),
            'execute':obj({'task_type':{'const':self.task.task_type},'execution_params':ExecutionParams.model_json_schema()},['task_type','execution_params']),
            'render':obj({'task_type':{'const':self.task.task_type},'render_params':RenderParams.model_json_schema()},['task_type','render_params']),
            'reward':obj({'task_type':{'const':self.task.task_type},'reward_params':obj({'profile':{'const':self.task.task_type+'_v1'}},['profile'])},['task_type','reward_params']),
            'read_evidence':obj({'result_ref':blob},['result_ref']),
            'finish':obj({},[]),
        }
        # Model reward calls cannot supply private GT, human decisions, or disable gates.
        return [{'type':'function','function':{'name':name,'description':'Vision2Code '+name,
                 'parameters':schema}} for name,schema in specs.items()]

    async def call(self,call_id,name,arguments):
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,120}',call_id):raise ValueError('Invalid tool call ID')
        request={'id':call_id,'name':name,'arguments':arguments,'version':TOOL_VERSION}
        fingerprint=digest(request);receipt=self.directory/'receipts'/(call_id+'.json')
        async with self.lock:
            if (await run_io(receipt.exists)):
                old=json.loads((await run_io(receipt.read_text)))
                if old['fingerprint']!=fingerprint:raise ValueError('Tool ID reused with different arguments')
                if self.state.get('pending',{} ) and self.state['pending']['id']==call_id:
                    self.state=old['state_after'];self.workspace.current=Blob.model_validate(self.state['current_artifact']);(await run_io(self.save))
                return old['response']
            if self.state['pending'] is not None:
                if self.state['pending'] != request:
                    raise RuntimeError('Interrupted action requires reconciliation; budget is not reset')
                response = await self.resume_pending(name, arguments)
                if response is None:
                    raise RuntimeError('Interrupted action requires reconciliation; budget is not reset')
                return (await run_io(self.record_receipt, receipt, fingerprint, request, response))
            if self.state['actions']>=self.budget['actions']:raise RuntimeError('Tool action budget exhausted')
            if name=='execute' and self.state['executions']>=self.budget['executions']:
                return (await run_io(self.record_receipt, receipt,fingerprint,request,{'status':'failed','code':'execution_budget_exhausted','workspace_changed':False,'feedback':'Execution is unavailable. Inspect or restore a previously rendered candidate, then finish.'}))
            self.state['actions']+=1
            if name=='execute':self.state['executions']+=1
            self.state['pending']=request;(await run_io(self.save))
            try:
                response=await self._call(name,arguments)
            except Exception as exc:
                response={'status':'unknown','diagnostics':[{'code':type(exc).__name__,'message':str(exc)[:1000]}]}
            return (await run_io(self.record_receipt, receipt, fingerprint, request, response))

    async def resume_pending(self, name, arguments):
        return None

    def record_receipt(self, receipt, fingerprint, request, response):
        self.state['current_artifact']=self.workspace.current.model_dump()
        committed=copy.deepcopy(self.state);committed['pending']=None
        atomic(receipt,canonical({'fingerprint':fingerprint,'request':request,'response':response,'state_after':committed}))
        self.state=committed;self.save()
        return response

    async def _call(self,name,args):
        if name=='read_files':return {'status':'ok','files':(await run_io(self.workspace.read_files, args['paths']))}
        if name=='write_files':ref=(await run_io(self.workspace.write_files, Blob.model_validate(args['base_ref']),args['files']))
        elif name=='apply_patch':ref=(await run_io(self.workspace.apply_patch, Blob.model_validate(args['base_ref']),args['edits']))
        elif name in ('execute','render'):
            if args['task_type']!=self.task.task_type:raise ValueError('Task type is immutable')
            ref=await getattr(self.harness,name)(self.task.task_type,self.workspace.current,args['execution_params' if name=='execute' else 'render_params'])
            result=(await run_io(self.store.json, ref))
            self.state.setdefault('allowed_evidence',[]).append(ref.model_dump())
            self.state['last_'+name]=ref.model_dump()
            return {'result_ref':ref.model_dump(),**result}
        elif name=='reward':
            if args['task_type']!=self.task.task_type or args['reward_params']!={'profile':self.task.task_type+'_v1'}:
                raise ValueError('Reward profile/gates are fixed by the server')
            candidate=Candidate(id='tool_candidate',task_ref=self.task_ref,artifact_ref=self.workspace.current,
                execution_ref=Blob.model_validate(self.state['last_execute']) if self.state.get('last_execute') else None,
                render_ref=Blob.model_validate(self.state['last_render']) if self.state.get('last_render') else None)
            ref=await self.harness.reward(self.task.task_type,self.task_ref,(await run_io(self.store.put_json, candidate)),args['reward_params'])
            self.state.setdefault('allowed_evidence',[]).append(ref.model_dump())
            return {'result_ref':ref.model_dump(),**(await run_io(self.store.json, ref))}
        elif name=='read_evidence':
            ref=Blob.model_validate(args['result_ref'])
            if ref.model_dump() not in self.state.get('allowed_evidence',[]):raise ValueError('Evidence is not visible to this episode')
            return {'status':'ok','result':(await run_io(self.store.json, ref))}
        elif name=='finish':return {'status':'ok','artifact_ref':self.workspace.current.model_dump(),'training_ready':False,'next':'offline_quality_review_and_version_binding'}
        else:raise ValueError('Unknown common tool')
        self.state.pop('last_execute',None);self.state.pop('last_render',None)
        return {'status':'ok','artifact_ref':ref.model_dump()}
