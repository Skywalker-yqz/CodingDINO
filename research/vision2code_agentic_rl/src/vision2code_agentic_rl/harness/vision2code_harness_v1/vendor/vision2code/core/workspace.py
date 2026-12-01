from .types import Artifact,safe_relative


class Workspace:
    """Native files, immutable snapshots and exact base-bound edits."""
    def __init__(self,store,artifact_ref):self.store,self.current=store,artifact_ref

    def read_files(self,paths):
        a=self.store.verify_artifact(self.current)
        return {safe_relative(p):self.store.read(a.files[p]).decode() for p in paths}

    def write_files(self,base_ref,files,delete=()):
        if base_ref!=self.current:raise ValueError('Workspace base hash changed')
        a=self.store.verify_artifact(base_ref)
        values=dict(a.files)
        for p in delete:del values[safe_relative(p)]
        for p,text in files.items():
            safe_relative(p)
            if p in a.assets:raise ValueError('Cannot overwrite an input asset')
            if not isinstance(text,str):raise ValueError('Native source must be text')
            values[p]=self.store.put(text.encode())
        new=Artifact(task_type=a.task_type,entrypoint=a.entrypoint,files=values,assets=a.assets,dialect=a.dialect,dependencies=a.dependencies)
        self.current=self.store.put_json(new)
        return self.current

    def apply_patch(self,base_ref,edits):
        if base_ref!=self.current:raise ValueError('Workspace base hash changed')
        files={}
        for edit in edits:
            p=safe_relative(edit['path'])
            text=files.get(p)
            if text is None:text=self.read_files([p])[p]
            old=edit['old']
            if not old or text.count(old)!=1:raise ValueError('Patch must match exactly once')
            files[p]=text.replace(old,edit['new'],1)
        return self.write_files(base_ref,files)
