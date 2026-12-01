"""Append qualified NeMo-only dependencies while retaining system numeric packages."""
import importlib.util; import os; import site; import sys
from pathlib import Path
PROTECTED=('torch','vllm','triton','transformers','acext','flash_attn','transformer_engine')
def install():
    if sys.executable!='/usr/local/bin/python' or sys.prefix!='/usr/local':
        raise RuntimeError('Serving requires the system PPU interpreter')
    def specs():
        return {name:(s.origin,tuple(s.submodule_search_locations or ())) if (s:=importlib.util.find_spec(name)) else None for name in PROTECTED}
    before=specs()
    qualified=Path(os.environ['BLENDER_LEARNER_PYTHON']).parent.parent/'lib/python3.12/site-packages'
    if not (qualified/'learner_python_deps.pth').is_file():raise ValueError('Qualified dependency manifest missing')
    site.addsitedir(str(qualified))
    isolated=os.environ.get('BLENDER_SC_INTEGRATION_ROOT')
    if isolated:
        preferred=[str(Path(isolated)/'app/src'),str(Path(isolated)/'nemo_rl')]
        sys.path[:]=preferred+[p for p in sys.path if p not in preferred]
    after=specs()
    if before!=after:raise RuntimeError('Dependency overlay changed numerical package resolution')
    return {'executable':sys.executable,'prefix':sys.prefix,'protected':before,'dependency_manifest':str(qualified/'learner_python_deps.pth')}


def install_for_actor_definitions():
    # Ray reconstructs remote class metadata in the learner driver too.
    # Keep definitions importable there; actual engine creation still enforces
    # the system serving interpreter and strict numeric dependency receipts.
    if sys.executable!='/usr/local/bin/python' or sys.prefix!='/usr/local':
        return {'role':'actor-definition host','executable':sys.executable,'prefix':sys.prefix}
    return install()
