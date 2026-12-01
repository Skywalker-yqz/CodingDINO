# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inspect, validate and run the inherited Vision2Code SFT in NeMo RL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
from settings import PROJECT, REPOSITORY, load_deployment


def doctor() -> dict:
    """Check admitted source, input identities and runtime dependencies without GPUs."""
    from prepare import publish
    from verify_sources import verify
    c = load_deployment()
    proof = verify()
    publish()
    paths = [c.student,
             PROJECT / 'compat/sdk22/app/src', PROJECT / 'compat/sdk22/nemo_rl',
             PROJECT / 'compat/sdk22/app/third_party/sdk22/megatron_source']
    missing = [str(p) for p in paths if not p.exists()]
    if shutil.which(str(c.uv)) is None:
        missing.append(str(c.uv))
    if shutil.which(str(c.cpu_python)) is None:
        missing.append(str(c.cpu_python))
    if missing:
        raise FileNotFoundError(str(missing))
    return dict(passed=True, code_root=str(REPOSITORY), algorithm=str(REPOSITORY / 'nemo_rl/algorithms/sft.py'),
                source=proof, deployment=c.model_dump(mode='json'), live_runs_restarted=False,
                learner_python=str(c.runtime / 'learner/bin/python'),
                learner_python_available_on_this_host=(c.runtime / 'learner/bin/python').exists(),
                gpu_requalification_this_migration=False)


def main() -> None:
    if sys.argv[1:2] == ['prepare']:
        c = load_deployment()
        command = [str(c.uv), 'run', '--no-project', '--offline', '--python', str(c.cpu_python),
                   'python', '-B', str(PROJECT / 'prepare_dataset.py'), *sys.argv[2:]]
        os.execvp(command[0], command)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['status', 'doctor', 'config', 'check-data', 'test', 'preflight', 'run', 'prepare'])
    parser.add_argument('mode', choices=['think', 'no_think'], nargs='?')
    args, extra = parser.parse_known_args()
    c = load_deployment()
    if args.command in {'config', 'preflight', 'run'} and args.mode is None:
        parser.error('This command requires think or no_think')
    if args.command == 'status':
        print(c.model_dump_json(indent=2))
    elif args.command in {'doctor', 'check-data'}:
        print(json.dumps(doctor(), indent=2))
    elif args.command == 'config':
        from recipe import configuration_dict
        m = json.loads((c.data_root / 'data' / args.mode / 'manifest.json').read_text())
        print(json.dumps(configuration_dict(c.output_root / args.mode / 'PREVIEW_ONLY', m), indent=2))
    elif args.command == 'test':
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join([str(PROJECT),str(REPOSITORY)] ), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        result = subprocess.run([str(c.uv), 'run', '--no-project', '--offline', '--python', str(c.cpu_python),
                                 'python', '-B', '-m', 'unittest', 'discover', '-s', str(PROJECT / 'tests'), '-p', 'test_*.py', *extra],
                                cwd=c.output_root, env=env, check=False)
        raise SystemExit(result.returncode)
    else:
        if extra:
            parser.error('Unexpected arguments: ' + ' '.join(extra))
        if 'JOB_ID' not in os.environ:
            parser.error('Run inside the allocated distributed job (set JOB_ID)')
        if args.command == 'run':
            os.execv('/bin/bash', ['bash', str(PROJECT / 'run.sh'), args.mode])
        env = dict(os.environ, V2C_SFT_MODE=args.mode)
        cmd = ['bash', '-c', 'source "$1/environment.sh"; cd "$BLENDER_RUN_ROOT"; exec "$V2C_UV" run --no-project --offline --python "$BLENDER_LEARNER_PYTHON" python -B "$1/sft_train.py" --preflight-only', 'preflight', str(PROJECT)]
        os.execve('/bin/bash', cmd, env)


if __name__ == '__main__':
    main()
