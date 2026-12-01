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
"""Freeze input-only records from the three requested visual RL sources."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field
import yaml
from vision2code_agentic_rl.harness.vision2code_harness_v1.data import read_task_prompts, resolve_task_prompt
from vision2code_agentic_rl.paths import PROJECT_ROOT


class MixtureConfig(BaseModel, extra='forbid'):
    animation: Path
    images: Path
    video: Path
    task_prompts: Path = PROJECT_ROOT/'configs/harness/task_prompts.yaml'
    expected_counts: dict[str,int] = Field(default_factory=lambda: dict(animation=1741, images=2000, video=600))
    verification_workers: int = Field(default=8, ge=1)


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def store_path(root, blob):
    path = root/'objects'/blob['sha256'][:2]/blob['sha256']
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Input object escapes the declared actor store')
    return path


def prepare_mixture(config: MixtureConfig, output: Path) -> dict:
    """Verify immutable media and publish no teacher answers or private labels."""
    output.mkdir(parents=True, exist_ok=False)
    files = dict(animation=config.animation/'inputs.jsonl',
                 images=config.images/'actor_tasks/all.jsonl',
                 video=config.video/'all_hard600.jsonl')
    manifests = {name:jsonl(path) for name,path in files.items()}
    actual = {name:len(rows) for name,rows in manifests.items()}
    if actual != config.expected_counts:
        raise ValueError(f'Input source counts changed: {actual}')
    prompts=read_task_prompts(config.task_prompts)
    records=[]
    media=set()
    provenance=[]
    for source,rows in manifests.items():
        for index,raw in enumerate(rows):
            assets={}
            modality='image' if source=='images' else raw['input_modality']
            kind=raw['task_type'];kind='pythoncode' if kind=='chart' else kind
            if source=='images':
                targets=[image['blob'] for image in raw['images'] if image['role']=='target']
                if len(targets)!=1:
                    raise ValueError('Image RL requires exactly one target frame')
                blob=targets[0];path=store_path(config.images/'actor_store',blob)
                sha,size=blob['sha256'],blob['size']
                for name,ref in raw['allowed_assets'].items():
                    asset=store_path(config.images/'actor_store',ref)
                    assets[name]=dict(path=str(asset),sha256=ref['sha256'],size=ref['size'])
                    media.add((str(asset),ref['sha256'],ref['size']))
            elif source=='animation':
                path=Path(raw['path']);sha,size=raw['sha256'],raw['bytes']
                if not path.resolve().is_relative_to(config.animation.resolve()):
                    raise ValueError('Animation media escaped its frozen input subset')
            else:
                path=Path(raw['video_path']);sha,size=raw['video_sha256'],raw['video_bytes']
                if not path.resolve().is_relative_to(config.video.resolve()):
                    raise ValueError('Video media escaped its frozen input subset')
            media.add((str(path),sha,size))
            original_id=raw.get('id') or raw.get('candidate_id') or sha
            ident=f'{source}.{original_id}.{kind}'
            instruction=raw.get('query')
            prompt=resolve_task_prompt(prompts,modality,kind,instruction)
            record=dict(sample_id=ident,task_group=prompt['task_class'],
                agent_ref={'type':'responses_api_agents','name':'vision2code_agent'},
                responses_create_params={'model':'policy','input':[{'role':'user','content':prompt['user_prompt']}]},
                input_path=str(path),input_sha256=sha,modality=modality,output=kind,
                task_instruction=instruction,allowed_assets=assets,source_split='train',
                source_split_group_id=raw.get('split_group_id') or raw.get('family_id') or ident)
            records.append(record)
            provenance.append(dict(sample_id=ident,source=source,row_index=index,
                                   source_file=str(files[source]),input_sha256=sha,
                                   task_class=prompt['task_class']))
    if len({r['sample_id'] for r in records})!=len(records):
        raise ValueError('Duplicate RL sample identities')
    identities=Counter((r['input_sha256'],r['modality'],r['output']) for r in records)
    duplicates=[dict(sha256=k[0],modality=k[1],output=k[2],count=v) for k,v in identities.items() if v>1]
    def verify(item):
        path,sha,size=item;data=Path(path).read_bytes()
        if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:
            raise ValueError(f'Input media changed: {path}')
    with ThreadPoolExecutor(max_workers=config.verification_workers) as pool:
        list(pool.map(verify,media))
    destination=output/'train.jsonl'
    destination.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    (output/'provenance.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in provenance))
    report=dict(utc=datetime.now(timezone.utc).isoformat(),records=len(records),source_counts=actual,
        task_counts=dict(Counter(r['task_class'] for r in provenance)),
        verified_media_objects=len(media),duplicate_media_tasks=duplicates,
        duplicate_policy='Retain the user-selected source rows; report repeated media/task weights explicitly.',
        source_files={name:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for name,path in files.items()},
        train_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        task_prompts_sha256=hashlib.sha256(config.task_prompts.read_bytes()).hexdigest(),
        authorization='User explicitly selected these input-only sources for online RL; parent SFT readiness flags are unchanged.',
        sampling='uniform shuffled input rows; eight independent rollouts per selected input',
        teacher_answers_used=False,private_labels_sent_to_actor=False)
    (output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(prepare_mixture(MixtureConfig.model_validate(yaml.safe_load(args.config.read_text())),args.output),indent=2),flush=True)


if __name__=='__main__':
    main()
