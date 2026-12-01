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

"""Identical ID schedule and zero-weight final padding in both experiments."""
import hashlib
import json
from pathlib import Path
from codec import processor, datum
from all_llm_supervision import POLICY, mask_from_spans


class FrozenSFTDataset:
    def __init__(self, directory):
        self.directory=Path(directory)
        self.manifest=json.loads((self.directory/'manifest.json').read_text())
        self.task_data_processors={}
        self.observed_indices=[]
        self._processor=None
        if self.manifest.get('supervision_revision') != POLICY:
            raise ValueError('Expected all-native-LLM supervision data')
        if set(self.manifest['order']) != set(self.manifest['rows']):
            raise ValueError('Full source catalogue not covered')

    def __len__(self):return len(self.manifest['order'])

    def __getitem__(self,index):
        import io,torch
        ident=self.manifest['order'][index]
        meta=self.manifest['rows'][ident]
        raw=Path(meta['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=meta['sha256']:
            raise ValueError('Frozen training tensors changed: '+ident)
        saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        if self._processor is None:self._processor=processor()
        overlay_bytes=Path(meta['loss_mask_overlay']).read_bytes()
        if hashlib.sha256(overlay_bytes).hexdigest()!=meta['loss_mask_overlay_sha256']:
            raise ValueError('Frozen loss overlay changed: '+ident)
        overlay=json.loads(overlay_bytes)
        if (overlay['id']!=ident or overlay['policy']!=POLICY or
                overlay['base_tensor_sha256']!=meta['sha256'] or
                overlay['sequence_tokens']!=len(saved['input_ids']) or
                overlay['mode']!=self.manifest['mode']):
            raise ValueError('Loss overlay identity differs: '+ident)
        mask=torch.tensor(mask_from_spans(len(saved['input_ids']),overlay['spans']),dtype=torch.float32)
        if int(mask.sum())!=meta['supervised_tokens']:
            raise ValueError('Loss overlay denominator differs: '+ident)
        saved=dict(saved,token_loss_mask=mask)
        saved['statistics']=dict(saved['statistics'],supervised_tokens=int(mask.sum()),supervision_revision=POLICY,
            reasoning_tokens_supervised=meta['reasoning_tokens_supervised'],
            supervised_reasoning_turns=meta['supervised_reasoning_turns'])
        multiplier=1. if index<self.manifest['real_presentations']else 0.
        if multiplier:self.observed_indices.append(ident)
        return datum(saved,self._processor,index,multiplier)
