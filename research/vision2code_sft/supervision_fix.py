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

"""Conservative correction of a fixed prompt prefix in cached think tensors.

Native Qwen templates tokenize '<think>\n\n' as '<think>', '\n\n',
not '<think>', '\n', '\n'. Never edit source text, targets or input IDs.
The merged newline token overlaps the prompt prefix, so it is masked whole.
"""
def fixed_prompt_end(ids, left, tokenizer, mode):
    empty=tokenizer.encode('<think>\n\n</think>\n\n',add_special_tokens=False)
    if mode=='no_think' and ids[left:left+len(empty)]==empty:
        return left+len(empty)
    opening=tokenizer.convert_tokens_to_ids('<think>')
    if ids[left] != opening:
        return left
    text='';right=left
    prefix='<think>\n'
    while len(text)<len(prefix) and right<len(ids):
        text+=tokenizer.decode(ids[right:right+1],skip_special_tokens=False)
        right+=1
    if not text.startswith(prefix):
        raise ValueError('Unexpected native thinking prefix')
    return right


def repair_cached_mask(saved, tokenizer):
    import torch
    if saved['statistics']['mode']!='think':
        return saved, 0
    ids=saved['input_ids'];mask=saved['token_loss_mask']
    start=tokenizer.convert_tokens_to_ids('<|im_start|>')
    header=tokenizer.encode('assistant\n',add_special_tokens=False)
    empty=tokenizer.encode('<think>\n\n</think>\n\n',add_special_tokens=False)
    positions=[]
    for index in (ids==start).nonzero().flatten().tolist():
        left=index+1+len(header)
        if ids[index+1:left].tolist()!=header:
            continue
        if ids[left:left+len(empty)].tolist()==empty:
            right=fixed_prompt_end(ids[left:left+len(empty)].tolist(),0,tokenizer,'think')+left
            positions.extend(i for i in range(left,right) if mask[i]!=0)
    if not positions:
        return saved,0
    result=dict(saved)
    corrected=mask.clone();corrected[positions]=0
    result['token_loss_mask']=corrected
    result['statistics']=dict(saved['statistics'],supervised_tokens=int(corrected.sum()),
                              prompt_prefix_tokens_masked=len(positions),mask_revision='fixed_native_prefix_v2')
    assert torch.equal(result['input_ids'],saved['input_ids'])
    return result,len(positions)
