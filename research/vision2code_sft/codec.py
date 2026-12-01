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

"""Native Qwen3.5 trajectory tensors; original images/actions, explicit loss masks."""
import copy
import hashlib
import json
import os
from pathlib import Path

from settings import load_deployment
MODEL = os.environ.get('V2C_MODEL_PATH') or str(load_deployment().student)
MODES = ('think', 'no_think')


def processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(MODEL, local_files_only=True,
        trust_remote_code=False)


def messages_for(row, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if row.get('split') != 'train' or not row.get('organization_complete'):
        raise ValueError('Not a completed training record: ' + row['id'])
    messages = copy.deepcopy(row['messages'])
    assistants = [m for m in messages if m['role'] == 'assistant']
    from all_llm_supervision import is_native_assistant
    if not assistants or not any(is_native_assistant(m) for m in assistants):
        raise ValueError('No supervised assistant target')
    if mode == 'no_think':
        for m in assistants:
            m.pop('reasoning_content', None)
            m.pop('reasoning', None)
    return messages


def image_paths(messages):
    paths = []
    for m in messages:
        if not isinstance(m.get('content'), list):
            continue
        for part in m['content']:
            if part.get('type') == 'image':
                p = Path(part['image'])
                if not p.is_absolute() or not p.is_file():
                    raise ValueError('Missing local trajectory image: ' + str(p))
                paths.append(str(p))
            elif part.get('type') in ('video', 'image_url'):
                raise ValueError('Explicit local frame/image projection required')
    if not paths:
        raise ValueError('No visual input in trajectory')
    return paths


def supervision(ids, tokenizer, assistants, mode):
    from all_llm_supervision import build_mask
    return build_mask(ids, tokenizer, assistants, mode)[0]


def project_raw_tool_arguments(messages, p):
    """Preserve failed non-JSON calls as literal native-wire assistant text.

    The actual student template requires mapping arguments. A malformed raw
    argument string is not repaired or wrapped in an invented parameter. The
    same native function envelope is rendered by the actual template, and the
    original bytes occupy its otherwise empty argument body. Original message
    metadata is retained separately for native-only loss accounting.
    """
    if not any(isinstance(c['function'].get('arguments'), str) and c['function']['arguments']
               for m in messages for c in m.get('tool_calls', [])):
        return messages, []
    projected = copy.deepcopy(messages)
    audit = []
    for m in projected:
        calls = m.get('tool_calls', [])
        invalid = []
        for c in calls:
            arguments = c['function']['arguments']
            if not isinstance(arguments, str) or not arguments:
                continue
            try:
                value = json.loads(arguments)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict):
                c['function']['arguments'] = value
            else:
                invalid.append(c['id'])
        if not invalid:
            continue
        blocks = []
        for c in calls:
            safe = copy.deepcopy(c)
            arguments = safe['function']['arguments']
            raw = c['id'] in invalid
            if raw:
                safe['function']['arguments'] = {}
            text = p.apply_chat_template([
                {'role': 'user', 'content': '_native_format_probe_'},
                {'role': 'assistant', 'content': '', 'tool_calls': [safe]}],
                tokenize=False, add_generation_prompt=False,
                enable_thinking=False, preserve_thinking=False, reasoning_effort='medium')
            body = text[text.index('<|im_start|>assistant\n') + len('<|im_start|>assistant\n'):text.rfind('<|im_end|>')]
            block = body[body.index('<tool_call>'):body.rfind('</tool_call>') + len('</tool_call>')]
            if raw:
                point = block.rfind('</function>')
                if point < 0:
                    raise ValueError('Student template does not expose a native function envelope')
                block = block[:point] + arguments + '\n' + block[point:]
                audit.append(dict(tool_call_id=c['id'], function=c['function']['name'],
                    raw_arguments_sha256=hashlib.sha256(arguments.encode()).hexdigest(),
                    projection='literal_malformed_arguments_in_native_function_body'))
            blocks.append(block)
        content = m.get('content') or ''
        if isinstance(content, str):
            m['content'] = content + ('\n\n' if content.strip() else '') + '\n'.join(blocks)
        elif isinstance(content, list):
            m['content'] = content + [{'type': 'text', 'text': '\n\n' + '\n'.join(blocks)}]
        else:
            raise ValueError('Malformed tool arguments with unsupported assistant content')
        del m['tool_calls']
        m.setdefault('reasoning_content', '')
    return projected, audit


def template_options(mode: str, *, add_generation_prompt: bool = False) -> dict:
    """Match serving prefixes, including empty reasoning on nonthinking turns."""
    if mode not in MODES:
        raise ValueError(mode)
    return dict(add_generation_prompt=add_generation_prompt,
                enable_thinking=mode == 'think', preserve_thinking=True,
                reasoning_effort='medium')


def encode(row, mode, p, max_length=262144):
    import torch
    messages = messages_for(row, mode)
    paths = image_paths(messages)
    original_assistants = [m for m in messages if m['role'] == 'assistant']
    messages, raw_argument_projection = project_raw_tool_arguments(messages, p)
    kw = template_options(mode)
    if row.get('tools'):
        kw['tools'] = row['tools']
    text = p.apply_chat_template(messages, tokenize=False, **kw)
    if mode == 'think':
        for m in messages:
            reasoning = m.get('reasoning_content') or ''
            if reasoning.strip() and reasoning.strip() not in text:
                raise ValueError('Native template dropped reasoning')
    encoded = p.apply_chat_template(messages, tokenize=True, return_dict=True,
        return_tensors='pt', **kw)
    ids = encoded['input_ids'][0].tolist()
    mask = supervision(ids, p.tokenizer,
        original_assistants, mode)
    stats = dict(id=row['id'], task_type=row['task_type'], mode=mode,
        sequence_tokens=len(ids), supervised_tokens=sum(mask), images=len(paths),
        assistant_turns=sum(m['role'] == 'assistant' for m in messages),
        context_limit=max_length, targets_truncated=False)
    if len(ids) > max_length:
        raise OverflowError(json.dumps(stats))
    if raw_argument_projection:
        stats['raw_tool_argument_projection'] = raw_argument_projection
    saved = {'input_ids': encoded['input_ids'][0].cpu(),
        'token_loss_mask': torch.tensor(mask, dtype=torch.float32),
        'image_paths': paths, 'statistics': stats,
        'source_id': row['id'], 'source_task': row['task_type'],
        'template_sha256': hashlib.sha256(text.encode()).hexdigest()}
    saved['pixel_values_sha256'] = hashlib.sha256(
        encoded['pixel_values'].cpu().contiguous().numpy().tobytes()).hexdigest()
    for k in ('image_grid_thw', 'mm_token_type_ids', 'token_type_ids'):
        if k in encoded:
            saved[k] = encoded[k].cpu()
    return saved


def datum(saved, p, index, multiplier=1.):
    import torch
    from PIL import Image, ImageOps
    from nemo_rl.data.multimodal_utils import extract_multimodal_model_inputs
    images = []
    for name in saved['image_paths']:
        with Image.open(name) as im:
            images.append(ImageOps.exif_transpose(im).convert('RGB'))
    try:
        vision = dict(p.image_processor(images=images, return_tensors='pt'))
    finally:
        for im in images:
            im.close()
    if not torch.equal(vision['image_grid_thw'], saved['image_grid_thw']):
        raise ValueError('Training image grids differ from frozen native tokenization')
    if hashlib.sha256(vision['pixel_values'].cpu().contiguous().numpy().tobytes()).hexdigest() != saved['pixel_values_sha256']:
        raise ValueError('Training pixels differ from frozen native tokenization')
    vision['input_ids'] = saved['input_ids'].reshape(1, -1)
    for k in ('mm_token_type_ids', 'token_type_ids'):
        if k in saved:
            vision[k] = saved[k]
    mm = extract_multimodal_model_inputs(p, vision)
    # This is a tensor container, not reserialized conversation text. The token
    # vector retains every native role boundary, with the frozen binary mask.
    entry = dict(role='assistant', content='', token_ids=saved['input_ids'],
        token_loss_mask=saved['token_loss_mask'], **mm)
    return dict(message_log=[entry], length=len(saved['input_ids']),
        loss_multiplier=multiplier, idx=index, extra_env_info=None,
        task_name='vision2code_' + saved['source_task'])


def prepare_batch(batch, *, tokenizer, only_unmask_final,
                  make_sequence_length_divisible_by):
    from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    if only_unmask_final:
        raise ValueError('Cannot override native per-action supervision')
    flat, lengths = batched_message_log_to_flat_message(batch['message_log'],
        pad_value_dict={'token_ids': tokenizer.pad_token_id},
        make_sequence_length_divisible_by=make_sequence_length_divisible_by)
    result = BatchedDataDict(input_ids=flat['token_ids'], input_lengths=lengths,
        token_mask=flat['token_loss_mask'], sample_mask=batch['loss_multiplier'])
    result.update(flat.get_multimodal_dict(as_tensors=False))
    return result
