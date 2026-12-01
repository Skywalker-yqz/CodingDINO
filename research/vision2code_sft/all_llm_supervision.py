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

"""Supervise every retained native LLM assistant output, independent of tool outcome."""
POLICY = 'all_native_llm_outputs_v1'


def is_native_assistant(message):
    if message.get('role') != 'assistant':
        return False
    if message.get('native_teacher_action') is False:
        return False
    origin = str(message.get('sft_origin') or '')
    return not origin.startswith(('synthetic_', 'postprocess_'))


def _positions(values, pattern, start, end):
    return [i for i in range(start, end-len(pattern)+1)
            if values[i:i+len(pattern)] == pattern]


def spans_from_mask(mask):
    mask = list(mask)
    spans = []
    position = 0
    while position < len(mask):
        try:
            left = mask.index(1, position)
        except ValueError:
            break
        try:
            right = mask.index(0, left)
        except ValueError:
            right = len(mask)
        spans.append([left, right])
        position = right
    return spans


def mask_from_spans(length, spans):
    mask = [0] * length
    previous = 0
    for left, right in spans:
        if not (isinstance(left, int) and isinstance(right, int)
                and previous <= left < right <= length):
            raise ValueError('Invalid or overlapping supervision span')
        mask[left:right] = [1] * (right-left)
        previous = right
    return mask


def build_mask(ids, tokenizer, assistants, mode):
    """Native assistant bodies/EOS only; fixed prompts and synthetic actions are excluded.

    Existing supervise flags and tool outcomes do not affect native LLM targets.
    Explicitly projected/fabricated tool calls are not claimed as original LLM output.
    This does not reconstruct outputs absent from the frozen selected trajectory.
    """
    from supervision_fix import fixed_prompt_end
    if mode not in ('think', 'no_think'):
        raise ValueError('Unknown SFT mode: '+str(mode))
    start = tokenizer.convert_tokens_to_ids('<|im_start|>')
    end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    header = tokenizer.encode('assistant\n', add_special_tokens=False)
    mask = [0] * len(ids)
    audits = []
    turn = 0
    i = 0
    while i < len(ids):
        try:
            i = ids.index(start, i)
        except ValueError:
            break
        if ids[i+1:i+1+len(header)] != header:
            i += 1
            continue
        left = i+1+len(header)
        try:
            right = ids.index(end, left)
        except ValueError:
            right = len(ids)
        if right == len(ids) or turn >= len(assistants):
            raise ValueError('Unpaired native assistant boundary')
        message = assistants[turn]
        content_left = fixed_prompt_end(ids, left, tokenizer, mode)
        native = is_native_assistant(message)
        projected = []
        if native:
            mask[content_left:right+1] = [1] * (right+1-content_left)
            calls = message.get('tool_calls') or []
            blocked = [j for j, call in enumerate(calls)
                       if call.get('projection_origin') or
                       call.get('function', {}).get('name') == 'invalid_action']
            if blocked:
                opening = tokenizer.encode('<tool_call>', add_special_tokens=False)
                closing = tokenizer.encode('</tool_call>', add_special_tokens=False)
                starts = _positions(ids, opening, content_left, right)
                stops = _positions(ids, closing, content_left, right)
                if len(starts) != len(calls) or len(stops) != len(calls):
                    raise ValueError('Cannot bind projected tool calls to native spans')
                for j in blocked:
                    lo, hi = starts[j], stops[j]+len(closing)
                    if lo >= hi:
                        raise ValueError('Malformed projected tool-call boundary')
                    mask[lo:hi] = [0] * (hi-lo)
                    projected.append([lo, hi])
        closing = tokenizer.convert_tokens_to_ids('</think>')
        try:
            reasoning_end = ids.index(closing, content_left, right)
        except ValueError:
            reasoning_end = content_left
        reasoning_tokens = sum(mask[content_left:reasoning_end]) if mode == 'think' else 0
        audits.append(dict(assistant_index=turn, native=native,
            reasoning_tokens_supervised=reasoning_tokens,
            previous_supervise=message.get('supervise', True),
            target_start=content_left, target_end=right+1,
            supervised_tokens=sum(mask[content_left:right+1]),
            projected_call_spans_excluded=projected))
        turn += 1
        i = right+1
    if turn != len(assistants) or not any(mask):
        raise ValueError('Assistant count differs or no native LLM targets')
    return mask, audits
