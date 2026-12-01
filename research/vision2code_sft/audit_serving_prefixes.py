# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare complete-trace formatting with each independent serving request."""

import argparse
import hashlib
import json
from pathlib import Path

from codec import MODEL, messages_for, project_raw_tool_arguments, template_options
from transformers import AutoTokenizer


def audit(record: dict, tokenizer, mode: str) -> dict:
    messages = messages_for(record, mode)
    messages, _ = project_raw_tool_arguments(messages, tokenizer)
    tools = record.get('tools', [])
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         **template_options(mode))
    previous = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False,
        enable_thinking=mode == 'think', preserve_thinking=mode == 'think',
        reasoning_effort='medium')
    rows = []
    for index, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        prefix = tokenizer.apply_chat_template(
            messages[:index], tools=tools, tokenize=False, add_generation_prompt=True,
            enable_thinking=mode == 'think', preserve_thinking=True,
            reasoning_effort='medium')
        matches = text.startswith(prefix)
        rows.append(dict(message_index=index, corrected_prefix_matches=matches,
                         previous_prefix_matches=previous.startswith(prefix)))
        if not matches:
            raise ValueError(f"Serving prefix mismatch: {record['id']} {mode} {index}")
    # This correction may only restore empty fixed prefixes. It cannot change
    # any native answer, reasoning, tool arguments, observations, or image order.
    empty = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    plain = '<|im_start|>assistant\n'
    unchanged = text.replace(empty, plain) == previous.replace(empty, plain)
    if not unchanged:
        raise ValueError(f"Non-prefix content changed: {record['id']} {mode}")
    return dict(id=record['id'], mode=mode, passed=True, assistant_turns=len(rows),
                previous_matching_prefixes=sum(row['previous_prefix_matches'] for row in rows),
                non_prefix_content_unchanged=unchanged,
                template_sha256=hashlib.sha256(text.encode()).hexdigest(), turns=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    results = [audit(json.loads(path.read_text()), tokenizer, mode)
               for path in args.record for mode in ('no_think', 'think')]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=True, results=results), indent=2) + '\n')
    print(json.dumps(dict(passed=True, records=len(args.record),
                         mode_records=len(results),
                         assistant_prefixes=sum(row['assistant_turns'] for row in results))))


if __name__ == '__main__':
    main()
