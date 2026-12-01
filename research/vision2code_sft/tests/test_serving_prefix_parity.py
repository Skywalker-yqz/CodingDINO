# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every supervised turn must follow the prefix used for its online request."""

from pathlib import Path
import unittest

from codec import MODEL, messages_for, supervision, template_options
from transformers import AutoTokenizer


class ServingPrefixParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(MODEL).exists():
            raise unittest.SkipTest(f'Local model assets not found at {MODEL}; set V2C_MODEL_PATH')
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def test_budget_notices_do_not_change_earlier_assistant_prefixes(self):
        row = dict(id='prefix-parity', split='train', organization_complete=True,
                   messages=[
                       dict(role='user', content='Recreate the input.'),
                       dict(role='assistant', content='FIRST_ACTION',
                            reasoning_content='Inspect the input.'),
                       dict(role='tool', content='First tool observation.'),
                       dict(role='user', content='Environment budget: 99 calls remain.'),
                       dict(role='assistant', content='SECOND_ACTION',
                            reasoning_content='Correct the geometry.'),
                       dict(role='tool', content='Second tool observation.'),
                       dict(role='user', content='Environment budget: 98 calls remain.'),
                       dict(role='assistant', content='FINISH_ACTION',
                            reasoning_content='Submit the result.'),
                   ])
        for mode in ('no_think', 'think'):
            with self.subTest(mode=mode):
                messages = messages_for(row, mode)
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, **template_options(mode))
                for index, message in enumerate(messages):
                    if message['role'] != 'assistant':
                        continue
                    # Serving options are intentionally independent of codec options.
                    prefix = self.tokenizer.apply_chat_template(
                        messages[:index], tokenize=False, add_generation_prompt=True,
                        enable_thinking=mode == 'think', preserve_thinking=True,
                        reasoning_effort='medium')
                    self.assertTrue(text.startswith(prefix), (mode, index))
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                assistants = [m for m in messages if m['role'] == 'assistant']
                mask = supervision(ids, self.tokenizer, assistants, mode)
                targets = self.tokenizer.decode([token for token, keep in zip(ids, mask) if keep])
                for action in ['FIRST_ACTION', 'SECOND_ACTION', 'FINISH_ACTION']:
                    self.assertIn(action, targets)
                self.assertNotIn('Environment budget', targets)
                self.assertNotIn('tool observation', targets)
                self.assertNotIn('<think>', targets)
                if mode == 'no_think':
                    self.assertNotIn('</think>', targets)
                    self.assertNotIn('Inspect the input.', text)
                else:
                    self.assertIn('Inspect the input.', targets)


if __name__ == '__main__':
    unittest.main()
