# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native-resolution length planning must match actual multimodal encoding."""

import tempfile
import unittest
from pathlib import Path

import torch
from audit_native_lengths import count_tokens
from codec import MODEL, messages_for, processor, template_options
from PIL import Image


class NativeImageLengthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(MODEL).exists():
            raise unittest.SkipTest(f'Local model assets not found at {MODEL}; set V2C_MODEL_PATH')
        torch.set_num_threads(1)
        cls.processor = processor()

    def test_headers_predict_actual_image_expansion_in_both_modes(self):
        self.assertEqual(self.processor.image_processor.size['longest_edge'], 16777216)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = []
            for index, size in enumerate([(1524, 636), (512, 288)]):
                path = root / f'{index}.png'
                Image.new('RGB', size).save(path)
                paths.append(str(path))
            row = dict(id='native-images', split='train', organization_complete=True,
                       tools=[], messages=[
                           dict(role='user', content=[dict(type='image', image=p) for p in paths]
                                + [dict(type='text', text='Reconstruct the reference.')]),
                           dict(role='assistant', content='Inspect the shapes.', reasoning_content='Plan.'),
                           dict(role='user', content='Environment budget: 99 calls remain.'),
                           dict(role='assistant', content='Submit.', reasoning_content='Done.'),
                       ])
            for mode in ('no_think', 'think'):
                with self.subTest(mode=mode):
                    count = count_tokens(row, mode, self.processor)
                    encoded = self.processor.apply_chat_template(
                        messages_for(row, mode), tools=[], tokenize=True,
                        return_dict=True, return_tensors='pt', **template_options(mode))
                    self.assertEqual(count['sequence_tokens'], encoded['input_ids'].shape[1])
                    actual_images = sum(int(grid.prod()) // 4 for grid in encoded['image_grid_thw'])
                    self.assertEqual(count['image_tokens'], actual_images)
                    self.assertEqual(actual_images, 960 + 144)


if __name__ == '__main__':
    unittest.main()
