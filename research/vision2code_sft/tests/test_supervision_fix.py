from pathlib import Path
import unittest
import torch
from transformers import AutoTokenizer
from supervision_fix import fixed_prompt_end,repair_cached_mask
from codec import MODEL, supervision


class NativePrefixMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(MODEL).exists():
            raise unittest.SkipTest(f'Local model assets not found at {MODEL}; set V2C_MODEL_PATH')
        cls.tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)

    def test_merged_empty_newline(self):
        t=self.tokenizer
        ids=t.encode('<think>\n\n</think>\n\n<tool_call>',add_special_tokens=False)
        stop=fixed_prompt_end(ids,0,t,'think')
        self.assertEqual(t.decode(ids[:stop]),'<think>\n\n')
        self.assertTrue(t.decode(ids[stop:]).startswith('</think>'))

    def test_native_modes_and_failed_turn(self):
        t=self.tokenizer
        messages=[dict(role='user',content='Input text.'),
            dict(role='assistant',content='FAILED',reasoning_content='Bad guess',supervise=False),
            dict(role='tool',content='Diagnostic, not a target.'),
            dict(role='assistant',content='FINAL_CODE',reasoning_content='',supervise=True)]
        for mode in ('think','no_think'):
            text=t.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,
                enable_thinking=mode=='think',preserve_thinking=mode=='think',reasoning_effort='medium')
            ids=t.encode(text,add_special_tokens=False)
            mask=supervision(ids,t,[m for m in messages if m['role']=='assistant'],mode)
            selected=t.decode([x for x,m in zip(ids,mask) if m])
            self.assertIn('FAILED',selected)  # Native failed LLM outputs are supervised.
            self.assertNotIn('Diagnostic',selected)
            self.assertNotIn('<think>',selected)
            self.assertIn('FINAL_CODE',selected)
            self.assertTrue(selected.endswith('<|im_end|>'))

    def test_cached_correction_immutable_and_idempotent(self):
        t=self.tokenizer
        text='<|im_start|>assistant\n<think>\n\n</think>\n\nCODE<|im_end|>'
        ids=torch.tensor(t.encode(text,add_special_tokens=False))
        mask=torch.ones_like(ids,dtype=torch.float32)
        mask[:3]=0
        saved=dict(input_ids=ids,token_loss_mask=mask,statistics=dict(mode='think'))
        fixed,count=repair_cached_mask(saved,t)
        self.assertEqual(count,2)
        self.assertTrue(torch.equal(saved['token_loss_mask'],mask))
        self.assertIs(saved['input_ids'],fixed['input_ids'])
        again,count=repair_cached_mask(fixed,t)
        self.assertEqual(count,0)
        self.assertIs(again,fixed)


if __name__=='__main__':
    unittest.main()
