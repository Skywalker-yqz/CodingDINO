import json
from pathlib import Path
import unittest
from transformers import AutoTokenizer
from all_llm_supervision import build_mask, spans_from_mask, mask_from_spans
from codec import MODEL


class AllLLMSupervisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(MODEL).exists():
            raise unittest.SkipTest(f'Local model assets not found at {MODEL}; set V2C_MODEL_PATH')
        cls.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def ids(self, assistant, observation='', mode='think'):
        prefix = '<think>\n' if mode == 'think' else '<think>\n\n</think>\n\n'
        text = '<|im_start|>user\nIMAGE AND QUERY<|im_end|>\n<|im_start|>assistant\n'+prefix+assistant+'<|im_end|>\n'
        if observation:
            text += '<|im_start|>user\n<tool_response>'+observation+'</tool_response><|im_end|>\n'
        return self.tok.encode(text, add_special_tokens=False)

    def test_failed_llm_action_is_supervised_observation_is_not(self):
        ids = self.ids('Check syntax.</think>\n<tool_call>{"name":"execute","arguments":{}}</tool_call>', 'SyntaxError')
        mask, audit = build_mask(ids, self.tok, [dict(role='assistant', supervise=False)], 'think')
        self.assertGreater(sum(mask), 10)
        self.assertFalse(audit[0]['previous_supervise'])
        self.assertTrue(all(mask[audit[0]['target_start']:audit[0]['target_end']]))
        self.assertFalse(any(mask[audit[0]['target_end']:]))
        self.assertEqual(mask_from_spans(len(ids), spans_from_mask(mask)), mask)

    def test_unknown_outcome_and_missing_reasoning_do_not_block_target(self):
        ids = self.ids('<tool_call>{"name":"render","arguments":{}}</tool_call>', mode='no_think')
        mask, audit = build_mask(ids, self.tok, [dict(role='assistant', supervise=False)], 'no_think')
        self.assertTrue(all(mask[audit[0]['target_start']:audit[0]['target_end']]))
        self.assertFalse(any(mask[:audit[0]['target_start']]))

    def test_synthetic_finish_is_masked(self):
        ids = self.ids('Reason.</think>\nreal output')
        ids += self.tok.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>{"name":"finish","arguments":{}}</tool_call><|im_end|>', add_special_tokens=False)
        assistants = [dict(role='assistant'), dict(role='assistant',
            native_teacher_action=False, sft_origin='synthetic_postprocess_finish', supervise=True)]
        mask, audit = build_mask(ids, self.tok, assistants, 'think')
        self.assertFalse(any(mask[audit[1]['target_start']:audit[1]['target_end']]))

    def test_projected_wrapper_not_mislabeled_as_llm_output(self):
        ids = self.ids('Real reasoning.</think>\n<tool_call>{"name":"invalid_action","arguments":{}}</tool_call>')
        message = dict(role='assistant', tool_calls=[dict(function=dict(name='invalid_action'))])
        mask, audit = build_mask(ids, self.tok, [message], 'think')
        a, b = audit[0]['projected_call_spans_excluded'][0]
        self.assertFalse(any(mask[a:b]))
        self.assertTrue(mask[audit[0]['target_start']])

    def test_unpaired_and_invalid_spans_fail_closed(self):
        ids = self.ids('x</think>\ny')
        with self.assertRaises(ValueError):
            build_mask(ids, self.tok, [], 'think')
        with self.assertRaises(ValueError):
            mask_from_spans(10, [[2, 6], [5, 7]])

    def test_causal_gradient_masks_context_and_zero_weight_padding(self):
        import torch
        ids = self.ids('x</think>\nfinal code', 'OBSERVATION')
        mask, _ = build_mask(ids, self.tok, [dict(role='assistant', supervise=False)], 'think')
        logits = torch.zeros(2, len(ids)-1, 8, requires_grad=True)
        targets = torch.tensor(ids[1:]).remainder(8).repeat(2, 1)
        weights = torch.tensor(mask[1:], dtype=torch.float).repeat(2, 1)
        weights[1] = 0
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1,8), targets.reshape(-1),
                                               reduction='none').reshape_as(weights)
        (nll*weights).sum().div(weights.sum()).backward()
        self.assertFalse(logits.grad[weights == 0].any())
        self.assertTrue(logits.grad[weights == 1].any())


if __name__ == '__main__':
    unittest.main()
