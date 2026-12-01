# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actual Qwen template compatibility for preserved failed tool arguments."""
import copy,json,unittest
from pathlib import Path
from transformers import AutoTokenizer
from codec import MODEL, project_raw_tool_arguments


class RawArgumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(MODEL).exists():
            raise unittest.SkipTest(f'Local model assets not found at {MODEL}; set V2C_MODEL_PATH')
        cls.tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    def render(self,messages):
        return self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False,preserve_thinking=False)
    def message(self,args):
        return [{'role':'user','content':'input'}, {'role':'assistant','content':'Inspect.', 'tool_calls':[{'id':'r','type':'function','function':{'name':'view_image','arguments':args}}]}]
    def test_valid_mapping_keeps_native_text_identical(self):
        original=self.message({'path':'target.png','regions':[1,2]})
        projected,audit=project_raw_tool_arguments(original,self.tokenizer)
        self.assertEqual(self.render(original),self.render(projected));self.assertEqual(audit,[])
    def test_valid_transport_json_becomes_its_exact_native_mapping(self):
        original=self.message('{"path":"target.png"}')
        projected,audit=project_raw_tool_arguments(original,self.tokenizer)
        self.assertEqual(self.render(projected),self.render(self.message({'path':'target.png'})))
        self.assertIsInstance(original[-1]['tool_calls'][0]['function']['arguments'],str)
    def test_invalid_arguments_are_literal_and_not_repaired(self):
        raw='{"path":"target.png","bbox":0,200,200,512}'
        original=self.message(raw);saved=copy.deepcopy(original)
        projected,audit=project_raw_tool_arguments(original,self.tokenizer)
        text=self.render(projected)
        self.assertIn(raw,text);self.assertEqual(original,saved)
        self.assertEqual(len(audit),1)
        self.assertIn('<function=view_image>',text)
        self.assertNotIn('<parameter=raw_arguments>',text)
    def test_text_parts_preserve_their_content_and_raw_call(self):
        original=self.message('{broken')
        original[-1]['content']=[{'type':'text','text':'Inspect.'}]
        saved=copy.deepcopy(original)
        projected,audit=project_raw_tool_arguments(original,self.tokenizer)
        self.assertIn('Inspect.',self.render(projected))
        self.assertIn('{broken',self.render(projected))
        self.assertEqual(original,saved)
        self.assertEqual(len(audit),1)
    def test_adjacent_valid_call_preserves_its_native_block(self):
        original=self.message('{broken')
        valid={'id':'v','type':'function','function':{'name':'read_file','arguments':{'path':'result.svg','offset':1}}}
        original[-1]['tool_calls'].append(valid)
        projected,audit=project_raw_tool_arguments(original,self.tokenizer)
        separate=self.message({});separate[-1]['content']='';separate[-1]['tool_calls']=[valid]
        native=self.render(separate);start=native.index('<tool_call>');end=native.rfind('</tool_call>')+len('</tool_call>')
        self.assertIn(native[start:end],self.render(projected));self.assertEqual(len(audit),1)


if __name__=='__main__':unittest.main()
