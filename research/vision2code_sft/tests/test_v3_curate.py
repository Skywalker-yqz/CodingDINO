"""Candidate identity and exact trajectory-prefix regression checks."""
import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from v3_curate import (CurationConfig, best_candidate, observation_messages,
                      snapshot_one, task_key, truncate_messages)


class V3CurationTests(unittest.TestCase):
    def test_highest_score_and_earliest_tie(self):
        rows = [dict(ordinal=i, score={'dino': s}) for i, s in enumerate([.4, .8, .8, .7])]
        self.assertEqual(best_candidate(rows)['ordinal'], 1)

    def test_image_and_video_tasks_use_distinct_threshold_keys(self):
        self.assertEqual(task_key({'task_type': 'blender', 'input_modality': 'video'}), 'video2blender')
        self.assertEqual(task_key({'task_type': 'chart', 'input_modality': 'image'}), 'img2pythoncode')

    def test_cut_after_render_keeps_real_feedback_and_drops_later_edits(self):
        messages = [
            {'role': 'user', 'content': 'input'},
            {'role': 'assistant', 'tool_calls': [{'id': 'r'}, {'id': 'edit'}]},
            {'role': 'tool', 'tool_call_id': 'r', 'content': 'actual render'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'Image observation from render, tool_call_id=r:'},
                                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,eA=='}}]},
            {'role': 'tool', 'tool_call_id': 'edit', 'content': 'changed source'},
            {'role': 'assistant', 'content': 'later rewrite'},
        ]
        prefix = truncate_messages(messages, 'r')
        self.assertEqual(len(prefix), 4)
        self.assertEqual(prefix[1]['tool_calls'], [{'id': 'r'}])
        self.assertEqual(messages[1]['tool_calls'], [{'id': 'r'}, {'id': 'edit'}])
        self.assertEqual(prefix[2]['content'], 'actual render')

    def test_prior_tool_results_in_same_batch_stay_paired(self):
        messages = [
            {'role': 'assistant', 'tool_calls': [{'id': 'before'}, {'id': 'r'}, {'id': 'after'}]},
            {'role': 'tool', 'tool_call_id': 'before', 'content': 'failed earlier call'},
            {'role': 'tool', 'tool_call_id': 'r', 'content': 'render'},
            {'role': 'tool', 'tool_call_id': 'after', 'content': 'after'},
        ]
        prefix = truncate_messages(messages, 'r')
        self.assertEqual([x['id'] for x in prefix[0]['tool_calls']], ['before', 'r'])
        self.assertEqual(prefix[1]['content'], 'failed earlier call')

    def test_no_unbound_observation_is_invented(self):
        with self.assertRaises(StopIteration):
            truncate_messages([{'role': 'user', 'content': 'input'}], 'missing')

    def test_terminal_render_observation_preserves_pixels_and_call_id(self):
        event = {'content': 'actual content', 'tool_call_metadata': {
            'tool_call_id': 'r', 'function_name': 'render'}, 'extras': {
                'image_urls': [{'$image': {'path': 'media/sha', 'sha256': 'sha'}}]}}
        rows = observation_messages(event)
        self.assertEqual(rows[0]['tool_call_id'], 'r')
        self.assertEqual(rows[0]['content'], 'actual content')
        self.assertEqual(rows[1]['content'][1]['image_url']['url'], event['extras']['image_urls'][0])

    def test_real_snapshot_threshold_equality_and_pending_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source'
            (source / 'episode/tools').mkdir(parents=True)
            def store(value):
                payload = json.dumps(value).encode()
                sha = hashlib.sha256(payload).hexdigest()
                path = source / 'store/objects' / sha[:2] / sha
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                return {'sha256': sha, 'size': len(payload), 'media_type': 'application/json'}
            task = store({'id': 'test', 'task_type': 'html', 'input_modality': 'image',
                          'split': 'train', 'images': [{'role': 'target', 'observation_id': 'target'}]})
            artifact = store({'entrypoint': 'index.html'})
            execution = store({'status': 'ok', 'artifact_ref': artifact})
            rendered = store({'status': 'ok', 'operation': 'render', 'task_type': 'html',
                'artifact_ref': artifact, 'images': [{'observation_id': 'target'}],
                'extensions': {'execution_ref': execution}})
            (source / 'result.json').write_text(json.dumps({'episode': {'harness': 'v3'},
                'source_split': 'train', 'input_sha256': 'c' * 64, 'generation_completed_unix': 1}))
            (source / 'episode/tools/tool_state.json').write_text(json.dumps({'task_ref': task,
                'candidates': [{'artifact_ref': artifact, 'render_ref': rendered}], 'logs': {}}))
            cache = root / 'scores'
            key = hashlib.sha256(('protocol' + task['sha256'] + rendered['sha256']).encode()).hexdigest()
            score_file = cache / 'renders' / key[:2] / (key + '.json')
            score_file.parent.mkdir(parents=True)
            measured = dict(protocol='protocol', task_ref=task, artifact_ref=artifact,
                render_ref=rendered, source_sample=str(source), measured_at=2,
                score={'status': 'scored', 'execution_success': True, 'dino': .8,
                       'frame_scores': [{'observation_id': 'target', 'dino': .8}]})
            score_file.write_text(json.dumps(measured))
            index = root / 'sample.json'
            index.write_text(json.dumps({'source_sample': str(source), 'checks': []}))
            common = dict(scoring_root=cache, protocol='protocol', thresholds={'img2html': .8},
                harness='v3', max_sequence_tokens=204800, workers=1, seed=42)
            config = CurationConfig(output_root=root / 'equal', **common)
            self.assertEqual(snapshot_one(index, config, 3)['status'], 'quality_passed')
            measured['protocol'] = 'other-protocol'
            score_file.write_text(json.dumps(measured))
            config = CurationConfig(output_root=root / 'wrong-protocol', **common)
            rejected = snapshot_one(index, config, 3)
            self.assertEqual(rejected['reason'], 'validation_unknown')
            self.assertEqual(rejected['status'], 'rejected')
            score_file.unlink()
            config = CurationConfig(output_root=root / 'pending', **common)
            self.assertEqual(snapshot_one(index, config, 3)['reason'], 'valid_renders_pending_at_freeze')



if __name__ == '__main__':
    unittest.main()
