"""Check navigation requests and action execution without Habitat or model weights."""

import argparse
import ast
import base64
from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vln'))
from episode_artifacts import add_artifact_args

TREE = ast.parse((ROOT / 'vln/eval.py').read_text())


class Frame:
    def __init__(self, label):
        self.label = str(label)

    def astype(self, _):
        return self

    def convert(self, _):
        return self

    def save(self, stream, format):
        stream.write(self.label.encode())


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.output = 'forward 25 cm'

        def client(**settings):
            def create(**request):
                self.requests.append((settings['base_url'], deepcopy(request)))
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=self.output), finish_reason='stop')])
            return SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)))

        nodes = [n for n in TREE.body if isinstance(n, (ast.Assign, ast.ClassDef))
                 or isinstance(n, ast.FunctionDef) and n.name == 'encode_image_base64']
        nodes = [n for n in nodes if not isinstance(n, ast.Assign)
                 or any(isinstance(t, ast.Name) and t.id == 'SYSTEM_PROMPT' for t in n.targets)]
        namespace = dict(Agent=object, OpenAI=client, re=re, json=json, BytesIO=BytesIO,
                         base64=base64, Image=SimpleNamespace(fromarray=lambda x: x),
                         random=SimpleNamespace(randint=lambda a, b: 3))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<navigation>', 'exec'), namespace)
        self.agent_class = namespace['SimpleVLN_Agent']
        self.agent = self.make_agent()

    def make_agent(self, **kwargs):
        return self.agent_class(
            'http://server-a/v1,http://server-b/v1', 'model',
            25, 15, 10, 1.0, **kwargs)

    def act(self, frame):
        result = self.agent.act({'rgb': Frame(frame), 'instruction': {'text': 'Go to the door.'}},
                                {'distance_to_goal': 3}, 'episode')
        return None if result is None else result['action']

    def image_labels(self, request):
        content = request['messages'][1]['content']
        return [base64.b64decode(item['image_url']['url'].split(',', 1)[1]).decode()
                for item in content if item['type'] == 'image_url']

    def latest_prompt(self):
        content = self.requests[-1][1]['messages'][1]['content']
        return ''.join(item.get('text', '<image>') for item in content)

    def test_prompt_images_sampling_and_request_parameters(self):
        for i in range(12):
            self.assertEqual(self.act(i), 1)
        first = self.requests[0][1]
        self.assertEqual(first['messages'][0], {'role': 'system', 'content': [
            {'type': 'text', 'text': 'You are a visual language navigation model.'}]})
        self.assertEqual(self.image_labels(first), ['0', '0'])
        texts = [item['text'] for item in first['messages'][1]['content']
                 if item['type'] == 'text']
        self.assertEqual(texts, [
            'Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations',
            ' and an image of the current observation',
            ". Your assigned task is: 'Go to the door.'. Analyze this series of images to decide your next move, "
            'which could involve turning left or right by a specific degree or moving forward a certain distance.',
        ])
        self.assertEqual((first['model'], first['temperature'], first['top_p'],
                          first['max_completion_tokens']), ('model', .3, .95, 512))
        self.assertEqual([endpoint for endpoint, _ in self.requests[:4]],
                         ['http://server-a/v1', 'http://server-b/v1'] * 2)
        self.assertEqual(self.image_labels(self.requests[-1][1]),
                         ['2', '3', '4', '5', '7', '8', '9', '10', '11'])

    def test_full_prompt_matches_training_converter(self):
        source = ROOT.parent / 'DataProcess/tool/convert_vln.py'
        if not source.exists():
            source = ROOT / 'tests/fixtures/navigation_prompt.json'
            reference = json.loads(source.read_text(encoding='utf-8'))
            expected_system = reference['system']
            def build_prompt(instruction, count):
                return reference['template'].format('<image>' * (count - 1), '<image>', instruction)
        else:
            tree = ast.parse(source.read_text(encoding='utf-8'))
            nodes = [n for n in tree.body if (
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                    {'SYSTEM_PROMPT', 'VLN_PROMPT_TEMPLATE'} for t in n.targets)) or (
                isinstance(n, ast.FunctionDef) and n.name == 'build_vln_prompt')]
            ns = {}
            exec(compile(ast.Module(body=nodes, type_ignores=[]), '<training-prompt>', 'exec'), ns)
            expected_system, build_prompt = ns['SYSTEM_PROMPT'], ns['build_vln_prompt']
        for frame in range(12):
            self.act(frame)
            request = self.requests[-1][1]
            system = ''.join(x['text'] for x in request['messages'][0]['content'])
            parts = request['messages'][1]['content']
            prompt = ''.join(x['text'] if x['type'] == 'text' else '<image>' for x in parts)
            count = sum(x['type'] == 'image_url' for x in parts)
            self.assertEqual(system, expected_system)
            self.assertEqual(prompt, build_prompt('Go to the door.', count))

    def test_actions_are_limited_and_pending_actions_avoid_extra_requests(self):
        record_output = Mock()
        self.agent = self.make_agent(on_model_output=record_output)
        self.output = ' \n<think>plan\nnext move</think>forward 150 cm, left 30 degrees, right 90 degrees '
        self.assertEqual([self.act(i) for i in range(5)], [1, 1, 1, 2, 2])
        self.assertEqual(len(self.requests), 1)
        record_output.assert_called_once_with([0, 0], self.output, 'stop', distance=3, goal_index=None)
        self.agent.reset()
        self.output = 'stop'
        self.assertEqual(self.act(5), 0)
        self.assertEqual(self.image_labels(self.requests[-1][1]), ['5', '5'])

    def test_action_parsing_and_invalid_output_fallback(self):
        for text, expected in [('forward', (1, 25)), ('turn left', (2, 15)),
                               ('turn right', (3, 15)), ('<answer>STOP</answer>', (0, None)),
                               ('unrecognized', (None, None))]:
            with self.subTest(text=text):
                self.assertEqual(self.agent.extract_result(text), expected)
        self.output = 'unrecognized'
        self.assertEqual(self.act(0), 3)
        self.assertEqual(self.agent.action_source, 'fallback')

    def test_lhpr_sft_prompt_uses_executed_stop_count_and_training_action_units(self):
        from DataProcess.tool.lhpr_prompt import build_lhpr_prompt

        agent = self.agent_class('http://server-a/v1', 'model', 25, 30, 200, 1.0,
                                 policy_format='lhpr_sft')
        instruction = 'Go to the door, then to the chair.'

        def act(frame, stops):
            return agent.act({'rgb': Frame(frame), 'instruction': {'text': instruction}},
                             {'prior_stop_count': stops}, 'episode')['action']

        self.output = 'forward 25 cm, turn left 30 degree, turn right 30 degree'
        self.assertEqual([act(i, 0) for i in range(3)], [1, 2, 3])
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0][1]
        self.assertEqual(request['temperature'], 0)
        self.assertEqual(request['max_completion_tokens'], 256)
        self.assertEqual(self.latest_prompt(), build_lhpr_prompt(instruction, '<image>', '<image>', 0))
        self.output = 'stop'
        self.assertEqual(act(3, 0), 0)
        self.output = 'turn right 30 degree'
        self.assertEqual(act(4, 1), 3)
        self.assertEqual(self.latest_prompt(), build_lhpr_prompt(instruction, '<image>' * 4, '<image>', 1))
        self.assertEqual(self.image_labels(self.requests[-1][1]), ['0', '1', '2', '3', '4'])
        for invalid in ('stop, forward 25 cm', 'turn left 15 degree', 'forward 100 cm'):
            self.output = invalid
            self.assertNotEqual(act(5, 1), 0)
            self.assertEqual(agent.action_source, 'fallback')

    def test_cot_matches_exported_v4_conversation(self):
        fixture = json.loads((ROOT / 'tests/fixtures/cot_prompt_v4.json').read_text(encoding='utf-8'))
        self.agent = self.make_agent(policy_format='cot')
        for i, turn in enumerate(fixture['turns']):
            with self.subTest(turn=i):
                self.output = turn['assistant']
                self.assertEqual(self.act(i), 0 if i == len(fixture['turns']) - 1 else 1)
                request = self.requests[-1][1]
                self.assertEqual(request['messages'][0]['content'][0]['text'], fixture['system'])
                self.assertEqual(self.latest_prompt(), turn['user'])
                self.assertEqual(self.image_labels(request), list(map(str, turn['frames'])))
                self.assertEqual(request['max_completion_tokens'], 1024)

        self.agent.reset()
        self.output = '<plan></plan><actions>stop</actions>'
        self.assertEqual(self.act(7), 0)
        self.assertEqual(self.image_labels(self.requests[-1][1]), ['7', '7'])
        self.assertEqual(self.latest_prompt(), fixture['turns'][0]['user'])

    def test_cot_ignores_invalid_states_and_keeps_latest_summary(self):
        self.agent = self.make_agent(policy_format='cot')
        self.output = '<plan>goal</plan><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(0), 1)
        self.output = '<state>not JSON</state><actions>turn left 15 degree</actions>'
        self.assertEqual(self.act(1), 2)
        self.output = '<state>{"summary":"By the door."}</state><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(2), 1)
        self.assertNotIn('Previous assessment', self.latest_prompt())
        for i, state in enumerate(['broken', '[]', '{}', '{"summary":null}', '{"summary":"  "}',
                                   '{"summary":42}', 'null'], start=3):
            with self.subTest(state=state):
                self.output = f'<state>{state}</state><actions>forward 25 cm</actions>'
                self.assertEqual(self.act(i), 1)
                self.assertIn('Previous assessment (revise with current evidence):\nBy the door.\n\n',
                              self.latest_prompt())
        self.output = '<actions>stop</actions>'
        self.assertEqual(self.act(10), 0)
        self.assertIn('By the door.', self.latest_prompt())

    def test_cot_executes_two_commands_with_wrapped_or_compact_labels(self):
        self.agent = self.make_agent(policy_format='cot')
        self.output = '<plan>goal</plan><actions>forward 50 cm,\n turn left 15 degree,stop</actions>'
        self.assertEqual([self.act(i) for i in range(3)], [1, 1, 2])
        self.assertEqual(len(self.requests), 1)
        self.output = '<actions>forward 36 cm,unrecognized, stop</actions>'
        self.assertEqual([self.act(i) for i in (3, 4)], [1, 3])
        self.assertEqual(self.agent.action_source, 'fallback')
        self.output = '<actions></actions>'
        self.assertEqual(self.act(5), 3)
        self.assertEqual(self.agent.action_source, 'fallback')

    def test_cot_requires_closed_blocks_and_accepts_empty_plan_text(self):
        record_output = Mock()
        self.agent = self.make_agent(policy_format='cot', max_completion_tokens=200,
                                    on_model_output=record_output)
        bad_responses = ['<actions>stop</actions>', '<plan>unclosed<actions>stop</actions>',
                         '<plan>goal</plan><actions>stop', None]
        for response in bad_responses:
            with self.subTest(response=response):
                self.agent.reset()
                self.output = response
                requests_before = len(self.requests)
                self.assertIsNone(self.act(0))
                self.assertEqual(len(self.requests), requests_before + 1)
                self.assertEqual(self.requests[-1][1]['max_completion_tokens'], 200)
        self.assertEqual([call.args[1] for call in record_output.call_args_list], bad_responses)

        self.output = '<plan></plan><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(0), 1)
        self.output = '<actions>forward 25 cm</actions>'
        self.assertEqual(self.act(1), 1)
        self.output = '<state>no actions</state>'
        self.assertIsNone(self.act(2))

    def test_cot_samples_full_observed_episode_history(self):
        record_output = Mock()
        self.agent = self.make_agent(policy_format='cot', on_model_output=record_output)
        self.output = '<plan>goal</plan><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(0), 1)
        self.output = '<actions>forward 25 cm</actions>'
        for frame in range(1, 13):
            self.assertEqual(self.act(frame), 1)
        self.assertEqual(self.image_labels(self.requests[-1][1]),
                         ['0', '2', '3', '5', '6', '8', '9', '11', '12'])
        self.assertEqual(record_output.call_args.args[0], [0, 2, 3, 5, 6, 8, 9, 11, 12])


class CommandLineTests(unittest.TestCase):
    def test_video_alias_and_legacy_generation_flag(self):
        node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        calls = []
        namespace = dict(argparse=argparse, seed_all=lambda: None,
                         os=os, add_artifact_args=add_artifact_args,
                         resolve_vllm_urls=lambda _: 'http://server/v1',
                         result_directory_lock=lambda _: nullcontext(),
                         run_evaluation=lambda args, _: calls.append(args), print=lambda *a: None)
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<cli>', 'exec'), namespace)
        argv = ['eval.py', '--exp-config', 'config.yaml', '--split-num', '1', '--result-path', 'results']
        for metadata in ('0', '1'):
            with patch.dict(os.environ, {'SAVE_METADATA': metadata}), patch('sys.argv', argv):
                namespace['main']()
            self.assertFalse(calls[-1].save_video)
            self.assertEqual(calls[-1].save_metadata, metadata == '1')
        with patch.dict(os.environ, {'SAVE_METADATA': '0'}), patch('sys.argv', argv + ['--save-metadata']):
            namespace['main']()
        self.assertTrue(calls[-1].save_metadata)
        for video_flag in ('--save-video', '--save_vedio'):
            with patch('sys.argv', argv + [video_flag, '--num-generations', '1']):
                namespace['main']()
            self.assertTrue(calls[-1].save_video)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '5,2'}), patch(
                'sys.argv', argv + ['--split-num', '3', '--sim-gpu-ids', '0,1,0']):
            namespace['main']()
        self.assertEqual(calls[-1].sim_gpu_ids, [0, 1, 0])
        with patch('sys.argv', argv + ['--num-generations', '2']), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                namespace['main']()
        self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
