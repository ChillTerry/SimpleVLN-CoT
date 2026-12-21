"""Check navigation requests and action execution without Habitat or model weights."""

import argparse
import ast
import base64
import json
from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
from io import BytesIO, StringIO
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / 'vln'))
sys.path.insert(0, str(ROOT.parent / 'RL'))
import policy_config
from episode_artifacts import add_artifact_args
from recipe.vln_simplevln import prompt
from recipe.vln_simplevln.action import FORWARD_DISTANCE, TURN_ANGLE
from recipe.vln_simplevln.cot import COT_PROMPT_VERSION, CoTState

TREE = ast.parse((ROOT / 'vln/eval.py').read_text())


class Frame:
    def __init__(self, label):
        self.label = str(label)

    def astype(self, _):
        return self

    def convert(self, _):
        return self

    def resize(self, size, resample):
        return self

    def save(self, stream, format):
        stream.write(self.label.encode())


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.output = '<plan>- id: SG_01\n  text: Go to the door.</plan><actions>forward 25 cm</actions>'

        def client(**settings):
            def create(**request):
                self.requests.append((settings['base_url'], deepcopy(request)))
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=self.output), finish_reason='stop')])
            return SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)))

        nodes = [n for n in TREE.body if isinstance(n, ast.ClassDef)
                 or isinstance(n, ast.FunctionDef) and n.name == 'encode_image_base64']
        lhpr_tree = ast.parse((ROOT / 'vln/lhpr_agent.py').read_text())
        nodes.extend(n for n in lhpr_tree.body if isinstance(n, ast.ClassDef))
        image = SimpleNamespace(fromarray=lambda x: x, Resampling=SimpleNamespace(BICUBIC=3))
        namespace = dict(Agent=object, OpenAI=client, re=re, BytesIO=BytesIO, policy_config=policy_config,
                         base64=base64, Image=image,
                         random=SimpleNamespace(randint=lambda a, b: 3), httpx=SimpleNamespace(Client=Mock()),
                         CoTState=CoTState, prompt=prompt)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<navigation>', 'exec'), namespace)
        self.agent_class = namespace['SimpleVLN_Agent']
        self.lhpr_class = namespace['LHPR_Agent']
        self.agent = self.make_agent()
        self.instruction = 'Go to the door.'

    def make_agent(self, **kwargs):
        return self.agent_class('http://server-a/v1,http://server-b/v1', 'model', **kwargs)

    def act(self, frame):
        result = self.agent.act({'rgb': Frame(frame), 'instruction': {'text': self.instruction}},
                                {'distance_to_goal': 3}, 'episode')
        if result is None:
            return None
        self.agent.confirm_action(result['action'] == 0)
        return result['action']

    def image_labels(self, request):
        content = request['messages'][1]['content']
        return [base64.b64decode(item['image_url']['url'].split(',', 1)[1]).decode()
                for item in content if item['type'] == 'image_url']

    def latest_prompt(self):
        content = self.requests[-1][1]['messages'][1]['content']
        return ''.join(item.get('text', '<image>') for item in content)

    def test_ce_replans_after_two_commands_but_executes_third_stop_without_another_request(self):
        reference = json.loads((ROOT / 'tests/fixtures/simplevln_subgoals_summary_v3.json').read_text())
        self.assertEqual(COT_PROMPT_VERSION, reference['prompt_version'])
        self.instruction = reference['instruction']
        frame = 0
        for n, turn in enumerate(reference['decisions'], start=1):
            self.output = turn['assistant']
            indices = []
            for expected in turn['actions']:
                self.assertEqual(self.act(frame), expected)
                self.assertEqual(self.agent.action_source, 'model')
                indices.append(self.agent.command_index)
                frame += 1
            self.assertEqual(indices, turn['command_indices'])
            self.assertEqual(len(self.requests), n)
            request = self.requests[-1][1]
            self.assertEqual(request['messages'][0], {'role': 'system', 'content': [
                {'type': 'text', 'text': reference['system']}]})
            self.assertEqual(self.image_labels(request), list(map(str, turn['frames'])))
            self.assertEqual(self.latest_prompt(), turn['user'])
            self.assertEqual((request['model'], request['temperature'], request['top_p'],
                              request['max_completion_tokens']), ('model', .3, .95, 1024))
        self.assertEqual([endpoint for endpoint, _ in self.requests],
                         ['http://server-a/v1', 'http://server-b/v1'] * 2)

    def test_only_confirmed_actions_are_recorded(self):
        self.output = '<plan>- id: SG_01\n  text: Go</plan><actions>forward 75 cm, forward 25 cm, stop</actions>'
        result = self.agent.act({'rgb': Frame(0), 'instruction': {'text': self.instruction}},
                                {'distance_to_goal': 3}, 'episode')
        self.assertEqual(result, {'action': 1})
        self.assertEqual(self.agent.cot_state.executed, [])
        self.agent.confirm_action(episode_over=True)
        self.assertEqual(self.agent.cot_state.executed, ['forward 25 cm'])

    def test_unknown_command_fallback_and_state_memory(self):
        self.output = '<plan>- id: SG_01\n  text: Go</plan><actions>unknown</actions>'
        with patch('recipe.vln_simplevln.action.randint', return_value=2):
            self.assertEqual(self.act(0), 2)
        self.assertEqual(self.agent.action_source, 'fallback')
        self.output = '<state>{"summary":"Door."}</state><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(1), 1)
        self.assertIn('Executed actions:\nturn left 15 degree\n\n', self.latest_prompt())
        self.output = '<state>invalid</state><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(2), 1)
        self.output = '<actions>stop</actions>'
        self.assertEqual(self.act(3), 0)
        self.assertIn('Previous assessment (revise with current evidence):\nDoor.', self.latest_prompt())

    def test_lhpr_prompt_uses_executed_stop_count_and_training_action_units(self):
        from DataProcess.tool.lhpr_prompt import SYSTEM_PROMPT, build_lhpr_prompt

        agent = self.lhpr_class('http://server-a/v1', 'model', 25, 30)
        instruction = 'Go to the door, then to the chair.'

        def act(frame, stops):
            return agent.act({'rgb': Frame(frame), 'instruction': {'text': instruction}},
                             {'prior_stop_count': stops}, 'episode')['action']

        self.output = 'forward 25 cm, turn left 30 degree, turn right 30 degree'
        self.assertEqual([act(i, 0) for i in range(3)], [1, 2, 3])
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0][1]
        self.assertEqual((request['temperature'], request['top_p'], request['max_completion_tokens']),
                         (.3, .95, 512))
        self.assertEqual(request['messages'][0], {'role': 'system', 'content': [
            {'type': 'text', 'text': SYSTEM_PROMPT}]})
        self.assertEqual(self.latest_prompt(), build_lhpr_prompt(instruction, '<image>', '<image>', 0))
        self.output = 'stop'
        self.assertEqual(act(3, 0), 0)
        self.output = 'turn right 30 degree'
        self.assertEqual(act(4, 1), 3)
        self.assertEqual(self.latest_prompt(), build_lhpr_prompt(instruction, '<image>' * 4, '<image>', 1))
        self.assertEqual(self.image_labels(self.requests[-1][1]), ['0', '1', '2', '3', '4'])
        for invalid in ('stop, forward 25 cm', 'turn left 15 degree', 'forward 100 cm', None):
            self.output = invalid
            self.assertNotEqual(act(5, 1), 0)
            self.assertEqual(agent.action_source, 'fallback')

    def test_reject_invalid_plans_and_actions(self):
        plan = '<plan>- id: SG_01\n  text: Goal</plan>'
        for response, reason in [
            ('<plan>goal</plan><actions>stop</actions>', 'invalid_plan'),
            ('<plan>[]</plan><actions>stop</actions>', 'invalid_plan'),
            ('<plan>- text: Go</plan><actions>stop</actions>', 'invalid_plan'),
            (plan + '<actions>forward 25 cm, forward 25 cm, turn left 15 degree, stop</actions>', 'invalid_actions'),
            (plan + '<actions>stop, forward 25 cm, stop</actions>', 'invalid_actions'),
            (plan + '<actions></actions>', 'invalid_actions'),
            ('forward 25 cm', 'missing_actions'),
        ]:
            with self.subTest(response=response):
                self.agent.reset()
                self.output = response
                self.assertIsNone(self.act(0))
                self.assertEqual(self.agent.parse_failure, reason)
                self.assertEqual(self.agent.cot_state.executed, [])

    def test_lhpr_history_uses_absolute_indices_in_200_frame_window(self):
        record = Mock()
        agent = self.lhpr_class('http://server/v1', 'model', 25, 30, on_model_output=record)
        self.output = 'forward 25 cm'
        expected = {
            0: [0, 0],
            199: [0, 28, 57, 85, 113, 141, 170, 198, 199],
            200: [1, 29, 58, 86, 114, 142, 171, 199, 200],
            249: [50, 78, 107, 135, 163, 191, 220, 248, 249],
            499: [300, 328, 357, 385, 413, 441, 470, 498, 499],
        }
        for i in range(500):
            agent.act({'rgb': Frame(i), 'instruction': {'text': 'Go forward'}},
                      {'prior_stop_count': 0, 'distance_to_goal': 1}, 'episode')
            self.assertEqual(len(agent.rgb_list), min(i + 1, 200))
            if i in expected:
                self.assertEqual(record.call_args.args[0], expected[i])
                self.assertEqual(self.image_labels(self.requests[-1][1]), list(map(str, expected[i])))
        agent.reset()
        self.assertEqual(agent.rgb_list, [])
        self.assertEqual(agent.frame_index, -1)

    def test_lhpr_encodes_bicubic_png_once_per_frame_and_ce_keeps_jpeg(self):
        import numpy as np
        from PIL import Image

        namespace = self.agent_class.act.__globals__
        frames = [np.arange(512 * 512 * 3, dtype=np.uint8).reshape(512, 512, 3) + i for i in range(4)]
        original = [frame.copy() for frame in frames]
        agent = self.lhpr_class('http://server/v1', 'model', 25, 30)
        encode = Mock(wraps=namespace['encode_image_base64'])
        with patch.dict(namespace, Image=Image, encode_image_base64=encode):
            self.output = 'forward 75 cm'
            for frame in frames:
                agent.act({'rgb': frame, 'instruction': {'text': 'Go forward'}}, {'prior_stop_count': 0}, 'episode')
            self.assertEqual(encode.call_count, 4)
            self.assertEqual(len(self.requests), 2)
            images = [x['image_url']['url'] for x in self.requests[-1][1]['messages'][1]['content']
                      if x['type'] == 'image_url']
            self.assertEqual(len(images), 4)
            for url, frame, source in zip(images, frames, original):
                prefix, data = url.split(',', 1)
                self.assertEqual(prefix, 'data:image/png;base64')
                with Image.open(BytesIO(base64.b64decode(data, validate=True))) as decoded:
                    self.assertEqual((decoded.format, decoded.mode, decoded.size), ('PNG', 'RGB', (369, 369)))
                    expected = Image.fromarray(source).resize((369, 369), Image.Resampling.BICUBIC)
                    self.assertEqual(decoded.tobytes(), expected.tobytes())
                np.testing.assert_array_equal(frame, source)

            self.output = '<plan>- id: SG_01\n  text: Go</plan><actions>stop</actions>'
            self.agent.act({'rgb': frames[0], 'instruction': {'text': 'Go'}}, {}, 'episode')
            content = self.requests[-1][1]['messages'][1]['content']
            url = next(item['image_url']['url'] for item in content if item['type'] == 'image_url')
            prefix, data = url.split(',', 1)
            self.assertEqual(prefix, 'data:image/jpeg;base64')
            with Image.open(BytesIO(base64.b64decode(data))) as decoded:
                self.assertEqual((decoded.format, decoded.size), ('JPEG', (512, 512)))

    def test_cot_prompt_carries_plan_history_and_summary(self):
        self.agent = self.make_agent()
        plan = '- id: SG_01\n  text: Go to the door'
        self.output = f'<plan>{plan}</plan>\n<actions>forward 50 cm, forward 25 cm, turn right 15 degree</actions>'
        self.assertEqual([self.act(i) for i in range(3)], [1, 1, 1])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0][1]['max_completion_tokens'], 1024)
        self.assertTrue(self.latest_prompt().startswith(
            'History: <image>\nCurrent: <image>\n\nInstruction:\nGo to the door.'))
        self.assertIn('Return <plan> as an ordered YAML list', self.latest_prompt())

        state = '{"completed_subgoals": [], "active_subgoal": "SG_01", "decision": "execute", "summary": "At the door."}'
        self.output = f'<state>{state}</state><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(3), 1)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.image_labels(self.requests[-1][1]), ['0', '1', '2', '3'])
        self.assertIn('Executed actions:\nforward 50 cm, forward 25 cm\n\n', self.latest_prompt())
        self.output = '<actions>stop</actions>'
        self.assertEqual(self.act(4), 0)
        self.assertIn('Executed actions:\nforward 50 cm, forward 25 cm\nforward 25 cm\n\n',
                      self.latest_prompt())
        self.assertNotIn('turn right 15 degree', self.latest_prompt())
        self.assertIn('Previous assessment (revise with current evidence):\nAt the door.',
                      self.latest_prompt())
        self.assertNotIn('"completed_subgoals"', self.latest_prompt())

        self.agent.reset()
        self.output = '<plan>- id: SG_01\n  text: Go</plan><actions>stop</actions>'
        self.assertEqual(self.act(7), 0)
        self.assertEqual(self.image_labels(self.requests[-1][1]), ['7', '7'])
        self.assertIn('Instruction:\nGo to the door.', self.latest_prompt())
        self.assertNotIn('Previous assessment', self.latest_prompt())
        self.assertNotIn('Executed actions', self.latest_prompt())

    def test_cot_requires_closed_blocks_and_records_raw_output(self):
        record_output = Mock()
        self.agent = self.make_agent(max_completion_tokens=200,
                                    on_model_output=record_output)
        bad_responses = ['<actions>stop</actions>', '<plan>unclosed<actions>stop</actions>',
                         '<plan>- id: SG_01\n  text: Goal</plan><actions>stop', None]
        for response in bad_responses:
            with self.subTest(response=response):
                self.agent.reset()
                self.output = response
                requests_before = len(self.requests)
                self.assertIsNone(self.act(0))
                self.assertEqual(len(self.requests), requests_before + 1)
                self.assertEqual(self.requests[-1][1]['max_completion_tokens'], 200)
        self.assertEqual([call.args[1] for call in record_output.call_args_list], bad_responses)

        self.output = '<plan>- id: SG_01\n  text: Goal</plan><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(0), 1)
        self.output = '<actions>forward 25 cm</actions>'
        self.assertEqual(self.act(1), 1)
        self.output = '<state>no actions</state>'
        self.assertIsNone(self.act(2))

    def test_cot_samples_full_observed_episode_history(self):
        record_output = Mock()
        self.agent = self.make_agent(on_model_output=record_output)
        self.output = '<plan>- id: SG_01\n  text: Goal</plan><actions>forward 25 cm</actions>'
        self.assertEqual(self.act(0), 1)
        self.output = '<actions>forward 25 cm</actions>'
        for frame in range(1, 13):
            self.assertEqual(self.act(frame), 1)
        self.assertEqual(self.image_labels(self.requests[-1][1]),
                         ['0', '2', '3', '5', '6', '8', '9', '11', '12'])
        self.assertEqual(record_output.call_args.args[0], [0, 2, 3, 5, 6, 8, 9, 11, 12])


class CommandLineTests(unittest.TestCase):
    def test_cli_protocol_and_evaluation_arguments(self):
        node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        calls = []
        namespace = dict(argparse=argparse, seed_all=lambda: None,
                         os=os, add_artifact_args=add_artifact_args,
                         resolve_vllm_urls=lambda _: 'http://server/v1',
                         result_directory_lock=lambda _: nullcontext(),
                         run_evaluation=lambda args, _: calls.append(args), print=lambda *a: None,
                         FORWARD_DISTANCE=FORWARD_DISTANCE, TURN_ANGLE=TURN_ANGLE,
                         COT_PROMPT_VERSION=COT_PROMPT_VERSION)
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

        for flag, value in (('--cot-prompt-version', 'v4'), ('--cot-prompt-version', 'v3'),
                            ('--cot-prompt-version', 'historical'), ('--policy-format', 'legacy'),
                            ('--policy-format', 'unknown'), ('--turn-angle', '30'), ('--forward-distance', '50')):
            with self.subTest(value=value), patch('sys.argv', argv + [flag, value]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                namespace['main']()
        with patch('sys.argv', argv + ['--cot-prompt-version', COT_PROMPT_VERSION]):
            namespace['main']()
        self.assertEqual(calls[-1].cot_prompt_version, COT_PROMPT_VERSION)


if __name__ == '__main__':
    unittest.main()
