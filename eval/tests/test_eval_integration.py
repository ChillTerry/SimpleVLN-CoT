"""Exercise real multiprocessing orchestration with a tiny simulator substitute."""
import ast
from collections import Counter
from contextlib import ExitStack, nullcontext, redirect_stdout
from copy import copy, deepcopy
from hashlib import sha256
import io
from itertools import chain
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Queue
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vln'))
from episode_artifacts import EpisodeArtifacts
import eval_lhpr_vln as lhpr
from result_store import append_result, load_result_rows, result_directory_lock
sys.path.insert(0, str(ROOT.parent / 'RL'))
from recipe.vln_simplevln.action import MAX_COMMANDS_PER_DECISION
from recipe.vln_simplevln.cot import COT_PROMPT_VERSION


class Dataset:
    def __init__(self, episodes):
        self.episodes = episodes


class Environment:
    def __init__(self, config, dataset):
        self.episodes = dataset.episodes
        self.current_episode = None
    def reset(self):
        if self.current_episode.fail:
            raise RuntimeError('This completed episode should have been skipped')
        self.episode_over = False
        return {'instruction': {'text': self.current_episode.instruction.instruction_text}}
    def get_metrics(self):
        return dict(success=1, spl=.5, oracle_success=1, distance_to_goal=1, path_length=2)
    def step(self, action):
        self.episode_over = True
        return {}
    def close(self):
        pass


class Agent:
    def __init__(self, *args, **kwargs):
        self.on_model_output = kwargs.get('on_model_output')
        self.action_source = 'model'
        self.command_index = 0
    def confirm_action(self, episode_over):
        pass
    def reset(self):
        pass
    def act(self, *args):
        if self.on_model_output:
            self.on_model_output([0, 0], 'stop', 'stop', distance=1, command_count=1)
        return {'action': 0}


class Progress:
    def __init__(self, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def update(self, *args): pass
    def set_postfix(self, **kwargs): pass


def run_mock_evaluation(dataset, result_path, *, environment=Environment, dataset_config=None,
                        step_limit=400, agent=Agent, **overrides):
    simulator = SimpleNamespace(forward_step_size=.25, turn_angle=15,
                                habitat_sim_v0=SimpleNamespace(gpu_device_id=-1))
    if dataset_config is None:
        dataset_config = SimpleNamespace(type='mock')
    cfg = SimpleNamespace(habitat=SimpleNamespace(dataset=dataset_config,
                          environment=SimpleNamespace(max_episode_steps=step_limit),
                          simulator=simulator, task=SimpleNamespace(measurements={'path_length': {}})))
    habitat = SimpleNamespace(
        datasets=SimpleNamespace(make_dataset=lambda **kwargs: dataset),
        config=SimpleNamespace(read_write=nullcontext),
    )
    ns = dict(Env=environment, SimpleVLN_Agent=agent, time=time, ExitStack=ExitStack,
              chain=chain, copy=copy, deepcopy=deepcopy, json=json, mp=mp.get_context('fork'), Empty=Empty,
              sha256=sha256, Path=Path, Counter=Counter, EpisodeArtifacts=EpisodeArtifacts,
              np=SimpleNamespace(isfinite=math.isfinite), tqdm=Progress,
              habitat=habitat, get_config=lambda _: cfg,
              load_result_rows=load_result_rows, append_result=append_result,
              COT_PROMPT_VERSION=COT_PROMPT_VERSION, MAX_COMMANDS_PER_DECISION=MAX_COMMANDS_PER_DECISION)
    tree = ast.parse((ROOT / 'vln/eval.py').read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                 ('evaluate_agent', 'exclude_unreachable_rxr_episodes', 'run_evaluation',
                  'evaluate_pending', 'stop_workers', 'summarize_results')]
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<eval>', 'exec'), ns)
    args = SimpleNamespace(exp_config='mock', save_video=False, save_metadata=False, pass_k=2, split_num=64,
                           vllm_model_name='mock', result_path=result_path,
                           forward_distance=25, turn_angle=15,
                           resolution_ratio=1, cpu=False, sim_gpu_ids=None,
                           policy_format='cot', cot_prompt_version=COT_PROMPT_VERSION,
                           max_completion_tokens=None)
    vars(args).update(overrides)
    with result_directory_lock(result_path), redirect_stdout(io.StringIO()):
        ns['run_evaluation'](args, 'http://localhost:8001/v1')


class IntegrationTests(unittest.TestCase):
    def test_cot_failure_uses_current_metrics_and_continues_trials(self):
        episode = SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id='1', fail=False,
                                  instruction=SimpleNamespace(instruction_text='Go forward'))
        dataset = Dataset([episode])
        attempted_actions = iter([(None, 'missing_plan'), (1, None), (None, 'missing_actions'), (0, None)])
        stepped_actions = []

        class CotEnvironment(Environment):
            def reset(self):
                self.distance = 2
                stepped_actions.append([])
                return super().reset()

            def step(self, action):
                stepped_actions[-1].append(action['action'])
                self.episode_over = action['action'] == 0
                if action['action'] == 1:
                    self.distance -= .25
                return {}

            def get_metrics(self):
                return dict(success=1, spl=.5, oracle_success=1, distance_to_goal=self.distance,
                            path_length=2 - self.distance, ndtw=.6, sdtw=.6)

        class CotAgent(Agent):
            def act(self, obs, info, episode_id):
                action, self.parse_failure = next(attempted_actions)
                frame = len(stepped_actions[-1])
                finish_reason = 'length' if self.parse_failure == 'missing_actions' else 'stop'
                self.on_model_output([0, frame], 'raw', finish_reason, distance=info['distance_to_goal'],
                                     command_count=1)
                return None if action is None else {'action': action}

        tree = ast.parse((ROOT / 'vln/eval.py').read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == 'evaluate_agent')
        ns = dict(Env=CotEnvironment, SimpleVLN_Agent=CotAgent, time=time, ExitStack=ExitStack,
                  chain=chain, copy=copy, EpisodeArtifacts=EpisodeArtifacts, Path=Path,
                  COT_PROMPT_VERSION=COT_PROMPT_VERSION, MAX_COMMANDS_PER_DECISION=MAX_COMMANDS_PER_DECISION)
        exec(compile(ast.Module(body=[worker], type_ignores=[]), '<eval>', 'exec'), ns)
        trials = []
        tasks = Queue()
        tasks.put((0, (0, 1, 2), ''))
        tasks.put(None)
        with tempfile.TemporaryDirectory() as path:
            args = SimpleNamespace(exp_config='config/vln_rxr.yaml', save_video=False, save_metadata=True,
                                   result_path=path, vllm_model_name='mock', pass_k=3, cpu=False,
                                   forward_distance=25, turn_angle=15, resolution_ratio=1,
                                   policy_format='cot', cot_prompt_version=COT_PROMPT_VERSION,
                                   max_completion_tokens=None)
            ns['evaluate_agent'](SimpleNamespace(put=trials.append), 'http://localhost/v1',
                                 SimpleNamespace(habitat=None), dataset, tasks, args)
            traces = [
                json.loads((Path(path) / 'metadata' / outcome / f'1_{trial}.json').read_text())
                for trial, outcome in enumerate(('failure', 'failure', 'success'))
            ]
            self.assertFalse((Path(path) / 'video').exists())
        self.assertEqual(stepped_actions, [[], [1], [0]])
        self.assertEqual([trial['success'] for trial in trials], [0, 0, 1])
        rows = [trial['result_row'] for trial in trials]
        self.assertEqual([(row['steps'], row['success'], row['spl'], row['sdtw']) for row in rows],
                         [(0, 0, 0, 0), (1, 0, 0, 0), (1, 1, .5, .6)])
        self.assertEqual([(row['ne'], row['os'], row['ndtw'], row['path_length']) for row in rows[:2]],
                         [(2, 1, .6, 0), (1.75, 1, .6, .25)])
        self.assertEqual([trace['termination_reason'] for trace in traces],
                         ['missing_plan', 'missing_actions', 'model_stop'])
        for trace in traces:
            self.assertEqual(trace['cot_prompt_version'], 'simplevln_subgoals_summary_v3')
            self.assertEqual(trace['protocol_action_limit'], 2)
        self.assertEqual(traces[1]['outputs'][0]['executed_command_indices'], [0])
        self.assertEqual(traces[1]['outputs'][0]['ignored_command_count'], 0)
        self.assertEqual(traces[0]['outputs'][0]['executed_actions'], [])
        self.assertEqual(traces[1]['outputs'][0]['executed_actions'], [
            dict(frame_index=1, action='forward', source='model', distance_to_goal_m=1.75),
        ])
        self.assertEqual(traces[1]['outputs'][-1]['finish_reason'], 'length')
        self.assertEqual(traces[1]['outputs'][-1]['current_frame_index'], 1)
        self.assertEqual(traces[2]['metrics']['success'], 1)

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses Linux fork workers')
    def test_environment_end_step_limit_and_stall_have_distinct_reasons(self):
        episode = SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id='1', fail=False,
                                  instruction=SimpleNamespace(instruction_text='Go forward'))

        class ForwardAgent(Agent):
            def reset(self):
                self.frame = 0

            def act(self, obs, info, episode_id):
                self.on_model_output([self.frame], 'forward', 'stop', distance=1, command_count=1)
                self.frame += 1
                return {'action': 1}

        for end_at, limit, expected in ((1, 3, 'environment_end'), (2, 2, 'step_limit'), (400, 400, 'stalled')):
            with self.subTest(reason=expected), tempfile.TemporaryDirectory() as path:
                class EndEnvironment(Environment):
                    def reset(self):
                        self.steps = 0
                        return super().reset()

                    def step(self, action):
                        self.steps += 1
                        self.episode_over = self.steps >= end_at or action['action'] == 0
                        return {}

                run_mock_evaluation(Dataset([episode]), path, environment=EndEnvironment, agent=ForwardAgent,
                                    step_limit=limit, save_metadata=True, pass_k=1)
                trace = json.loads((Path(path) / 'metadata/success/1.json').read_text())
                self.assertEqual(trace['termination_reason'], expected)
                last = trace['outputs'][-1]['executed_actions'][0]
                self.assertEqual(last['source'], 'forced_stop' if expected == 'stalled' else 'model')

    def test_invalid_blocks_get_zero_credit_and_old_trials_cannot_resume(self):
        episode = SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id='1', fail=False,
                                  instruction=SimpleNamespace(instruction_text='Go forward'))

        class InvalidAgent(Agent):
            def act(self, obs, info, episode_id):
                self.parse_failure = 'invalid_actions'
                self.on_model_output([0, 0], 'bad', 'stop', distance=1, command_count=4)

        with tempfile.TemporaryDirectory() as path:
            run_mock_evaluation(Dataset([episode]), path, agent=InvalidAgent, pass_k=1, save_metadata=True)
            trace = json.loads((Path(path) / 'metadata/failure/1.json').read_text())
            self.assertEqual(trace['termination_reason'], 'invalid_actions')
            self.assertEqual(trace['metrics']['spl'], 0)
            self.assertEqual(trace['outputs'][0]['ignored_command_count'], 4)
            row = next(iter(load_result_rows(path).values()))
            self.assertEqual(row.pop('cot_prompt_version'), COT_PROMPT_VERSION)
            append_result(path, row)
            with self.assertRaisesRegex(ValueError, 'new result directory'):
                run_mock_evaluation(Dataset([episode]), path, pass_k=1)

    def test_lhpr_cli_has_one_policy_and_allows_custom_served_name(self):
        for extra, name in (([], 'simplevln_lhpr'), (['--vllm-model-name', 'custom'], 'custom')):
            with patch.object(sys, 'argv', ['eval_lhpr_vln.py', *extra]), \
                    patch.object(lhpr.logging, 'basicConfig'), \
                    patch.object(lhpr, 'load_episodes', return_value=[object()]), \
                    patch.object(lhpr, 'result_directory_lock', return_value=nullcontext()), \
                    patch.object(lhpr, 'run_evaluation', return_value=0) as run:
                self.assertEqual(lhpr.main(), 0)
                args = run.call_args.args[0]
                self.assertEqual(args.vllm_model_name, name)
                self.assertFalse(hasattr(args, 'policy_format'))
        with patch.object(sys, 'argv', ['eval_lhpr_vln.py', '--policy-format', 'legacy']), \
                patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit) as error:
            lhpr.main()
        self.assertEqual(error.exception.code, 2)

    def test_lhpr_trace_aligns_stop_and_next_goal(self):
        episode = lhpr.Episode('batch_1', 'episode_1', '00800-Scene', 'spot', 'Two goals.',
                               (lhpr.Goal('sofa', '1', 1), lhpr.Goal('chair', '1', 1)))
        world = SimpleNamespace(rgb=None, move=Mock(), distance=lambda goal: (0.5, 2.0)[goal])

        class Policy:
            action_source = 'model'

            def __init__(self, *args, on_model_output, **kwargs):
                self.record_output = on_model_output

            def reset(self):
                self.frame = 0

            def act(self, obs, info, episode_id):
                self.record_output([0, self.frame], 'stop', 'stop', distance=info['distance_to_goal'],
                                   goal_index=info['goal_index'])
                self.frame += 1
                return {'action': 0}

        cpu_renderer = Mock()
        evaluator = SimpleNamespace(seed_all=lambda: None, require_cpu_renderer=cpu_renderer)
        agent = SimpleNamespace(LHPR_Agent=Mock(side_effect=Policy))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            args = SimpleNamespace(result_dir=path, hm3d_root=path, vllm_model_name='mock',
                                   vllm_base_url='http://a/v1,http://b/v1', gpu_device_id=-1, cpu=True,
                                   save_video=False, save_metadata=True, workers=1, pilot=False)
            with patch.dict(sys.modules, {'eval': evaluator, 'lhpr_agent': agent}), \
                    patch.object(lhpr, 'check_hm3d', return_value={episode.scene}), \
                    patch.object(lhpr, 'open_habitat_episode', return_value=nullcontext(world)):
                self.assertEqual(lhpr.run_evaluation(args, [episode]), 0)
            trace = json.loads((path / 'metadata/failure/batch_1/episode_1.json').read_text())
            result = json.loads((path / 'episodes/batch_1/episode_1.json').read_text())
            summary = json.loads((path / 'summary.json').read_text())
        init = agent.LHPR_Agent.call_args
        self.assertEqual(init.args, ('http://a/v1', 'mock', 25, 30))
        self.assertNotIn('policy_format', init.kwargs)
        for record in (trace, result, summary):
            self.assertEqual(record['version'], 2)
            self.assertEqual(record['target_center'], 'obb.center')
            self.assertEqual(record['model_name'], 'mock')
            self.assertEqual(record['policy_format'], 'simplevln_lhpr')
            self.assertEqual(record['inference_config'], {
                'temperature': .3, 'top_p': .95, 'max_completion_tokens': 512,
                'max_action_history': 200, 'max_history_images': 8,
            })
            self.assertEqual(record['image_config'], {
                'render_resolution': [512, 512], 'input_resolution': [369, 369],
                'resize_method': 'bicubic', 'encoding': 'png',
            })
        cpu_renderer.assert_called_once_with()
        world.move.assert_not_called()
        self.assertEqual(result['termination'], 'stop')
        self.assertEqual(trace['termination_reason'], 'model_stop')
        self.assertEqual([stage['success'] for stage in trace['stages']], [True, False])
        self.assertEqual(trace['metrics']['ISR'], .5)
        self.assertEqual(len(trace['outputs']), 2)
        for goal, (distance, decision) in enumerate(zip((0.5, 2.0), trace['outputs'])):
            self.assertEqual((decision['current_frame_index'], decision['goal_index']), (goal, goal))
            self.assertEqual(decision['executed_actions'], [
                dict(frame_index=goal + 1, action='stop', source='model', distance_to_goal_m=distance, goal_index=goal),
            ])

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses fork to share the Habitat mock')
    def test_lhpr_workers_share_unique_episodes_and_keep_their_endpoint(self):
        ctx = mp.get_context('fork')
        barrier = ctx.Barrier(4, timeout=5)
        episodes = [lhpr.Episode('batch_1', f'episode_{n}', '00800-Scene', 'spot', 'Two goals.', ())
                    for n in range(12)]
        args = SimpleNamespace(hm3d_root=Path(), workers=4, vllm_base_url='http://a/v1,http://b/v1')

        def local_worker(_args, tasks, endpoint):
            first = next(tasks)
            barrier.wait()
            for episode in chain((first,), tasks):
                yield episode, (mp.current_process().name, endpoint)

        with patch.object(lhpr.mp, 'get_context', return_value=ctx), \
                patch.object(lhpr, 'check_hm3d', return_value={'00800-Scene'}), \
                patch.object(lhpr, 'evaluate_episodes', side_effect=local_worker):
            results = list(lhpr.evaluate_pending(args, episodes))
        self.assertCountEqual([episode for episode, _ in results], episodes)
        endpoints_by_worker = {}
        for _, (worker, endpoint) in results:
            self.assertEqual(endpoints_by_worker.setdefault(worker, endpoint), endpoint)
        self.assertEqual(Counter(endpoints_by_worker.values()), {'http://a/v1': 2, 'http://b/v1': 2})

    def test_lhpr_pilot_records_are_reused_by_full_evaluation(self):
        goals = (lhpr.Goal('chair', '1', 1),) * 4
        episodes = [lhpr.Episode('batch_1', f'episode_{i}', '00800-Scene', 'spot', 'Instruction.', goals[:n])
                    for i, n in enumerate((2, 2, 3, 4))]
        seen = []

        def complete(_args, pending):
            for episode in pending:
                seen.append(episode.episode_id)
                stages = [dict(goal={'category': 'chair', 'region_id': '1', 'gt_steps': 1},
                               steps=1, start_distance=0.5, end_distance=0.5,
                               stopped=True, success=True, oracle_success=True) for _ in episode.goals]
                yield episode, dict(termination='stop', steps=len(stages), stages=stages, fallback_actions=0)

        with tempfile.TemporaryDirectory() as directory, patch.object(lhpr, 'evaluate_pending', side_effect=complete):
            path = Path(directory)
            args = SimpleNamespace(result_dir=path, vllm_model_name='mock', vllm_base_url='http://localhost/v1',
                                   pilot=True)
            self.assertEqual(lhpr.run_evaluation(args, episodes), 0)
            self.assertEqual(json.loads((path / 'summary.json').read_text())['episodes_completed'], 3)
            args.pilot = False
            self.assertEqual(lhpr.run_evaluation(args, episodes), 0)
            self.assertEqual(json.loads((path / 'summary.json').read_text())['episodes_completed'], 4)
        self.assertEqual(seen, ['episode_0', 'episode_2', 'episode_3', 'episode_1'])

    def test_lhpr_target_centers_use_matching_semantic_obbs(self):
        def obj(name, center):
            return SimpleNamespace(category=SimpleNamespace(name=lambda: name),
                                   obb=SimpleNamespace(center=center),
                                   aabb=SimpleNamespace(center=lambda: (4.5, 1.5, 2.5)))

        first, second = (8.0, 2.0, 4.0), (-6.0, 1.0, 2.0)
        regions = [
            SimpleNamespace(id='_8', objects=[obj('book', (1, 2, 3))]),
            SimpleNamespace(id='_7', objects=[obj('book', first), obj('table', (2, 3, 4)), obj('book', second)]),
        ]
        self.assertEqual(lhpr.target_centers(regions, lhpr.Goal('book', '7', 1)), [first, second])

    def test_lhpr_resume_requires_matching_version_policy_and_settings(self):
        goal = lhpr.Goal('chair', '1', 1)
        episode = lhpr.Episode('batch_1', 'episode_1', '00800-Scene', 'spot', 'Instruction.', (goal,))
        metadata = {'model_name': 'mock'}
        stage = dict(goal={'category': 'chair', 'region_id': '1', 'gt_steps': 1}, steps=1,
                     start_distance=0.5, end_distance=0.5, stopped=True, success=True, oracle_success=True)
        result = dict(termination='stop', steps=1, stages=[stage])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            row = {**lhpr.result_metadata(episode, metadata), **result, 'fallback_actions': 0}
            lhpr.save_json(path, row)
            self.assertEqual(lhpr.read_result(path, episode, metadata), row)
            for key, invalid in (
                ('version', 1), ('policy_format', 'legacy'), ('fallback_actions', 2),
                ('target_center', 'aabb.center'),
                ('inference_config', dict(row['inference_config'], temperature=0)),
                ('inference_config', dict(row['inference_config'], max_action_history=500)),
                ('image_config', dict(row['image_config'], encoding='jpeg')),
                ('image_config', dict(row['image_config'], input_resolution=[512, 512])),
            ):
                with self.subTest(key=key, invalid=invalid):
                    lhpr.save_json(path, {**row, key: invalid})
                    self.assertIsNone(lhpr.read_result(path, episode, metadata))
            for missing in ('policy_format', 'target_center', 'inference_config', 'image_config', 'fallback_actions'):
                with self.subTest(missing=missing):
                    lhpr.save_json(path, {k: v for k, v in row.items() if k != missing})
                    self.assertIsNone(lhpr.read_result(path, episode, metadata))

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses Linux fork workers')
    def test_metadata_preserves_distinct_instructions_for_a_repeated_episode_id(self):
        episodes = [SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id='1', fail=False,
                                    instruction=SimpleNamespace(instruction_text=text))
                    for text in ('Go left', 'Go right')]
        with tempfile.TemporaryDirectory() as directory:
            run_mock_evaluation(Dataset(episodes), directory, pass_k=1, save_metadata=True)
            files = Path(directory).glob('metadata/success/duplicates/*/1.json')
            instructions = {json.loads(path.read_text())['instruction'] for path in files}
        self.assertEqual(instructions, {'Go left', 'Go right'})

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses Linux fork workers')
    def test_multiprocess_results_and_resume(self):
        episodes = [SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id=str(i),
                                   instruction=SimpleNamespace(instruction_text='向前走' * 5000),
                                   fail=False) for i in range(2)]
        dataset = Dataset(episodes)
        with tempfile.TemporaryDirectory() as path:
            run_mock_evaluation(dataset, path)
            records = [json.loads(line) for line in (Path(path) / 'result.json').read_text().splitlines()]
            self.assertEqual(len(records), 5)  # 4 trials plus summary, all valid JSON
            self.assertEqual(records[-1]['pass@2'], 1)
            self.assertFalse((Path(path) / 'video').exists())
            # Simulate duplicates and a different pass-k in a reused output directory.
            append_result(path, records[0])
            append_result(path, {**records[0], 'trial_total': 1, 'trial_id': 0, 'success': 0})
            for ep in episodes:
                ep.fail = True
            run_mock_evaluation(dataset, path)
            records = [json.loads(line) for line in (Path(path) / 'result.json').read_text().splitlines()]
            self.assertEqual(len(records), 8)  # only a new summary on resume
            self.assertEqual(records[-1]['sucs_all'], 1)
            self.assertEqual(len(load_result_rows(path, pass_k=2)), 4)

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses Linux fork workers')
    def test_rxr_filters_unreachable_episodes_before_limit_and_resume(self):
        config = SimpleNamespace(
            type='R2RVLN-v1', split='val_unseen',
            data_path=str(ROOT / 'data/vln_data/eval_data/rxr/{split}/{split}_guide_en.json.gz'),
        )
        rxr_scene = 'oLBMNvg9in8'
        episodes = [
            SimpleNamespace(scene_id=f'/scenes/mp3d/{scene}/{scene}.glb', episode_id=str(index),
                            trajectory_id=trajectory_id, fail=fail,
                            instruction=SimpleNamespace(instruction_text='Go forward'))
            for index, (scene, trajectory_id, fail) in enumerate([
                (rxr_scene, '1011', True),
                (rxr_scene, '1012', False),
                ('other_scene', '1011', False),
                (rxr_scene, '1013', True),
            ])
        ]
        with tempfile.TemporaryDirectory() as path:
            append_result(path, dict(scene_id=rxr_scene, episode_id=0, episode_instruction='Go forward',
                                     trial_id=0, trial_total=2, success=0, spl=math.nan, os=0,
                                     ne=math.inf, steps=1, path_length=0))
            run_mock_evaluation(Dataset(episodes), path, dataset_config=config, max_episodes=2)
            records = [json.loads(line) for line in (Path(path) / 'result.json').read_text().splitlines()]

        self.assertTrue(math.isnan(records[0]['spl']))
        self.assertEqual(sorted((r['episode_id'], r['trial_id']) for r in records[1:-1]),
                         [(1, 0), (1, 1), (2, 0), (2, 1)])
        self.assertEqual(records[-1]['pass@2'], 1)
        self.assertEqual(records[-1]['spls_all'], .5)
        self.assertEqual(records[-1]['ones_all'], 1)

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses Linux fork workers')
    def test_fast_worker_takes_episodes_from_the_shared_queue(self):
        ctx = mp.get_context('fork')
        unblock_slow_episode = ctx.Event()
        gpu_by_episode = ctx.Array('i', [-1] * 6)
        episodes = [SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id=str(i),
                                    instruction=SimpleNamespace(instruction_text='Go forward'),
                                    fail=False) for i in range(6)]

        class UnevenEnvironment(Environment):
            def __init__(self, config, dataset):
                super().__init__(config, dataset)
                self.gpu = config.simulator.habitat_sim_v0.gpu_device_id

            def reset(self):
                index = int(self.current_episode.episode_id)
                gpu_by_episode[index] = self.gpu
                if index == 0 and not unblock_slow_episode.wait(timeout=10):
                    raise RuntimeError('The other worker did not pick up the remaining episodes')
                if index == 4:
                    unblock_slow_episode.set()
                return super().reset()

        with tempfile.TemporaryDirectory() as path:
            run_mock_evaluation(Dataset(episodes), path, environment=UnevenEnvironment,
                                split_num=2, sim_gpu_ids=[2, 0], pass_k=1)
            records = [json.loads(line) for line in (Path(path) / 'result.json').read_text().splitlines()]
        self.assertEqual(sorted(row['episode_id'] for row in records[:-1]), list(range(6)))
        self.assertEqual(set(gpu_by_episode), {0, 2})
        self.assertEqual(len(set(gpu_by_episode[1:5])), 1)
        self.assertNotEqual(gpu_by_episode[0], gpu_by_episode[1])

    @unittest.skipUnless('fork' in mp.get_all_start_methods(), 'Test uses Linux fork workers')
    def test_failed_worker_leaves_completed_trials_available_for_resume(self):
        ctx = mp.get_context('fork')
        resets = ctx.Value('i', 0)
        episode = SimpleNamespace(scene_id='/scenes/scene/a.glb', episode_id='0', fail=False,
                                  instruction=SimpleNamespace(instruction_text='Go forward'))

        class FailingEnvironment(Environment):
            def reset(self):
                resets.value += 1
                if resets.value == 2:
                    raise RuntimeError('EGL_BAD_ALLOC')
                return super().reset()

        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, '1/2 results'):
                run_mock_evaluation(Dataset([episode]), path, environment=FailingEnvironment)
            rows = load_result_rows(path, pass_k=2)
            self.assertEqual([key[3] for key in rows], [0])
            self.assertEqual(len((Path(path) / 'result.json').read_text().splitlines()), 1)
            run_mock_evaluation(Dataset([episode]), path, environment=FailingEnvironment)
            self.assertEqual(len(load_result_rows(path, pass_k=2)), 2)
        self.assertEqual(resets.value, 3)


if __name__ == '__main__':
    unittest.main()
