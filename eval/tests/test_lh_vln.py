"""Validate LH-VLN semantics without Matterport assets or an inference server."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vln'))
import eval_lh_vln as lh


FIRST = lh.Episode('batch_1', 'episode_4', '00880-Nfvxx8J5NCo', 'spot',
                   'Find a chair in the hall and then a chair in the kitchen.',
                   (lh.Goal('chair', '2', 4), lh.Goal('chair', '7', 6)))
SECOND = lh.Episode('batch_2', FIRST.episode_id, FIRST.scene, 'stretch', FIRST.instruction, FIRST.goals)
THIRD = lh.Episode('batch_3', FIRST.episode_id, FIRST.scene, 'spot', FIRST.instruction, FIRST.goals)
FOURTH = lh.Episode('batch_4', FIRST.episode_id, FIRST.scene, 'stretch', FIRST.instruction, FIRST.goals)


class World:
    def __init__(self, distances=((2.0, 0.2, 0.6), (4.0, 1.0, 0.0))):
        self.position = 0
        self.rgb = 'frame 0'
        self.distances = distances
        self.moves = []

    def move(self, action):
        self.moves.append(action)
        self.position += 1
        return f'frame {self.position}'

    def distance(self, stage):
        return self.distances[stage][self.position]


class Policy:
    def __init__(self, actions):
        self.actions = actions
        self.history = []
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.pending = iter(self.actions)
        self.history.clear()

    def act(self, observations, info, episode_id):
        self.history.append((dict(observations), dict(info), episode_id))
        return {'action': next(self.pending)}


def simulated_worker(args, slot, channel):
    with channel:
        channel.send(None)
        while True:
            try:
                job = channel.recv()
            except EOFError:
                return
            if job is None:
                return
            episode, budget = job
            if lh.episode_key(episode) == args.crash_episode:
                os._exit(37)
            result = lh.roll_out(episode, World(), Policy([0, 0]), step_budget=budget)
            channel.send(lh.EpisodeReport(steps=result['steps'], result=result))


def write_episode_archive(path):
    task = {
        'Robot': FIRST.robot, 'Scene': FIRST.scene, 'Task instruction': FIRST.instruction,
        'Subtask list': ["Move_to('chair_2')", "Grab('chair')", "Move_to('chair_7')"],
        'gt_step': [4, 6],
    }
    with ZipFile(path, 'w') as archive:
        for batch in range(1, 9):
            rows = {'episode_0': {'lh_task': {**task, 'Scene': '00799-sN4RH7oJwsy'}}}
            if batch == 1:
                rows[FIRST.episode_id] = {'lh_task': task, 'st_task': []}
            archive.writestr(f'episode_task/batch_{batch}.json.gz', gzip.compress(json.dumps(rows).encode()))


class LHVlnTests(unittest.TestCase):
    def test_loads_unseen_move_to_stages_in_annotation_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'episode_task.zip'
            write_episode_archive(path)
            self.assertEqual(lh.load_episodes(path), [FIRST])

    def test_scene_preflight_checks_both_semantic_files_and_navmesh(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / 'val' / FIRST.scene
            scene.mkdir(parents=True)
            (root / lh.SCENE_CONFIG).write_text('{}')
            stem = FIRST.scene.split('-')[1]
            for suffix, content in (('basis.glb', b'glTF'), ('basis.navmesh', b'TESM'),
                                    ('semantic.glb', b'glTF'), ('semantic.txt', b'HM3D Semantic Annotations')):
                (scene / f'{stem}.{suffix}').write_bytes(content)
            self.assertEqual(lh.check_hm3d(root, [FIRST]), {FIRST.scene})
            (scene / f'{stem}.semantic.txt').unlink()
            with self.assertLogs(lh.LOG, level='ERROR'):
                self.assertEqual(lh.check_hm3d(root, [FIRST]), set())

    def test_same_category_in_two_regions_uses_current_stage(self):
        def obj(category, center):
            return SimpleNamespace(category=SimpleNamespace(name=lambda: category),
                                   aabb=SimpleNamespace(center=lambda: center))

        regions = [SimpleNamespace(id='_2', objects=[obj('chair', (1, 2, 3)), obj('table', (9, 9, 9))]),
                   SimpleNamespace(id='_7', objects=[obj('chair', (4, 5, 6)), obj('chair', (7, 8, 9))])]
        self.assertEqual(lh.target_centers(regions, FIRST.goals[0]), [(1, 2, 3)])
        self.assertEqual(lh.target_centers(regions, FIRST.goals[1]), [(4, 5, 6), (7, 8, 9)])

    def test_stop_preserves_pose_history_and_original_instruction(self):
        world = World()
        policy = Policy([1, 0, 1, 0])
        row = lh.roll_out(FIRST, world, policy)
        self.assertEqual(world.moves, ['move_forward', 'move_forward'])
        self.assertEqual(row['termination'], 'stop')
        self.assertEqual(row['steps'], 4)
        self.assertEqual([s['success'] for s in row['stages']], [True, True])
        self.assertEqual([s['start_distance'] for s in row['stages']], [2.0, 1.0])
        self.assertEqual([s['end_distance'] for s in row['stages']], [0.2, 0.0])
        self.assertEqual(policy.resets, 1)
        self.assertEqual([obs['rgb'] for obs, _, _ in policy.history], ['frame 0', 'frame 1', 'frame 1', 'frame 2'])
        for obs, info, episode_id in policy.history:
            self.assertEqual(obs, {'rgb': obs['rgb'], 'instruction': {'text': FIRST.instruction}})
            self.assertEqual(info, {})
            self.assertEqual(episode_id, FIRST.episode_id)

    def test_stop_at_one_meter_fails_and_still_advances(self):
        row = lh.roll_out(FIRST, World(((1.0,), (0.1,))), Policy([0, 0]))
        self.assertEqual([s['success'] for s in row['stages']], [False, True])
        self.assertEqual([s['oracle_success'] for s in row['stages']], [False, True])
        self.assertEqual([s['steps'] for s in row['stages']], [1, 1])
        self.assertEqual(lh.aggregate_metrics([row]), {
            'SR': 0, 'OSR': 0, 'SPL': 0, 'NE': 0.55, 'ISR': 0.5, 'CSR': 0.25, 'CGT': 0.3, 'TAR': 1,
        })

    def test_disconnected_navmesh_distance_scores_as_unreachable(self):
        row = lh.roll_out(FIRST, World(((float('inf'),), (0.1,))), Policy([0, 0]))
        self.assertEqual(row['stages'][0]['end_distance'], 'Infinity')
        self.assertFalse(row['stages'][0]['success'])
        metrics = lh.aggregate_metrics([row])
        self.assertEqual(metrics['NE'], 'Infinity')
        self.assertIsNone(metrics['TAR'])

    def test_budget_keeps_oracle_success_and_marks_unvisited_goals_failed(self):
        with patch.object(lh, 'STEP_BUDGET', 2):
            row = lh.roll_out(FIRST, World(((2.0, 0.2, 2.0), (4.0,))), Policy([1, 1]))
            boundary = lh.roll_out(FIRST, World(), Policy([1, 0]))
        self.assertEqual(row['termination'], 'step_budget')
        self.assertEqual(row['steps'], 2)
        self.assertEqual([s['oracle_success'] for s in row['stages']], [True, False])
        self.assertEqual([s['success'] for s in row['stages']], [False, False])
        self.assertIsNone(row['stages'][1]['end_distance'])
        self.assertEqual(lh.aggregate_metrics([row])['TAR'], 0.5)
        self.assertEqual(boundary['stages'][1]['start_distance'], boundary['stages'][1]['end_distance'])
        self.assertEqual(boundary['stages'][1]['steps'], 0)
        self.assertFalse(boundary['stages'][1]['stopped'])

    def test_resume_scopes_by_batch_and_retries_partial_results(self):
        episodes = [FIRST, SECOND]
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(result_dir=Path(directory), vllm_model_name=lh.MODEL,
                                   hm3d_root=Path(directory), gpu_device_id=0)
            ready = {FIRST.scene}
            with patch.object(lh, 'create_policy', return_value=Policy([0, 0])), \
                    patch.object(lh, 'open_habitat_episode') as open_world:
                open_world.return_value.__enter__.return_value = World()
                self.assertEqual(lh.run_evaluation(args, episodes, [FIRST], ready), 0)
                first_path = lh.result_path(args.result_dir, FIRST)
                previous = first_path.read_bytes()
                lh.result_path(args.result_dir, SECOND).parent.mkdir(parents=True)
                lh.result_path(args.result_dir, SECOND).write_text('{"stages":')
                first_path.with_suffix('.tmp').write_text(previous.decode())
                self.assertEqual(lh.run_evaluation(args, episodes, episodes, ready), 0)
                self.assertEqual(lh.run_evaluation(args, episodes, episodes, set()), 0)
            self.assertEqual(first_path.read_bytes(), previous)
            self.assertEqual([call.args[1] for call in open_world.call_args_list], episodes)
            summary = json.loads((args.result_dir / 'summary.json').read_text())
        self.assertEqual(summary['episodes_completed'], 2)
        self.assertEqual(summary['navigation_goals_in_results'], 4)
        self.assertEqual(summary['pending'], [])

    def test_scene_and_inference_errors_leave_episodes_pending(self):
        episodes = [FIRST, SECOND]
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(result_dir=Path(directory), vllm_model_name=lh.MODEL,
                                   hm3d_root=Path(directory), gpu_device_id=0)
            with patch.object(lh, 'create_policy', return_value=Policy([])), \
                    patch.object(lh, 'open_habitat_episode') as open_world, \
                    self.assertLogs(lh.LOG, level='ERROR') as logs:
                open_world.return_value.__enter__.return_value = World()
                open_world.side_effect = [RuntimeError('Scene unavailable'), open_world.return_value]
                self.assertEqual(lh.run_evaluation(args, episodes, episodes, {FIRST.scene}), 1)
            summary = json.loads((args.result_dir / 'summary.json').read_text())
            self.assertFalse(any(args.result_dir.glob('episodes/*/*.json')))
        self.assertEqual(summary['episodes_completed'], 0)
        self.assertEqual(len(summary['pending']), 2)
        self.assertIsNone(summary['metrics'])
        self.assertIn('Scene evaluation failed', logs.output[0])
        self.assertIn('Inference failed', logs.output[1])

    def test_parallel_resume_after_unexpected_worker_exit(self):
        episodes = [FIRST, SECOND, THIRD, FOURTH]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(result_dir=root, vllm_model_name=lh.MODEL, hm3d_root=root,
                                   sim_gpu_ids=[0, 2], vllm_port_start=22001, workers_per_gpu=1,
                                   benchmark_steps=None, crash_episode=lh.episode_key(THIRD))
            first_path = lh.result_path(root, FIRST)
            lh.save_json(first_path, {**lh.result_metadata(FIRST, lh.MODEL),
                                      **lh.roll_out(FIRST, World(), Policy([0, 0]))})
            partial = lh.result_path(root, SECOND)
            partial.parent.mkdir()
            partial.write_text('{"stages":')
            with patch.object(lh, 'evaluation_worker', simulated_worker), \
                    self.assertLogs(lh.LOG, level='INFO') as logs, lh.result_directory_lock(root):
                self.assertEqual(lh.run_evaluation(args, episodes, episodes, {FIRST.scene}), 1)
                pending = json.loads((root / 'summary.json').read_text())['pending']
                self.assertEqual([(ep['batch'], ep['episode_id']) for ep in pending], [lh.episode_key(THIRD)])
                saved = {ep: lh.result_path(root, ep).stat().st_mtime_ns for ep in (FIRST, SECOND, FOURTH)}
                args.crash_episode = None
                self.assertEqual(lh.run_evaluation(args, episodes, episodes, {FIRST.scene}), 0)
                self.assertEqual(saved, {ep: lh.result_path(root, ep).stat().st_mtime_ns for ep in saved})
            self.assertTrue(any('GPU 2 worker 1 (http://127.0.0.1:22002/v1)' in line and '37' in line
                                for line in logs.output))
            self.assertEqual(len(list(root.glob('episodes/*/*.json'))), 4)
            summary = json.loads((root / 'summary.json').read_text())
            self.assertEqual(summary['episodes_completed'], 4)
            self.assertEqual(summary['navigation_goals_in_results'], 8)
            self.assertEqual(summary['pending'], [])

    def test_second_evaluator_cannot_write_locked_result_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'episodes.zip'
            write_episode_archive(archive)
            with lh.result_directory_lock(root):
                process = subprocess.run([sys.executable, lh.__file__, '--episode-archive', str(archive),
                                          '--result-dir', str(root)], capture_output=True, text=True, timeout=10)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn('Another evaluator is using', process.stderr)
                self.assertFalse((root / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
