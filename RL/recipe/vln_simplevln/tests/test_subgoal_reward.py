import asyncio
import gzip
import json
import queue
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from recipe.vln_simplevln.env_server import worker
from recipe.vln_simplevln.full_episode_agent_loop import DecisionGen, run_episode
from recipe.vln_simplevln.reward import compute_trajectory_reward
from recipe.vln_simplevln.subgoals import SubgoalSwitches, subgoal_endpoints


def plan(*parts):
    return yaml.safe_dump([{'id': f'SG_{i:02d}', 'text': text} for i, text in enumerate(parts, 1)])


def state(i):
    return json.dumps({'active_subgoal': f'SG_{i:02d}', 'completed_subgoals': [],
                       'decision': 'execute', 'summary': 'At the doorway.'})


def test_align_exited_boundaries_despite_merges_splits_and_paraphrases():
    instruction = 'Exit. Cross the hall. Reach the stairs. Stop.'
    gt = ['Exit.', 'Cross the hall. Reach the stairs.', 'Stop.']
    paths = [[[1, 0, 0]], [[2, 0, 0]], [[3, 0, 0]]]
    targets = subgoal_endpoints(instruction, gt, paths)
    assert len(targets) == 2
    merged = SubgoalSwitches(instruction, plan('EXIT, cross the hall, reach the stairs', 'Finish here'))
    assert merged.update(state(1)) is None
    assert targets[str(merged.update(state(2)))] == paths[1][-1]
    split = SubgoalSwitches(instruction, plan('Leave this place', 'Cross the hall', 'Reach the stairs', 'Stop'))
    assert split.update(state(1)) is None
    assert split.update(state(2)) is None
    assert str(split.update(state(3))) not in targets
    assert targets[str(split.update(state(4)))] == paths[1][-1]


def test_repeated_phrase_needs_unique_ordered_match():
    instruction = 'Turn left. Turn left. Stop.'
    ambiguous = SubgoalSwitches(instruction, plan('Turn left', 'Stop'))
    ambiguous.update(state(1))
    assert ambiguous.update(state(2)) is None
    ordered = SubgoalSwitches(instruction, plan('Turn left', 'Turn left', 'Stop'))
    ordered.update(state(1))
    assert ordered.update(state(2)) == len('turnleft')
    assert ordered.update(state(3)) == len('turnleftturnleft')


def test_out_of_order_excerpt_does_not_hide_later_boundaries():
    parts = ['Exit', 'Cross the hall', 'Pass the sofa', 'Go upstairs', 'Stop']
    switches = SubgoalSwitches('. '.join(parts), plan(parts[0], 'Stop', *parts[1:]))
    assert switches.update(state(1)) is None
    assert switches.update(state(2)) == len('exit')
    assert switches.update(state(3)) is None
    assert switches.update(state(4)) == len('exitcrossthehall')


def test_plan_scalars_are_read_as_instruction_text():
    generated = '- id: SG_01\n  text: !!bool maybe\n- id: SG_02\n  text: Go\n- id: SG_03\n  text: Stop'
    switches = SubgoalSwitches('Go. Stop.', generated)
    assert switches.update(state(2)) is None
    assert switches.update(state(3)) == len('go')


@pytest.mark.parametrize(('distance', 'expected_hits'), [(1.49, 1), (1.5, 0)])
def test_worker_checks_before_motion_and_resets_credit(tmp_path, monkeypatch, distance, expected_hits):
    episode = {'episode_id': '1', 'scene_id': 'scene.glb', 'instruction': {'instruction_text': 'Go. Stop.'}}
    parquet = tmp_path / 'segmented.parquet'
    pq.write_table(pa.Table.from_pylist([{'episode': json.dumps(episode), 'sub_instructions': ['Go.', 'Stop.'],
                                         'sub_paths': [[[1, 0, 0]], [[2, 0, 0]]]}]), parquet)
    with gzip.open(worker.materialize_dataset_json(str(parquet), str(tmp_path)), 'rt') as stream:
        ep = SimpleNamespace(**json.load(stream)['episodes'][0])
    position = [distance, 0, 0]
    obs = {'rgb': np.zeros((2, 2, 3), dtype=np.uint8), 'instruction': {'text': 'Go. Stop.'}}
    def step(action):
        position[0] = 0.0
        return obs
    def geodesic(start, target):
        assert target == [1, 0, 0]
        return start[0]
    env = SimpleNamespace(reset=lambda: obs, step=step, close=lambda: None, get_metrics=dict, episode_over=False,
                          sim=SimpleNamespace(get_agent_state=lambda: SimpleNamespace(position=position),
                                              geodesic_distance=geodesic))
    monkeypatch.setattr(worker, '_load_env', lambda _: (env, {'scene::1': [ep]}, {'1': [ep]}))
    commands, replies = queue.Queue(), queue.Queue()
    reset = {'op': 'reset', 'episode_id': '1'}
    switch = {'op': 'step', 'actions': [1], 'exited_subgoal_end': len('go')}
    for cmd in (reset, switch, switch, switch, reset, {'op': 'close'}):
        commands.put(cmd)
    worker.worker_loop(0, '', commands, replies)
    assert replies.get()['ok']  # Worker ready.
    assert replies.get()['metrics']['subgoal_hits'] == 0  # Initial reset.
    checked = [replies.get()['metrics'] for _ in range(4)]
    assert [m['subgoal_hits'] for m in checked] == [expected_hits, 1, 1, 0]
    assert all(m['subgoal_count'] == 1 for m in checked)
    assert compute_trajectory_reward(checked[0]) == 0.25 * expected_hits
    assert compute_trajectory_reward({'success': 1, 'subgoal_count': 0}) == 1


def test_rollout_sends_one_event_on_first_atomic_action_of_switch():
    class Env:
        done = False
        instruction = 'Go. Stop.'
        async def reset(self, extra):
            return 'frame'
        async def step(self, actions, *, exited_subgoal_end=None):
            events.append(exited_subgoal_end)
            return {'done': actions == [0], 'executed_actions': actions}
        def current_jpeg_b64(self):
            return 'frame'
        def metrics(self):
            return {'subgoal_count': 1, 'subgoal_hits': int(2 in events), 'success': 0.}

    events = []
    parts = iter([f'<plan>{plan("Go", "Stop")}</plan>', f'<state>{state(1)}</state>', '',
                  '<state>bad json</state>', f'<state>{state(99)}</state>', f'<state>{state(1)}</state>',
                  f'<state>{state(2)}</state>', ''])
    async def decide(*args):
        prefix = next(parts)
        command = 'stop' if len(events) >= 14 else 'forward 50 cm'
        return DecisionGen(action_text=f'{prefix}<actions>{command}</actions>')
    traj = asyncio.run(run_episode(Env(), {'episode_id': 1}, decide, group_uid='g', trajectory_uid='a',
                                   policy_format='cot'))
    assert events == [None] * 12 + [2, None, None]
    assert traj.reward == .25
