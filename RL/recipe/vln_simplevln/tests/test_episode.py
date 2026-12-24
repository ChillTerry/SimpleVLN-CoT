import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from recipe.vln_simplevln.cot import COT_PROMPT_VERSION, CoTState
from recipe.vln_simplevln.env_pool import VLNEnv
from recipe.vln_simplevln.full_episode_agent_loop import DecisionGen, run_episode
from recipe.vln_simplevln.prompt import build_simplevln_messages
from recipe.vln_simplevln.rollout_smoke import make_decide


class Environment:
    instruction = 'Go forward'

    def __init__(self, done=False):
        self.done = done
        self.actions = []

    async def reset(self, extra):
        return 'frame0'

    async def step(self, actions):
        self.actions.extend(actions)
        self.done = self.done or 0 in actions
        return {'done': self.done, 'executed_actions': actions}

    def current_jpeg_b64(self):
        return f'frame{len(self.actions)}'

    def metrics(self):
        return {'success': 0.0}


PLAN = '<plan>- {id: SG_01, text: Go forward}</plan>'


@pytest.mark.parametrize('commands,expected', [
    ('stop', [0]),
    ('turn left 30 degree, stop', [2, 2, 0]),
    ('forward 75 cm, forward 50 cm, stop', [1, 1, 1, 1, 1, 0]),
    ('forward 75 cm, forward 50 cm, forward 25 cm', [1, 1, 1, 1, 1]),
])
def test_command_limit_applies_before_atomic_expansion(commands, expected):
    cot = CoTState()
    parsed, queued, error = cot.read_response(f'{PLAN}<actions>{commands}</actions>')
    assert error is None
    assert parsed == commands.split(', ')
    assert [step.action_id for step in queued] == expected
    cot.record_actions(queued)
    assert cot.executed == [commands if expected[-1] == 0 else 'forward 75 cm, forward 50 cm']


def test_action_chunk_respects_remaining_step_budget():
    env = Environment()
    states = []

    async def decide(instruction, frames, cot):
        states.append(cot)
        return DecisionGen(action_text=PLAN + '<actions>forward 75 cm, turn right 45 degree, stop</actions>')

    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, decide,
                                  group_uid='g', trajectory_uid='t', max_env_steps=4))
    assert env.actions == [1, 1, 1, 3]
    assert traj.metrics['env_steps'] == 4
    assert len(traj.image_buffer) == 5
    assert traj.decisions[0].atomic_chunk == env.actions
    assert traj.decisions[0].command_indices == [0, 0, 0, 1]
    assert states[0].executed == ['forward 75 cm, turn right 15 degree']


def test_rollout_replays_sft_prompts_with_only_executed_commands():
    fixture = Path(__file__).resolve().parents[4] / 'eval/tests/fixtures/simplevln_subgoals_summary_v3.json'
    reference = json.loads(fixture.read_text())
    assert reference['prompt_version'] == COT_PROMPT_VERSION
    env = Environment()
    env.instruction = reference['instruction']
    replies = iter(reference['decisions'])

    async def decide(instruction, frames, cot):
        turn = next(replies)
        messages, images, indices = build_simplevln_messages(instruction, frames, cot=cot)
        assert indices == turn['frames']
        assert images == [f'frame{i}' for i in indices]
        assert messages[0]['content'][0]['text'] == reference['system']
        assert ''.join(item.get('text', '<image>') for item in messages[1]['content']) == turn['user']
        return DecisionGen(action_text=turn['assistant'])

    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, decide, group_uid='g', trajectory_uid='t'))
    assert [d.atomic_chunk for d in traj.decisions] == [turn['actions'] for turn in reference['decisions']]
    assert [d.command_indices for d in traj.decisions] == [turn['command_indices'] for turn in reference['decisions']]
    assert [len(d.parsed_actions) - len(set(d.command_indices)) for d in traj.decisions] == [1, 1, 0, 0]
    assert [d.is_stop_action for d in traj.decisions] == [False, False, False, True]
    assert traj.metrics['cot_format_error'] is None
    assert traj.metrics['cot_fallback_actions'] == 0


def test_smoke_rollout_uses_the_same_memory_and_disregards_reasoning_tags():
    def transport(request):
        body = json.loads(request.content)
        text = ''.join(item.get('text', '<image>') for item in body['messages'][1]['content'])
        if 'Return <plan>' in text:
            reply = '<think><actions>stop</actions></think>' + PLAN + '<actions>forward 25 cm</actions>'
        else:
            assert 'Instruction:\n- id: SG_01\n  text: Go forward\n\nExecuted actions:\nforward 25 cm' in text
            reply = '<actions>stop</actions>'
        return httpx.Response(200, json={'choices': [{'message': {'content': reply}}]})

    async def check():
        async with httpx.AsyncClient(base_url='http://test', transport=httpx.MockTransport(transport)) as client:
            return await run_episode(Environment(), {'episode_id': '1'}, make_decide(client, 'model', .3, .95, 1024),
                                     group_uid='g', trajectory_uid='t')

    traj = asyncio.run(check())
    assert [d.atomic_chunk for d in traj.decisions] == [[1], [0]]
    assert [d.gen.image_indices for d in traj.decisions] == [[0, 0], [0, 1]]


@pytest.mark.parametrize('actions', ['', 'forward 25 cm, , stop', 'stop, forward 25 cm', 'stop, stop',
                                     'stop, forward 25 cm, stop', 'forward 25 cm, forward 25 cm, forward 25 cm, stop'])
def test_invalid_chunk_does_not_execute_a_prefix(actions):
    async def decide(*args):
        return DecisionGen(action_text=f'{PLAN}<actions>{actions}</actions>')

    env = Environment()
    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, decide, group_uid='g', trajectory_uid='t'))
    assert not env.actions
    assert traj.reward == 0
    assert traj.metrics['cot_format_error'] == 'invalid_actions'


def test_retain_last_usable_summary_and_record_fallback():
    cot = CoTState()
    cot.read_response(PLAN + '<actions>forward 25 cm</actions>')
    cot.read_response('<state>{"summary": "At the door."}</state><actions>forward 25 cm</actions>')
    for text in ('Not JSON', '{}', '{"summary": " "}', '{"summary": null}'):
        cot.read_response(f'<state>{text}</state><actions>forward 25 cm</actions>')
        assert cot.summary == 'At the door.'
    replies = iter([PLAN + '<actions>forward 25 cm, bad, forward 36 cm</actions>', '<actions>stop</actions>'])

    async def decide(instruction, frames, state):
        if len(frames) > 1:
            assert state.executed == ['forward 25 cm, turn right 15 degree']
        return DecisionGen(action_text=next(replies))

    with patch('recipe.vln_simplevln.action.randint', return_value=3) as fallback:
        traj = asyncio.run(run_episode(Environment(), {'episode_id': '1'}, decide, group_uid='g', trajectory_uid='t'))
    fallback.assert_called_once_with(1, 3)
    assert traj.metrics['cot_fallback_actions'] == 1
    assert traj.decisions[0].command_indices == [0, 1]


def test_reset_that_is_already_done_does_not_take_an_action():
    env = Environment(done=True)
    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, None, group_uid='g', trajectory_uid='t'))
    assert not traj.decisions and not env.actions


def test_lost_step_response_is_not_retried():
    async def check():
        calls = []

        def transport(request):
            calls.append(request)
            raise httpx.ReadTimeout('reply lost after action', request=request)

        env = VLNEnv('http://env.example')
        await env._client.aclose()
        env._client = httpx.AsyncClient(base_url='http://env.example', transport=httpx.MockTransport(transport))
        env.session_id = 's'
        try:
            with pytest.raises(httpx.ReadTimeout):
                await env.step([1])
            assert len(calls) == 1
        finally:
            await env._client.aclose()

    asyncio.run(check())
