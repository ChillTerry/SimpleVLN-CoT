import asyncio

import httpx
import pytest

from recipe.vln_simplevln.action import parse_simplevln_action, to_atomic_chunk
from recipe.vln_simplevln.env_pool import VLNEnv
from recipe.vln_simplevln.full_episode_agent_loop import DecisionGen, run_episode
from recipe.vln_simplevln.prompt import build_simplevln_messages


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


async def decide(*args):
    return DecisionGen(action_text='forward 75, right 45')


def test_action_chunk_respects_remaining_step_budget():
    env = Environment()
    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, decide,
                                  group_uid='g', trajectory_uid='t', max_env_steps=4))
    assert env.actions == [1, 1, 1, 3]
    assert traj.metrics['env_steps'] == 4
    assert len(traj.image_buffer) == 5
    assert traj.decisions[0].atomic_chunk == env.actions


def test_cot_followups_carry_visual_history_plan_and_assessment():
    env = Environment()
    plan = '- {id: SG_01, text: Go forward}'
    assessment = '{"active_subgoal": "SG_01", "summary": "At the door."}'
    replies = iter([
        f'<plan>{plan}</plan><actions>forward 50 cm</actions>',
        f'<state>{assessment}</state><actions>turn right 15 degree</actions>',
        '<actions>stop</actions>',
    ])
    prompts = []

    async def cot_decide(instruction, _, all_frames, cot):
        messages, _, _ = build_simplevln_messages(instruction, all_frames, cot=cot)
        prompts.append(''.join(item.get('text', '<image>') for item in messages[1]['content']))
        return DecisionGen(action_text=next(replies))

    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, cot_decide, group_uid='g',
                                   trajectory_uid='t', policy_format='cot'))
    assert len(prompts) == 3
    assert prompts[0].startswith('History: <image>\nCurrent: <image>\n\nInstruction:\nGo forward')
    assert prompts[1].startswith(f'History: <image><image>\nCurrent: <image>\n\nInstruction:\n{plan}')
    assert 'Previous assessment' not in prompts[1]
    assert f'Previous assessment (revise with current evidence):\n{assessment}' in prompts[2]
    assert all('Executed actions' not in prompt for prompt in prompts)
    assert [decision.atomic_chunk for decision in traj.decisions] == [[1, 1], [3], [0]]


def test_reset_that_is_already_done_does_not_take_an_action():
    env = Environment(done=True)
    traj = asyncio.run(run_episode(env, {'episode_id': '1'}, decide,
                                  group_uid='g', trajectory_uid='t'))
    assert not traj.decisions and not env.actions


def test_reasoning_is_not_interpreted_as_a_navigation_action():
    text = '<think>stop, turn left\nfirst</think><answer>forward 25, right 15</answer>'
    assert to_atomic_chunk(parse_simplevln_action(text)) == [1, 3]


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
