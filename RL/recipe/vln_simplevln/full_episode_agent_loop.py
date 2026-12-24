"""Run one Habitat trajectory using the SFT protocol with either vLLM backend."""

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from recipe.vln_simplevln.cot import CoTState
from recipe.vln_simplevln.reward import compute_trajectory_reward
from recipe.vln_simplevln.subgoals import SubgoalSwitches


@dataclass
class DecisionGen:
    """What a backend returns for one LLM call. Training fields are optional for standalone inference."""
    action_text: str
    prompt_ids: Optional[list[int]] = None
    response_ids: Optional[list[int]] = None
    response_logprobs: Optional[list[float]] = None
    response_mask: Optional[list[int]] = None
    images: Optional[list[Any]] = None           # PIL images (rollout inference only)
    mm_processor_kwargs: Optional[dict] = None
    image_indices: Optional[list[int]] = None    # indices into episode b64_buffer
    raw_prompt: Optional[str] = None             # pre-tokenization prompt string
    position_ids: Optional[list[list[int]]] = None  # full prompt+response, axes x sequence


@dataclass
class DecisionRecord:
    turn_id: int
    action_text: str
    parsed_actions: list[str]
    atomic_chunk: list[int]
    env_step_before: int
    env_step_after: int
    is_stop_action: bool
    gen: DecisionGen
    command_indices: list[int]


@dataclass
class TrajectoryRecord:
    group_uid: str
    trajectory_uid: str
    scene_id: str
    episode_id: str
    instruction: str
    reward: float
    metrics: dict
    decisions: list[DecisionRecord] = field(default_factory=list)
    image_buffer: list[str] = field(default_factory=list)


async def run_episode(
    env,
    extra_info: dict,
    decide: Callable[..., Awaitable[DecisionGen]],
    *,
    group_uid: str,
    trajectory_uid: str,
    max_decisions: int = 64,
    max_env_steps: int = 200,
    progress_coef: float = 0.0,
) -> TrajectoryRecord:
    """Call decide(instruction, all_frames, cot) once per command chunk."""
    cot = CoTState()
    b64 = await env.reset(extra_info)
    has_subgoals = env.metrics().get("subgoal_count", 0) > 0
    switches = None
    all_frames: list[str] = [b64]
    decisions: list[DecisionRecord] = []
    env_steps = 0
    done = env.done
    format_error = None
    fallback_actions = 0

    while not done and len(decisions) < max_decisions and env_steps < max_env_steps:
        step_before = env_steps
        remaining_steps = max_env_steps - env_steps
        exited_end = None
        gen = await decide(env.instruction, all_frames, cot)
        previous_assessment = cot.assessment
        parsed, queued, format_error = cot.read_response(gen.action_text)
        if has_subgoals and not format_error and cot.assessment != previous_assessment:
            if switches is None:
                switches = SubgoalSwitches(env.instruction, cot.plan)
            exited_end = switches.update(cot.assessment)

        executed = []
        for step in queued[:remaining_steps]:
            atomic = step.action_id
            if exited_end is None:
                resp = await env.step([atomic])
            else:
                resp = await env.step([atomic], exited_subgoal_end=exited_end)
                exited_end = None
            if resp["executed_actions"] != [atomic]:
                raise RuntimeError(f"Habitat did not acknowledge action {atomic}")
            executed.append(step)
            fallback_actions += step.fallback
            all_frames.append(env.current_jpeg_b64())
            env_steps += 1
            done = resp["done"]
            if done:
                break

        cot.record_actions(executed)
        chunk = [step.action_id for step in executed]
        decisions.append(DecisionRecord(
            turn_id=len(decisions), action_text=gen.action_text,
            parsed_actions=parsed, atomic_chunk=chunk,
            env_step_before=step_before, env_step_after=env_steps,
            is_stop_action=(0 in chunk), gen=gen,
            command_indices=[step.command_index for step in executed],
        ))
        if format_error:
            break

    metrics = dict(env.metrics())
    metrics["cot_format_error"] = format_error
    metrics["cot_fallback_actions"] = fallback_actions
    if format_error:
        metrics.update(success=0.0, spl=0.0)
    metrics["num_decisions"] = len(decisions)
    metrics["env_steps"] = env_steps
    return TrajectoryRecord(
        group_uid=group_uid, trajectory_uid=trajectory_uid,
        scene_id=str(extra_info.get("scene_id", "")),
        episode_id=str(extra_info["episode_id"]),
        instruction=env.instruction,
        reward=0.0 if format_error else compute_trajectory_reward(metrics, progress_coef=progress_coef),
        metrics=metrics,
        decisions=decisions,
        image_buffer=all_frames,
    )
