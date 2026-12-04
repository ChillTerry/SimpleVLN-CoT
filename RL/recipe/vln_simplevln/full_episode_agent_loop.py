"""VLN full-episode rollout.

run_episode() drives one Habitat trajectory to done/cap and records every
SimpleVLN decision as a DecisionRecord. The only backend-specific piece is decide():

  Standalone legacy inference (rollout_smoke):
    b64_buffer -> build_simplevln_messages_b64 -> vLLM OpenAI API -> action_text
    decide returns DecisionGen(action_text=...) only (no token ids).

  verl training (VLNFullEpisodeAgentLoop):
    b64_buffer -> apply_chat_template -> server_manager.generate
    decide returns DecisionGen with prompt_ids / response_ids / response_mask / images
    for training. The training backend also supports CoT.
"""
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from recipe.vln_simplevln.action import parse_simplevln_action, to_atomic_chunk
from recipe.vln_simplevln.cot import POLICY_FORMATS, CoTState, queue_cot_actions
from recipe.vln_simplevln.reward import compute_trajectory_reward
from recipe.vln_simplevln.subgoals import SubgoalSwitches

MAX_ACTION_HISTORY = 200  # frame buffer cap (matches eval --max-action-history 200)
_FALLBACK_CHUNK = [1]     # Use one forward step when no valid action was produced.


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
    parsed_actions: list
    atomic_chunk: list[int]
    env_step_before: int
    env_step_after: int
    is_stop_action: bool
    gen: DecisionGen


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
    policy_format: str = "legacy",
) -> TrajectoryRecord:
    """Drive one full episode. env must NOT be reset yet; this function resets it.

    decide(instruction, b64_buffer, all_frames) -> DecisionGen
      b64_buffer: list of JPEG base64 strings, [-1] = current frame.
      b64_buffer is accumulated across turns (capped at MAX_ACTION_HISTORY).
      In CoT mode decide also receives the trajectory's CoTState as its fourth argument.
    """
    if policy_format not in POLICY_FORMATS:
        raise ValueError(f"Unknown VLN policy format: {policy_format!r}")
    cot = CoTState() if policy_format == "cot" else None
    b64 = await env.reset(extra_info)
    has_subgoals = cot is not None and env.metrics().get("subgoal_count", 0) > 0
    switches = None
    all_frames: list[str] = [b64]
    history_window: list[str] = [b64]
    decisions: list[DecisionRecord] = []
    env_steps = 0
    done = env.done
    format_error = None
    fallback_actions = 0

    while not done and len(decisions) < max_decisions and env_steps < max_env_steps:
        step_before = env_steps
        remaining_steps = max_env_steps - env_steps
        executed_actions = []
        exited_end = None
        if cot is None:
            gen = await decide(env.instruction, history_window, all_frames)
            parsed = parse_simplevln_action(gen.action_text)
            chunk = (to_atomic_chunk(parsed) or _FALLBACK_CHUNK)[:remaining_steps]
            queued = [(None, atomic, False) for atomic in chunk]
        else:
            gen = await decide(env.instruction, history_window, all_frames, cot)
            previous_assessment = cot.assessment
            actions, format_error = cot.read_response(gen.action_text)
            if has_subgoals and not format_error and cot.assessment != previous_assessment:
                if switches is None:
                    switches = SubgoalSwitches(env.instruction, cot.plan)
                exited_end = switches.update(cot.assessment)
            parsed, queued = ([], []) if format_error else queue_cot_actions(actions)
            queued = queued[:remaining_steps]

        for command_index, atomic, fallback in queued:
            if exited_end is None:
                resp = await env.step([atomic])
            else:
                resp = await env.step([atomic], exited_subgoal_end=exited_end)
                exited_end = None
            if cot is not None:
                if resp["executed_actions"] != [atomic]:
                    raise RuntimeError(f"Habitat did not acknowledge action {atomic}")
                fallback_actions += fallback
                executed_actions.append((command_index, atomic))
            frame = env.current_jpeg_b64()
            all_frames.append(frame)
            history_window.append(frame)
            if len(history_window) > MAX_ACTION_HISTORY:
                history_window = history_window[1:]
            env_steps += 1
            done = resp["done"]
            if done:
                break

        if cot is not None:
            chunk = [action for _, action in executed_actions]
            if executed_actions:
                cot.executed_action_chunks.append(executed_actions)
        decisions.append(DecisionRecord(
            turn_id=len(decisions), action_text=gen.action_text,
            parsed_actions=parsed, atomic_chunk=chunk,
            env_step_before=step_before, env_step_after=env_steps,
            is_stop_action=(0 in chunk), gen=gen,
        ))
        if format_error:
            break

    metrics = dict(env.metrics())
    if cot is not None:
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
