"""The CoT protocol from the VLN evaluator in fab899d."""

import math
import re
from dataclasses import dataclass, field
from itertools import groupby
from random import randint

from recipe.vln_simplevln.action import ACTIONS_PER_TURN, FORWARD_DISTANCE, TURN_ANGLE, extract_result, to_atomic_chunk

POLICY_FORMATS = ("legacy", "cot")
# Qwen expects these tokens to have corresponding media inputs.
MEDIA_TOKENS = ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>")


def _action_text(action_id: int, repeats: int) -> str:
    if action_id == 0:
        return "stop"
    if action_id == 1:
        return f"forward {repeats * FORWARD_DISTANCE} cm"
    direction = "left" if action_id == 2 else "right"
    return f"turn {direction} {repeats * TURN_ANGLE} degree"


def _tagged_text(response: str, tag: str) -> str | None:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", response, re.DOTALL)
    return match.group(1) if match else None


@dataclass
class CoTState:
    """Text and acknowledged action history belonging to a single trajectory."""

    plan: str | None = None
    assessment: str | None = None
    executed_action_chunks: list[list[tuple[int, int]]] = field(default_factory=list)

    def prompt(self, instruction: str) -> str:
        if self.plan is None:
            parts = [
                f"\n\nInstruction:\n{instruction}",
                "Return <plan> as an ordered YAML list of {id, text} entries with IDs SG_01, SG_02, "
                "... and exact instruction excerpts, followed by <actions>.",
            ]
        else:
            history = [
                ", ".join(_action_text(action_id, len(list(steps)))
                          for (_, action_id), steps in groupby(chunk))
                for chunk in self.executed_action_chunks
            ]
            parts = [f"\n\nInstruction:\n{self.plan}", "Executed actions:\n" + "\n".join(history)]
            if self.assessment is not None:
                parts.append("Previous assessment (revise with current evidence):\n" + self.assessment)
            parts.append(
                "When a new assessment is needed, put <state> before <actions>. Use a JSON object with "
                "exactly four keys named completed_subgoals (list of evidence-supported SG IDs), "
                "active_subgoal (one unfinished SG ID), decision (execute, recover, or stop), and summary "
                "(brief English evidence, unresolved requirements, and the next visual check). "
                "If the commands end in stop, use decision stop."
            )
        parts.append(
            f"In <actions>, give comma-separated commands. Use forward N cm (positive multiples of "
            f"{FORWARD_DISTANCE}), turn left N degree or turn right N degree (positive multiples of "
            f"{TURN_ANGLE}), or stop (last if used). Return only the requested blocks with closing tags."
        )
        return "\n\n".join(parts)

    def read_response(self, response: str) -> tuple[str, str | None]:
        """Return the raw actions block and any missing required tag."""
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
        actions = _tagged_text(response, "actions")
        if actions is None:
            return "", "missing_actions"
        if self.plan is None:
            plan = _tagged_text(response, "plan")
            if plan is None:
                return "", "missing_plan"
            self.plan = plan
        assessment = _tagged_text(response, "state")
        if assessment is not None:
            self.assessment = assessment
        return actions, None


def queue_cot_actions(actions: str) -> tuple[list, list[tuple[int, int, bool]]]:
    """Expand the first two commands while retaining their indices and any fallback."""
    parsed = [extract_result(command) for command in actions.split(", ")[:ACTIONS_PER_TURN]]
    queue = []
    for index, command in enumerate(parsed):
        if command[1] is not None and not math.isfinite(command[1]):
            command = parsed[index] = (None, None)
        queue.extend((index, action_id, False) for action_id in to_atomic_chunk([command]))
        if command[0] is None or not queue:
            queue.append((index, randint(1, 3), True))
    return parsed, queue
