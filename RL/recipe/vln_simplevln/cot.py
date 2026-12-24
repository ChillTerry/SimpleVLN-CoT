"""The canonical SimpleVLN SFT CoT protocol.

The protocol is frozen to the exporter prompt version
``simplevln_subgoals_summary_v3``. RL rollout and CE evaluation both use this
module so their prompt text, state memory and action expansion stay identical.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import yaml

from recipe.vln_simplevln.action import AtomicAction, executed_text, queue_cot_actions

COT_PROMPT_VERSION = "simplevln_subgoals_summary_v3"

# Qwen expects these tokens to have corresponding media inputs.
MEDIA_TOKENS = ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>")

PLAN_REQUIREMENT = (
    "Return <plan> as an ordered YAML list of {id, text} entries with IDs SG_01, SG_02, ... "
    "and exact instruction excerpts, followed by <actions>."
)
STATE_REQUIREMENT = (
    "When a new assessment is needed, put <state> before <actions>. Use a JSON object with "
    "exactly four keys named completed_subgoals (list of evidence-supported SG IDs), "
    "active_subgoal (one unfinished SG ID), decision (execute, recover, or stop), and "
    "summary (brief English evidence, unresolved requirements, and the next visual check). "
    "If the commands end in stop, use decision stop."
)
ACTION_REQUIREMENT = (
    "In <actions>, give comma-separated commands. Use forward N cm (positive multiples of 25), "
    "turn left N degree or turn right N degree (positive multiples of 15), or stop (last if used). "
    "Return only the requested blocks with closing tags."
)


def _tagged_text(response: str, tag: str) -> str | None:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", response, re.DOTALL)
    return match.group(1) if match else None


def _canonical_plan(plan: str) -> str | None:
    """Render a model plan with the same YAML style as the SFT exporter."""
    try:
        # Treat every excerpt as text, including YAML scalars like "on" and dates.
        entries = yaml.load(plan, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, ValueError, RecursionError):
        return None
    if not isinstance(entries, list) or not entries:
        return None
    canonical = []
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {"id", "text"}
                or not isinstance(entry["id"], str) or not re.fullmatch(r"SG_\d{2,}", entry["id"])
                or not isinstance(entry["text"], str) or not entry["text"].strip()):
            return None
        canonical.append({"id": entry["id"], "text": entry["text"]})
    return yaml.safe_dump(canonical, sort_keys=False, allow_unicode=True).rstrip()


@dataclass
class CoTState:
    """State and prompt memory for one SFT-protocol trajectory."""

    plan: str | None = None
    assessment: str | None = None
    summary: str | None = None
    executed: list[str] = field(default_factory=list)

    def prompt(self, instruction: str) -> str:
        if self.plan is None:
            parts = [
                f"\n\nInstruction:\n{instruction}",
                PLAN_REQUIREMENT,
            ]
        else:
            parts = [f"\n\nInstruction:\n{self.plan}"]
            if self.executed:
                parts.append("Executed actions:\n" + "\n".join(self.executed))
            if self.summary is not None:
                parts.append("Previous assessment (revise with current evidence):\n" + self.summary)
            parts.append(STATE_REQUIREMENT)
        parts.append(ACTION_REQUIREMENT)
        return "\n\n".join(parts)

    def read_response(self, response: str) -> tuple[list[str], list[AtomicAction], str | None]:
        """Parse one decision for both inference backends before changing trajectory memory."""
        response = re.sub(r"<think>.*?</think>", "", response or "", flags=re.DOTALL).strip()
        actions = _tagged_text(response, "actions")
        if actions is None:
            return [], [], "missing_actions"
        commands = [part.strip() for part in actions.split(",")] if actions.strip() else []
        plan = self.plan
        if plan is None:
            raw_plan = _tagged_text(response, "plan")
            if raw_plan is None:
                return commands, [], "missing_plan"
            plan = _canonical_plan(raw_plan)
            if plan is None:
                return commands, [], "invalid_plan"
        try:
            steps = queue_cot_actions(commands)
        except ValueError:
            return commands, [], "invalid_actions"

        self.plan = plan
        # The reward tracker uses the full state. Only summary enters the next request.
        assessment = _tagged_text(response, "state")
        if assessment is not None:
            self.assessment = assessment
            try:
                state = json.loads(assessment)
            except (ValueError, RecursionError):
                state = None
            summary = state.get("summary") if isinstance(state, dict) else None
            if isinstance(summary, str) and summary.strip():
                self.summary = summary
        return commands, steps, None

    def record_actions(self, executed: list[AtomicAction]) -> None:
        if executed:
            self.executed.append(executed_text(executed))
