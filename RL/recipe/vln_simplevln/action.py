"""Expand the SimpleVLN SFT command vocabulary into Habitat actions."""

from itertools import groupby
from random import randint
from typing import NamedTuple

FORWARD_DISTANCE = 25  # cm
TURN_ANGLE = 15        # degrees
MAX_COMMANDS_PER_REPLY = 3
MAX_COMMANDS_PER_DECISION = 2  # A final third STOP is also executed.
MAX_REPEAT = 3


class AtomicAction(NamedTuple):
    action_id: int
    fallback: bool
    command_index: int


def command_text(action_id: int, repeats: int) -> str:
    if action_id == 0:
        return "stop"
    if action_id == 1:
        return f"forward {repeats * FORWARD_DISTANCE} cm"
    direction = "left" if action_id == 2 else "right"
    return f"turn {direction} {repeats * TURN_ANGLE} degree"


# Use the same spelling for parsing model output and replaying the executed prefix.
_COMMANDS = {
    command_text(action, repeats): (action, repeats)
    for action in (1, 2, 3)
    for repeats in range(1, MAX_REPEAT + 1)
}
_COMMANDS["stop"] = (0, 1)


def queue_cot_actions(commands: list[str]) -> list[AtomicAction]:
    """Validate the SFT reply, then expand the first two commands and an optional third STOP."""
    if not 1 <= len(commands) <= MAX_COMMANDS_PER_REPLY or not all(commands):
        raise ValueError("Expected one to three nonempty commands")
    if "stop" in commands[:-1]:
        raise ValueError("stop must be the final command")

    queue = []
    for index, command in enumerate(commands):
        if index >= MAX_COMMANDS_PER_DECISION and command != "stop":
            break
        if command not in _COMMANDS:
            queue.append(AtomicAction(randint(1, 3), True, index))
            continue
        action, repeats = _COMMANDS[command]
        queue.extend([AtomicAction(action, False, index)] * repeats)
    return queue


def executed_text(steps: list[AtomicAction]) -> str:
    """Keep adjacent commands distinct, even when their atomic actions are identical."""
    return ", ".join(command_text(step.action_id, sum(1 for _ in group))
                     for step, group in groupby(steps))
