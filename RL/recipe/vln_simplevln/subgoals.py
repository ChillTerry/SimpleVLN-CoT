"""Match model and GT subgoals by the end of their excerpt in the instruction."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from itertools import accumulate

import yaml


def _words(text: str) -> list[str]:
    # Same normalization as the SFT exporter's instruction spans.
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("‘", "'")
    return re.findall(r"\w+(?:'\w+)*", text)


def subgoal_endpoints(instruction: str, sub_instructions: list | None, sub_paths: list | None) -> dict[str, list]:
    """Map canonical end offsets to intermediate positions for this Habitat episode."""
    if sub_instructions is None and sub_paths is None:
        return {}
    if (not isinstance(sub_instructions, list) or not isinstance(sub_paths, list)
            or len(sub_instructions) != len(sub_paths)):
        raise ValueError("sub_instructions and sub_paths must be corresponding lists")
    if not sub_instructions:
        return {}
    pieces = ["".join(_words(text)) for text in sub_instructions]
    if not all(pieces) or "".join(pieces) != "".join(_words(instruction)):
        raise ValueError("GT sub-instructions do not reconstruct the episode instruction")
    endpoints = {}
    for i, end in enumerate(accumulate(map(len, pieces[:-1]))):
        path = sub_paths[i]
        if not path:
            continue
        point = path[-1]
        if len(point) != 3 or not all(math.isfinite(x) for x in point):
            raise ValueError("Invalid subgoal endpoint")
        endpoints[str(end)] = point  # Habitat loads episode.info from JSON.
    return endpoints


def _model_end_offsets(instruction: str, plan: str) -> dict[str, int | None]:
    try:
        # IDs and excerpts are strings, including YAML scalars such as "on".
        entries = yaml.load(plan, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, ValueError, RecursionError):
        return {}
    if not isinstance(entries, list):
        return {}

    words = _words(instruction)
    full = "".join(words)
    boundaries = list(accumulate(map(len, words), initial=0))
    word_ends = set(boundaries)
    candidates = {}
    duplicates = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sg_id = entry.get("id")
        if not isinstance(sg_id, str) or not re.fullmatch(r"SG_\d{2,}", sg_id):
            continue
        if sg_id in candidates:
            duplicates.add(sg_id)
            continue
        text = entry.get("text")
        excerpt = "".join(_words(text)) if isinstance(text, str) else ""
        candidates[sg_id] = [(start, start + len(excerpt)) for start in boundaries
                             if excerpt and start + len(excerpt) in word_ends and full.startswith(excerpt, start)]
    for sg_id in duplicates:
        del candidates[sg_id]

    # Longest ordered match with gaps on both sides. Keep a placement only
    # when every maximum-length match agrees. A misplaced excerpt can then
    # be skipped without making unrelated, well-grounded entries ambiguous.
    index = {offset: i for i, offset in enumerate(boundaries)}
    spans_by_id = [[(index[start], index[end]) for start, end in spans] for spans in candidates.values()]
    prefix = [[0] * len(boundaries)]
    for spans in spans_by_id:
        prev = prefix[-1]
        scores = prev.copy()
        for start, end in spans:
            scores[end] = max(scores[end], prev[start] + 1)
        prefix.append(list(accumulate(scores, max)))

    best = prefix[-1][-1]
    suffix = [0] * len(boundaries)
    aligned = dict.fromkeys(candidates)
    for i, sg_id in reversed(list(enumerate(candidates))):
        spans, before = spans_by_id[i], prefix[i]
        can_skip = any(left + suffix[j] == best for j, left in enumerate(before))
        if not can_skip:
            ends = {end for start, end in spans if before[start] + 1 + suffix[end] == best}
            if len(ends) == 1:
                aligned[sg_id] = boundaries[ends.pop()]
        scores = suffix.copy()
        for start, end in spans:
            scores[start] = max(scores[start], 1 + suffix[end])
        suffix = list(accumulate(reversed(scores), max))[::-1]
    return aligned


class SubgoalSwitches:
    """Track the last valid active ID, including valid IDs without a known endpoint."""

    def __init__(self, instruction: str, plan: str):
        self.ends = _model_end_offsets(instruction, plan)
        self.active = None

    def update(self, assessment: str) -> int | None:
        try:
            state = json.loads(assessment)
        except (ValueError, RecursionError):
            return None
        active = state.get("active_subgoal") if isinstance(state, dict) else None
        if not isinstance(active, str) or active not in self.ends or active == self.active:
            return None
        exited = self.ends.get(self.active)
        self.active = active
        return exited
