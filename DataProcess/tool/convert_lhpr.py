"""Convert LHPR-VLN's recorded front views into SimpleVLN SFT samples."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import re

from convert_common import write_samples
from convert_vln import MAX_HISTORY, normalize_pair, sample_history_plus_current
from lhpr_prompt import SYSTEM_PROMPT, build_lhpr_prompt


FRAME = re.compile(r"(-?\d+)_(move_forward|turn_left|turn_right|stop)_for_(.+)")
LABELS = {
    "move_forward": "forward 25 cm",
    "turn_left": "turn left 30 degree",
    "turn_right": "turn right 30 degree",
    "stop": "stop",
}


def split_for_scene(scene):
    scene_id = int(scene.split("-", 1)[0])
    if scene_id < 700:
        return "train"
    return "valid" if scene_id < 800 else "test"


def episodes_in(raw):
    """Use the episode index to account for missing trials as well as existing ones."""
    for index in sorted((raw / "episode_task").glob("batch_*.json.gz")):
        batch = index.name.split(".", 1)[0]
        with gzip.open(index, "rt", encoding="utf-8") as stream:
            entries = json.load(stream)
        for key, entry in sorted(entries.items()):
            task = entry["lh_task"]
            instruction = task["Task instruction"]
            stages = sum(step.startswith("Move_to(") for step in task["Subtask list"])
            expected = raw / "task" / batch / str(stages) / instruction / "success" / "trial_1"
            # Some published instructions differ slightly from their directory name.
            references = {
                raw.joinpath(*Path(step["trajectory path"].replace("\\", "/")).parts)
                for step in entry["st_task"]
                if step.get("trajectory path", "").startswith(f"task/{batch}/")
            }
            trial = next(iter(references)) if len(references) == 1 and not expected.is_dir() else expected
            yield f"{batch}/{key}", task["Scene"], stages, trial


def align_trial(trial, stage_count):
    with (trial / "task.json").open(encoding="utf-8") as stream:
        task = json.load(stream)
    trials = task["trial"]
    if len(trials) != stage_count:
        raise ValueError("trial count differs from the navigation stage count")

    expected_moves = []
    stage_ends = []
    required_stops = Counter()
    ordered_stages = sorted(trials.items(), key=lambda item: int(item[0].split("_")[-1]))
    for stage_index, (_, stage) in enumerate(ordered_stages):
        actions = stage["action"]
        if stage_index == 0:
            # The first action describes initialization, including old dummy forward steps.
            actions = actions[1:]
        if not actions or actions[-1] != "stop" or any(a not in LABELS for a in actions):
            raise ValueError("stage has missing or invalid actions")
        moves = [action for action in actions if action != "stop"]
        if moves and actions != moves + ["stop"]:
            raise ValueError("unexpected stop inside the movement of a stage")
        expected_moves.extend(moves)
        stage_ends.append(len(expected_moves))
        if moves:
            required_stops[len(expected_moves)] += 1

    events = []
    for directory in trial.iterdir():
        match = FRAME.fullmatch(directory.name)
        if match and directory.is_dir():
            events.append((int(match[1]), match[2], directory / "front.png"))
    events.sort(key=lambda event: (event[0], event[1] == "stop", event[2]))
    starts = [event for event in events if event[0] == -1]
    if len(starts) == 1:
        initial = starts[0]
        initial_stops = 0
    elif len(starts) == 2 and starts[0][1] != "stop" and starts[1][1] == "stop" and stage_ends[0] == 0:
        initial = starts[0]
        initial_stops = 1
    else:
        raise ValueError("expected one initial front view")
    frames = [initial[2]]
    observed_moves = []
    observed_stops = Counter()
    if initial_stops:
        observed_stops[0] = initial_stops
    prior_step = -1
    for step, action, image in events:
        if step < 0:
            continue
        if action == "stop":
            observed_stops[len(observed_moves)] += 1
            continue
        if step <= prior_step:
            raise ValueError("multiple moves recorded at the same step")
        prior_step = step
        observed_moves.append(action)
        frames.append(image)
    if observed_moves != expected_moves:
        raise ValueError("recorded movement frames disagree with task.json")
    if observed_stops - Counter(stage_ends) or required_stops - observed_stops:
        raise ValueError("recorded stops disagree with stage boundaries")
    if any(not frame.is_file() for frame in frames):
        raise ValueError("missing initial or movement front.png")
    return task, expected_moves, frames, stage_ends


def action_block(actions, rng):
    commands = []
    for action in actions:
        if commands and commands[-1][0] == action and rng.random() <= 0.7:
            commands[-1][1] += 1
        else:
            commands.append([action, 1])
    texts = []
    for action, repeat in commands:
        verb, amount, unit = LABELS[action].rsplit(" ", 2)
        texts.append(f"{verb} {int(amount) * repeat} {unit}")
    return ", ".join(texts)


def convert_trial(episode_id, task, moves, frames, stage_ends, seed):
    instructions = task["Task instruction"]
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("missing complete task instruction")
    rng = random.Random(f"{seed}:{episode_id}")
    rows = []
    atoms = []
    history = [frames[0]]
    start = 0
    for prior_stops, end in enumerate(stage_ends):
        for current in range(start, end, 3):
            finish = min(current + 3, end)
            answer = action_block(moves[current:finish], rng)
            rows.append(sample(episode_id, instructions, history, prior_stops, answer))
            for i in range(current, finish):
                atoms.append({"image": str(frames[i]), "action": LABELS[moves[i]]})
                history.append(frames[i + 1])
        # Stops get their own decision, including when a stage requires no movement.
        rows.append(sample(episode_id, instructions, history, prior_stops, "stop"))
        atoms.append({"image": str(frames[end]), "action": "stop"})
        if prior_stops + 1 < len(stage_ends):
            history.append(frames[end])
        start = end
    return rows, atoms


def sample(episode_id, instruction, history, prior_stops, answer):
    images = normalize_pair(sample_history_plus_current(history, MAX_HISTORY))
    return {
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "from": "user",
                "value": build_lhpr_prompt(instruction, "<image>" * (len(images) - 1), "<image>", prior_stops),
            },
            {"from": "assistant", "value": answer},
        ],
        "images": [str(image) for image in images],
        "episode_id": episode_id,
        "task type": "vln",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = {split: [] for split in ("train", "valid", "test")}
    atoms = []
    skipped = []
    counts = Counter()
    for episode_id, scene, stages, trial in episodes_in(args.raw.resolve()):
        split = split_for_scene(scene)
        try:
            task, moves, frames, ends = align_trial(trial, stages)
            if task["Scene"] != scene:
                raise ValueError("episode index and trial refer to different scenes")
            rows, actions = convert_trial(episode_id, task, moves, frames, ends, args.seed)
        except (OSError, ValueError, KeyError) as exc:
            skipped.append({"episode_id": episode_id, "split": split, "trial": str(trial), "reason": str(exc)})
            continue
        data[split].extend(rows)
        atoms.append({"episode_id": episode_id, "scene": scene, "split": split, "actions": actions})
        counts[split] += 1
    if any(not rows for rows in data.values()):
        raise SystemExit(f"LHPR conversion produced an empty split: {counts}")
    for split, rows in data.items():
        write_samples(args.output / f"{split}.json", rows)
    write_samples(args.output / "trajectories.json", atoms)
    report = {
        "episodes": dict(counts),
        "samples": {split: len(rows) for split, rows in data.items()},
        "skipped": skipped,
    }
    write_samples(args.output / "conversion_report.json", report)
    print(f"LHPR episodes: {dict(counts)}; samples: {report['samples']}; skipped: {len(skipped)}")


if __name__ == "__main__":
    main()
