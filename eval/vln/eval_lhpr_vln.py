"""Run the simplevln_lhpr policy on the LHPR-VLN unseen split."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
import json
import logging
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import random
import re
from statistics import fmean
import sys
from zipfile import BadZipFile, ZipFile

import policy_config
from episode_artifacts import EpisodeArtifacts, add_artifact_args, json_number
from result_store import result_directory_lock


ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "eval/results/lhpr_vln"
SCENE_CONFIG = "hm3d_annotated_basis.scene_dataset_config.json"
SENSOR_HEIGHTS = {"spot": 0.5, "stretch": 1.0}
FORWARD_CM = 25
TURN_DEGREES = 30
STEP_BUDGET = 500
SUCCESS_DISTANCE = 1.0
MOTION_ACTIONS = {1: "move_forward", 2: "turn_left", 3: "turn_right"}
RESULT_VERSION = 2
POLICY_METADATA = {
    "version": RESULT_VERSION,
    "policy_format": policy_config.LHPR_POLICY,
    "target_center": "obb.center",
    "inference_config": {
        "temperature": policy_config.TEMPERATURE,
        "top_p": policy_config.TOP_P,
        "max_completion_tokens": policy_config.DEFAULT_MAX_COMPLETION_TOKENS,
        "max_action_history": policy_config.LHPR_HISTORY_WINDOW,
        "max_history_images": policy_config.MAX_HISTORY_IMAGES,
    },
    "image_config": {
        "render_resolution": [policy_config.LHPR_RENDER_SIZE] * 2,
        "input_resolution": [policy_config.LHPR_INPUT_SIZE] * 2,
        "resize_method": "bicubic",
        "encoding": policy_config.LHPR_ENCODING,
    },
}
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Goal:
    category: str
    region_id: str
    gt_steps: int


@dataclass(frozen=True)
class Episode:
    batch: str
    episode_id: str
    scene: str
    robot: str
    instruction: str
    goals: tuple[Goal, ...]


def episode_key(episode):
    return episode.batch, episode.episode_id


def load_episodes(archive_path):
    """Read ordered Move_to stages from the eight batches in the official archive."""
    episodes = []
    with ZipFile(archive_path) as archive:
        for number in range(1, 9):
            batch = f"batch_{number}"
            records = json.loads(gzip.decompress(archive.read(f"episode_task/{batch}.json.gz")))
            for episode_id, record in records.items():
                task = record["lh_task"]
                scene = task["Scene"]
                if not re.fullmatch(r"\d{5}-[a-zA-Z0-9]+", scene):
                    raise ValueError(f"Invalid HM3D scene ID {scene!r}")
                # The official scene split assigns scene indices >= 800 to the unseen set.
                if int(scene[:5]) < 800:
                    continue
                robot = task["Robot"]
                if robot not in SENSOR_HEIGHTS or not re.fullmatch(r"episode_\d+", episode_id):
                    raise ValueError(f"Invalid episode metadata for {batch}/{episode_id}")
                targets = []
                for action in task["Subtask list"]:
                    if action.startswith("Move_to"):
                        match = re.fullmatch(r"Move_to\('(.+)_(-?\d+)'\)", action)
                        if match is None:
                            raise ValueError(f"Invalid navigation goal in {batch}/{episode_id}, {action!r}")
                        targets.append(match.groups())
                if len(targets) != len(task["gt_step"]):
                    raise ValueError(f"Navigation goals and reference steps differ for {batch}/{episode_id}")
                goals = tuple(Goal(*target, steps) for target, steps in zip(targets, task["gt_step"]))
                instruction = task["Task instruction"]
                if (not goals or any(type(goal.gt_steps) is not int or goal.gt_steps < 0 for goal in goals)
                        or sum(goal.gt_steps for goal in goals) == 0
                        or not isinstance(instruction, str) or not instruction.strip()):
                    raise ValueError(f"Invalid instruction or reference steps for {batch}/{episode_id}")
                episodes.append(Episode(batch, episode_id, scene, robot, instruction, goals))
    return episodes


def hm3d_scene_directory(root, scene):
    val = root / "val" / scene
    example = root / "example" / scene
    return example if not val.is_dir() and example.is_dir() else val


def check_hm3d(root, episodes):
    """Find scenes whose Habitat HM3D v0.2 assets are ready for evaluation."""
    scenes = sorted({episode.scene for episode in episodes})
    config = root / SCENE_CONFIG
    try:
        if not isinstance(json.loads(config.read_text(encoding="utf-8")), dict):
            raise ValueError("expected a scene dataset JSON object")
        config_ready = True
    except (OSError, ValueError) as exc:
        LOG.error("Unavailable HM3D dataset config %s (%s)", config, exc)
        config_ready = False

    ready = set()
    for scene in scenes:
        directory = hm3d_scene_directory(root, scene)
        stem = scene.split("-", 1)[1]
        invalid = []
        for suffix, signature in (
            ("basis.glb", b"glTF"), ("basis.navmesh", b"TESM"),
            ("semantic.glb", b"glTF"), ("semantic.txt", b"HM3D Semantic Annotations"),
        ):
            asset = directory / f"{stem}.{suffix}"
            try:
                with asset.open("rb") as stream:
                    if stream.read(len(signature)) != signature:
                        invalid.append(asset.name)
            except OSError:
                invalid.append(asset.name)
        if invalid:
            LOG.error("%s missing or invalid assets %s", directory, ", ".join(invalid))
        elif config_ready:
            ready.add(scene)
    LOG.info("HM3D v0.2 val at %s has %d/%d required scenes ready", root, len(ready), len(scenes))
    return ready


def target_centers(regions, goal):
    # Habitat-Sim 0.3.3 can include the world origin when converting an OBB
    # to an AABB, shifting the center away from the annotated object.
    return [
        obj.obb.center
        for region in regions
        if region is not None and str(region.id).rsplit("_", 1)[-1] == goal.region_id
        for obj in region.objects
        if obj is not None and obj.category is not None and obj.category.name() == goal.category
    ]


class HabitatEpisode:
    def __init__(self, sim, episode):
        from habitat_sim import AgentState, ShortestPath
        import numpy as np

        self.sim = sim
        self.pathfinder = sim.pathfinder
        self.shortest_path = ShortestPath
        if not self.pathfinder.is_loaded:
            raise RuntimeError(f"Habitat did not load a navmesh for {episode.scene}")

        regions = sim.semantic_scene.regions
        self.targets = []
        for goal in episode.goals:
            centers = target_centers(regions, goal)
            if not centers:
                raise RuntimeError(f"No annotated {goal.category!r} in region {goal.region_id} of {episode.scene}")
            snapped = [self.pathfinder.snap_point(center) for center in centers]
            candidates = [point for point in snapped if np.isfinite(point).all()]
            self.targets.append(candidates)

        # Match the published long-task initialization in habitat_base/simulation.py.
        self.agent = sim.initialize_agent(0)
        state = AgentState()
        point = np.asarray(self.pathfinder.get_random_navigable_point())
        state.position = point + np.array([0, 0, 0.25])
        self.agent.set_state(state)
        self.rgb = self.move("move_forward")

    def move(self, action):
        return self.sim.step(action)["rgb"][..., :3]

    def distance(self, stage):
        start = self.agent.get_state().position
        best = math.inf
        for end in self.targets[stage]:
            path = self.shortest_path()
            path.requested_start = start
            path.requested_end = end
            if self.pathfinder.find_path(path):
                best = min(best, path.geodesic_distance)
        return float(best)


@contextmanager
def open_habitat_episode(hm3d_root, episode, gpu_device_id):
    import habitat_sim
    from magnum import Vector3

    settings = habitat_sim.SimulatorConfiguration()
    directory = hm3d_scene_directory(hm3d_root, episode.scene)
    stem = episode.scene.split("-", 1)[1]
    instance = directory / f"{stem}.basis.scene_instance.json"
    settings.scene_id = str(instance if instance.is_file() else directory / f"{stem}.basis.glb")
    settings.scene_dataset_config_file = str(hm3d_root / SCENE_CONFIG)
    settings.gpu_device_id = gpu_device_id
    settings.enable_physics = False
    settings.load_semantic_mesh = True

    camera = habitat_sim.CameraSensorSpec()
    camera.uuid = "rgb"
    camera.sensor_type = habitat_sim.SensorType.COLOR
    camera.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    camera.resolution = [policy_config.LHPR_RENDER_SIZE] * 2
    camera.position = Vector3(0, SENSOR_HEIGHTS[episode.robot], 0)

    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [camera]
    agent.action_space = {
        name: habitat_sim.agent.ActionSpec(name, habitat_sim.agent.ActuationSpec(amount=amount))
        for name, amount in zip(MOTION_ACTIONS.values(), (FORWARD_CM / 100, TURN_DEGREES, TURN_DEGREES))
    }
    with habitat_sim.Simulator(habitat_sim.Configuration(settings, [agent])) as sim:
        yield HabitatEpisode(sim, episode)


class InferenceError(RuntimeError):
    pass


def roll_out(episode, world, policy, artifacts):
    """Advance goals on STOP while retaining pose and the policy's RGB history."""
    policy.reset()
    observations = {"rgb": world.rgb, "instruction": {"text": episode.instruction}}
    stages = [dict(goal=asdict(goal), steps=0, start_distance=None, end_distance=None,
                   stopped=False, success=False, oracle_success=False) for goal in episode.goals]
    index = 0
    fallback_actions = 0
    distance = world.distance(index)
    stages[index].update(start_distance=json_number(distance), end_distance=json_number(distance))
    if artifacts.save_video:
        artifacts.write_frame(observations["rgb"])

    for step in range(1, STEP_BUDGET + 1):
        try:
            info = {"distance_to_goal": distance, "goal_index": index, "prior_stop_count": index}
            action = policy.act(observations, info, episode.episode_id)["action"]
        except Exception as exc:
            raise InferenceError(f"Policy request failed at step {step}") from exc

        stage = stages[index]
        fallback_actions += policy.action_source == "fallback"
        if action != 0:
            observations["rgb"] = world.move(MOTION_ACTIONS[action])
            distance = world.distance(index)
        stage["steps"] += 1
        stage["end_distance"] = json_number(distance)
        reached = distance < SUCCESS_DISTANCE
        stage["oracle_success"] |= reached
        if artifacts.save_metadata:
            artifacts.record_action(step, action, policy.action_source, distance, goal_index=index)
        if artifacts.save_video:
            artifacts.write_frame(observations["rgb"])
        if action == 0:
            stage.update(stopped=True, success=reached)
            index += 1
            if index == len(stages):
                break
            distance = world.distance(index)
            stages[index].update(start_distance=json_number(distance), end_distance=json_number(distance))
        if step % 50 == 0:
            LOG.info("%s/%s step %d/%d, active goal %d/%d",
                     episode.batch, episode.episode_id, step, STEP_BUDGET, index + 1, len(stages))

    return {
        "steps": step,
        "termination": "stop" if index == len(stages) else "step_budget",
        "stages": stages,
        "fallback_actions": fallback_actions,
    }


def aggregate_metrics(rows):
    """Aggregate the official NavigationMetrics over the long-task results."""
    if not rows:
        return None
    episode_scores, isr, tar = [], [], []
    for row in rows:
        stages = row["stages"]
        success = [stage["success"] for stage in stages]
        oracle = all(stage["oracle_success"] for stage in stages)
        gt_steps = [stage["goal"]["gt_steps"] for stage in stages]
        total_gt = sum(gt_steps)
        count = len(stages)
        credits = [count * success[0]]
        credits.extend(current * (1 + (count - 1) * previous)
                       for previous, current in zip(success, success[1:]))
        distances = []
        for stage in stages:
            start, end = stage["start_distance"], stage["end_distance"]
            if start is not None:
                start, end = float(start), float(end)
                distances.append(end)
                tar.append(1 - max(end - 1, 0) / max(end, start) if start else float(end == 0))
        sr = all(success)
        episode_scores.append({
            "SR": sr,
            "OSR": oracle,
            "SPL": sr * total_gt / max(total_gt, row["steps"]) if row["steps"] else 0,
            "NE": fmean(distances),
            "CSR": sum(credits) / count**2,
            "CGT": sum(credit * steps for credit, steps in zip(credits, gt_steps)) / total_gt / count,
        })
        isr.extend(success)
    result = {metric: fmean(row[metric] for row in episode_scores) for metric in episode_scores[0]}
    result.update(ISR=fmean(isr), TAR=fmean(tar))
    return {metric: json_number(value) for metric, value in result.items()}


def result_metadata(episode, run_metadata):
    return {
        **run_metadata,
        **POLICY_METADATA,
        "batch": episode.batch,
        "episode_id": episode.episode_id,
        "scene_id": episode.scene,
        "robot": episode.robot,
        "instruction": episode.instruction,
    }


def result_path(result_dir, episode):
    return result_dir / "episodes" / episode.batch / f"{episode.episode_id}.json"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_result(path, episode, run_metadata):
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict):
            return None
        if any(row[key] != value for key, value in result_metadata(episode, run_metadata).items()):
            return None
        stages = row["stages"]
        if [stage["goal"] for stage in stages] != [asdict(goal) for goal in episode.goals]:
            return None
        for stage in stages:
            steps, start, end = (stage[key] for key in ("steps", "start_distance", "end_distance"))
            if type(steps) is not int or steps < 0:
                return None
            if any(type(stage[key]) is not bool for key in ("stopped", "success", "oracle_success")):
                return None
            if start is None or end is None:
                if start is not None or end is not None or steps or any(
                    stage[key] for key in ("stopped", "success", "oracle_success")
                ):
                    return None
            elif not all(distance == "Infinity" or
                         (type(distance) in (int, float) and math.isfinite(distance) and distance >= 0)
                         for distance in (start, end)):
                return None
        steps = row["steps"]
        fallback_actions = row["fallback_actions"]
        all_stopped = all(stage["stopped"] for stage in stages)
        if (stages[0]["start_distance"] is not None and type(steps) is int
                and 0 < steps == sum(stage["steps"] for stage in stages) <= STEP_BUDGET
                and type(fallback_actions) is int and 0 <= fallback_actions <= steps
                and (row["termination"] == "stop" if all_stopped
                     else row["termination"] == "step_budget" and steps == STEP_BUDGET)):
            return row
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return None


def evaluate_episodes(args, episodes, base_url):
    artifacts = EpisodeArtifacts(args.result_dir, save_video=args.save_video, save_metadata=args.save_metadata)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from lhpr_agent import LHPR_Agent

        from eval import require_cpu_renderer, seed_all

        seed_all()
        policy = LHPR_Agent(
            base_url, args.vllm_model_name, FORWARD_CM, TURN_DEGREES,
            on_model_output=artifacts.record_output if args.save_metadata else None,
        )
    except Exception:
        LOG.exception("Could not initialize the SimpleVLN inference client")
        return

    for episode in episodes:
        label = "/".join(episode_key(episode))
        random.seed(label)
        LOG.info("Evaluating %s (%s, %s)", label, episode.robot, episode.scene)
        try:
            artifacts.start(
                episode.episode_id, episode.instruction, subdirectory=episode.batch,
                benchmark="lhpr", batch=episode.batch, scene_id=episode.scene, robot=episode.robot,
                model_name=args.vllm_model_name, **POLICY_METADATA,
                action_spec={"forward_cm": FORWARD_CM, "turn_degrees": TURN_DEGREES},
            )
            with open_habitat_episode(args.hm3d_root, episode, args.gpu_device_id) as world:
                if args.cpu:
                    try:
                        require_cpu_renderer()
                    except (OSError, RuntimeError):
                        LOG.exception("Could not initialize CPU rendering. Remaining episodes are pending")
                        return
                result = roll_out(episode, world, policy, artifacts)
            if args.save_video or args.save_metadata:
                stages = result["stages"]
                success = all(stage["success"] for stage in stages)
                reason = "model_stop" if result["termination"] == "stop" else "step_limit"
                metrics = ({"steps": result["steps"], "fallback_actions": result["fallback_actions"],
                            **aggregate_metrics([result])} if args.save_metadata else {})
                artifacts.finish(success, reason, metrics, stages=stages)
        except InferenceError:
            LOG.exception("Inference failed for %s. Remaining episodes are pending", label)
            break
        except Exception:
            LOG.exception("Scene evaluation failed for %s. Episode remains pending", label)
            continue
        finally:
            artifacts.close()
        yield episode, result


def worker_loop(args, base_url, episodes, results):
    logging.basicConfig(format="%(asctime)s %(levelname)s [%(processName)s] %(message)s", level=logging.INFO)
    for item in evaluate_episodes(args, iter(episodes.get, None), base_url):
        results.put(item)


def evaluate_pending(args, episodes):
    if not episodes:
        return
    ready = check_hm3d(args.hm3d_root, episodes)
    pending = [episode for episode in episodes if episode.scene in ready]
    if not pending:
        return

    endpoints = [url.strip() for url in args.vllm_base_url.split(",") if url.strip()]
    workers = min(args.workers, len(pending))
    LOG.info("Evaluating %d pending episodes with %d Habitat workers on %d inference endpoints",
             len(pending), workers, min(workers, len(endpoints)))
    if workers == 1:
        yield from evaluate_episodes(args, pending, endpoints[0])
        return

    # Start each Habitat/GL context in its own interpreter. The parent alone
    # writes scoring results while workers pull distinct episodes from the queue.
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        tasks, results = manager.Queue(), manager.Queue()
        for episode in pending:
            tasks.put(episode)
        for _ in range(workers):
            tasks.put(None)

        processes = []
        try:
            for i in range(workers):
                endpoint = endpoints[i % len(endpoints)]
                process = ctx.Process(target=worker_loop, args=(args, endpoint, tasks, results), name=f"lhpr-{i}")
                process.start()
                processes.append(process)
            while True:
                active = any(process.is_alive() for process in processes)
                try:
                    yield results.get(timeout=1) if active else results.get_nowait()
                except Empty:
                    if not active:
                        break
            for process in processes:
                if process.exitcode:
                    LOG.error("Worker %s exited with status %s. Unscored episodes remain pending",
                              process.name, process.exitcode)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()


def pilot_episodes(episodes):
    first_by_goal_count = {}
    for episode in episodes:
        first_by_goal_count.setdefault(len(episode.goals), episode)
    return [first_by_goal_count[count] for count in sorted(first_by_goal_count)]


def run_evaluation(args, episodes):
    run_metadata = {
        "model_name": args.vllm_model_name,
        "vllm_endpoint_sha256": sha256(args.vllm_base_url.encode()).hexdigest(),
    }
    rows = {}
    for episode in episodes:
        row = read_result(result_path(args.result_dir, episode), episode, run_metadata)
        if row is not None:
            rows[episode_key(episode)] = row

    def write_summary():
        pending = [dict(batch=ep.batch, episode_id=ep.episode_id, scene_id=ep.scene)
                   for ep in episodes if episode_key(ep) not in rows]
        ordered_rows = [rows[episode_key(ep)] for ep in episodes if episode_key(ep) in rows]
        save_json(args.result_dir / "summary.json", {
            **POLICY_METADATA,
            **run_metadata,
            "episodes_total": len(episodes),
            "episodes_completed": len(rows),
            "navigation_goals_total": sum(len(ep.goals) for ep in episodes),
            "navigation_goals_in_results": sum(len(row["stages"]) for row in ordered_rows),
            "fallback_actions": sum(row["fallback_actions"] for row in ordered_rows),
            "pending": pending,
            "metrics": aggregate_metrics(ordered_rows),
        })

    write_summary()
    selected = pilot_episodes(episodes) if args.pilot else episodes
    unfinished = [episode for episode in selected if episode_key(episode) not in rows]
    for episode, result in evaluate_pending(args, unfinished):
        row = {**result_metadata(episode, run_metadata), **result}
        save_json(result_path(args.result_dir, episode), row)
        rows[episode_key(episode)] = row
        write_summary()
        LOG.info("Saved %s/%s (%d steps), %d/%d complete",
                 *episode_key(episode), row["steps"], len(rows), len(episodes))

    LOG.info("Completed %d/%d LHPR-VLN episodes", len(rows), len(episodes))
    return int(any(episode_key(episode) not in rows for episode in selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-archive", type=Path, default=ROOT / "data/LHPR-VLN/episode_task.zip")
    parser.add_argument("--hm3d-root", type=Path, default=ROOT / "data/LHPR-VLN/hm3d")
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    renderer = parser.add_mutually_exclusive_group()
    renderer.add_argument("--gpu-device-id", type=int, default=0, help="Habitat renderer GPU index")
    renderer.add_argument("--cpu", action="store_true", help="use Mesa llvmpipe (configured by eval.sh)")
    parser.add_argument("--vllm-base-url", default="http://127.0.0.1:22001/v1")
    parser.add_argument("--vllm-model-name", default=policy_config.LHPR_POLICY,
                        help="served model name (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=96,
                        help="maximum number of Habitat processes (default: %(default)s)")
    parser.add_argument("--pilot", action="store_true", help="evaluate and save one episode per goal count")
    add_artifact_args(parser)
    args = parser.parse_args()
    if args.gpu_device_id < 0:
        parser.error("--gpu-device-id must be nonnegative")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not any(url.strip() for url in args.vllm_base_url.split(",")):
        parser.error("--vllm-base-url must contain at least one endpoint")
    if args.cpu:
        args.gpu_device_id = -1
    args.hm3d_root = args.hm3d_root.resolve()

    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    try:
        episodes = load_episodes(args.episode_archive)
    except (BadZipFile, EOFError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read {args.episode_archive} ({exc})")
    if not episodes:
        parser.error("No unseen episodes in the archive")

    with result_directory_lock(args.result_dir):
        return run_evaluation(args, episodes)


if __name__ == "__main__":
    raise SystemExit(main())
