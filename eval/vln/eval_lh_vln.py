"""Run zero-shot SimpleVLN closed-loop evaluation on the LH-VLN unseen split."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import gzip
import json
import logging
import math
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import re
from statistics import fmean
import time
import traceback
from zipfile import BadZipFile, ZipFile

from result_store import result_directory_lock


ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "eval/results/lh_vln"
MODEL = "SimpleVLN_Qwen3VL_4B_RL"
CHECKPOINT_REVISION = "4078dab77f3c93a0711b57549ac54a59c1c1e1ea"
SCENE_CONFIG = "hm3d_annotated_basis.scene_dataset_config.json"
SENSOR_HEIGHTS = {"spot": 0.5, "stretch": 1.0}
FORWARD_CM = 25
TURN_DEGREES = 30
STEP_BUDGET = 500
SUCCESS_DISTANCE = 1.0
MOTION_ACTIONS = {1: "move_forward", 2: "turn_left", 3: "turn_right"}
RESULT_VERSION = 1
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


@dataclass(frozen=True)
class WorkerSlot:
    gpu: int
    url: str
    number: int

    @property
    def label(self):
        return f"GPU {self.gpu} worker {self.number} ({self.url})"


@dataclass
class EpisodeReport:
    steps: int = 0
    request_latencies: list[float] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    detail: str | None = None
    elapsed_seconds: float = 0.0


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
                # LH-VLN utils/dataset.py assigns scene indices >= 800 to test.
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
    """Check the Habitat HM3D v0.2 val layout without importing Habitat."""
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
    return [
        obj.aabb.center()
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

        # Match the long-task initialization in LH-VLN habitat_base/simulation.py.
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
    camera.resolution = [512, 512]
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


def json_number(value):
    """Keep unreachable distances and undefined metrics representable in JSON."""
    if math.isinf(value):
        return "Infinity"
    return None if math.isnan(value) else value


def roll_out(episode, world, policy, *, step_budget=None, report=None):
    """Advance goals on STOP while retaining pose and the policy's RGB history."""
    if step_budget is None:
        step_budget = STEP_BUDGET
    policy.reset()
    observations = {"rgb": world.rgb, "instruction": {"text": episode.instruction}}
    stages = [dict(goal=asdict(goal), steps=0, start_distance=None, end_distance=None,
                   stopped=False, success=False, oracle_success=False) for goal in episode.goals]
    index = 0
    distance = world.distance(index)
    stages[index].update(start_distance=json_number(distance), end_distance=json_number(distance))

    for step in range(1, step_budget + 1):
        try:
            action = policy.act(observations, {}, episode.episode_id)["action"]
        except Exception as exc:
            raise InferenceError(f"Policy request failed at step {step}") from exc

        stage = stages[index]
        if action != 0:
            observations["rgb"] = world.move(MOTION_ACTIONS[action])
            distance = world.distance(index)
        stage["steps"] += 1
        stage["end_distance"] = json_number(distance)
        reached = distance < SUCCESS_DISTANCE
        stage["oracle_success"] |= reached
        if report is not None:
            report.steps = step
        if action == 0:
            stage.update(stopped=True, success=reached)
            index += 1
            if index == len(stages):
                return {"steps": step, "termination": "stop", "stages": stages}
            distance = world.distance(index)
            stages[index].update(start_distance=json_number(distance), end_distance=json_number(distance))
        if step % 50 == 0:
            LOG.info("%s/%s step %d/%d, active goal %d/%d",
                     episode.batch, episode.episode_id, step, step_budget, index + 1, len(stages))

    return {"steps": step_budget, "termination": "step_budget", "stages": stages}


def aggregate_metrics(rows):
    """LH-VLN NavigationMetrics and the long-task inputs in its train.py."""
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


def result_metadata(episode, model_name):
    return {
        "version": RESULT_VERSION,
        "batch": episode.batch,
        "episode_id": episode.episode_id,
        "scene_id": episode.scene,
        "robot": episode.robot,
        "instruction": episode.instruction,
        "model_name": model_name,
        "checkpoint_revision": CHECKPOINT_REVISION,
    }


def result_path(result_dir, episode):
    return result_dir / "episodes" / episode.batch / f"{episode.episode_id}.json"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_result(path, episode, model_name):
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if any(row[key] != value for key, value in result_metadata(episode, model_name).items()):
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
        all_stopped = all(stage["stopped"] for stage in stages)
        if (stages[0]["start_distance"] is not None and type(steps) is int
                and 0 < steps == sum(stage["steps"] for stage in stages) <= STEP_BUDGET
                and (row["termination"] == "stop" if all_stopped
                     else row["termination"] == "step_budget" and steps == STEP_BUDGET)):
            return row
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return None


def create_policy(args, request_latencies=None):
    from eval import SimpleVLN_Agent, seed_all

    policy_class = SimpleVLN_Agent
    if request_latencies is not None:
        class TimedPolicy(SimpleVLN_Agent):
            def predict_inference(self):
                started = time.monotonic()
                answer = super().predict_inference()
                request_latencies.append(time.monotonic() - started)
                return answer

        policy_class = TimedPolicy
    seed_all()
    policy = policy_class(args.vllm_base_url, args.vllm_model_name, args.result_dir,
                          FORWARD_CM, TURN_DEGREES, 200, 1.0, round_half_turn_up=True, trust_env=False)
    if request_latencies is not None:
        # Measure each request attempt and surface failures to the benchmark.
        policy.clients = [client.with_options(max_retries=0) for client in policy.clients]
    return policy


def evaluation_worker(args, slot, channel):
    """Render and infer on the slot assigned by the parent for the worker's lifetime."""
    args.vllm_base_url = slot.url
    timings = [] if args.benchmark_steps is not None else None
    if timings is None:
        logging.basicConfig(format=f"%(asctime)s %(levelname)s {slot.label} %(message)s", level=logging.INFO)
        logging.getLogger("httpx").setLevel(logging.WARNING)
    with channel:
        try:
            policy = create_policy(args, timings)
        except Exception:
            channel.send(traceback.format_exc())
            return
        channel.send(None)
        while True:
            try:
                job = channel.recv()
            except EOFError:
                return
            if job is None:
                return
            episode, budget = job
            started = time.monotonic()
            report = EpisodeReport()
            if timings is not None:
                timings.clear()
            try:
                with open_habitat_episode(args.hm3d_root, episode, slot.gpu) as world:
                    report.result = roll_out(episode, world, policy, step_budget=budget, report=report)
            except InferenceError:
                report.error = "inference"
                report.detail = traceback.format_exc()
            except Exception:
                report.error = "scene"
                report.detail = traceback.format_exc()
            report.elapsed_seconds = time.monotonic() - started
            if timings is not None:
                report.request_latencies = timings.copy()
            channel.send(report)
            if report.error == "inference":
                return


def worker_slots(args):
    if args.sim_gpu_ids is None:
        return [WorkerSlot(args.gpu_device_id, args.vllm_base_url, 1)]
    return [WorkerSlot(gpu, f"http://127.0.0.1:{args.vllm_port_start + index}/v1", number)
            for number in range(1, args.workers_per_gpu + 1)
            for index, gpu in enumerate(args.sim_gpu_ids)]


@contextmanager
def start_workers(args, slots, errors):
    ctx = mp.get_context("spawn")
    workers = {}
    try:
        for slot in slots:
            parent, child = ctx.Pipe()
            with child:
                process = ctx.Process(target=evaluation_worker, args=(args, slot, child), daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                workers[parent] = (slot, process)
        yield workers
    finally:
        for channel in workers:
            try:
                channel.send(None)
            except (OSError, EOFError):
                pass
            channel.close()
        shutdown_deadline = time.monotonic() + 15
        for slot, process in workers.values():
            process.join(timeout=max(0, shutdown_deadline - time.monotonic()))
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
            if process.exitcode and not any(error["worker"] == slot.label for error in errors):
                detail = f"Worker PID {process.pid} exited with status {process.exitcode}"
                LOG.error("%s %s", slot.label, detail)
                errors.append(dict(worker=slot.label, phase="shutdown", kind="worker_exit", detail=detail))
            process.close()


def worker_exit(process):
    process.join(timeout=0.1)
    return f"Worker PID {process.pid} disconnected with exit status {process.exitcode}"


def worker_round(active, workers, episodes, budget, phase, on_result, errors):
    """Use one pending queue and at most one in-flight task per worker."""
    pending = iter(episodes)
    running = {}
    completed_by_worker = Counter()

    def record_error(channel, kind, detail, episode=None):
        slot, _ = workers[channel]
        label = "/".join(episode_key(episode)) if episode else None
        LOG.error("%s %s failed for %s (%s)\n%s", slot.label, phase, label, kind, detail)
        errors.append(dict(worker=slot.label, phase=phase, episode=label, kind=kind, detail=detail))

    def dispatch(channel):
        episode = next(pending, None)
        if episode is None:
            return
        slot, process = workers[channel]
        try:
            channel.send((episode, budget))
        except (OSError, EOFError):
            record_error(channel, "worker_exit", worker_exit(process), episode)
            active.remove(channel)
            return
        running[channel] = episode
        LOG.info("%s starting %s %s/%s (%s, %s)", slot.label, phase,
                 *episode_key(episode), episode.robot, episode.scene)

    for channel in tuple(active):
        dispatch(channel)
    while running:
        for channel in wait(running):
            episode = running.pop(channel)
            slot, process = workers[channel]
            try:
                report = channel.recv()
            except (OSError, EOFError):
                record_error(channel, "worker_exit", worker_exit(process), episode)
                active.remove(channel)
                continue
            on_result(episode, report)
            if report.error is not None:
                record_error(channel, report.error, report.detail, episode)
                if report.error == "inference":
                    active.remove(channel)
                    continue
            else:
                completed_by_worker[slot.label] += 1
                LOG.info("%s completed %s %s/%s (%d steps, %.1fs)", slot.label, phase,
                         *episode_key(episode), report.steps, report.elapsed_seconds)
            dispatch(channel)
    return completed_by_worker


def run_workers(args, episodes, on_result, budget, warmup=()):
    slots = worker_slots(args)[:len(episodes)]
    errors = []
    with start_workers(args, slots, errors) as workers:
        starting = set(workers)
        ready = set()
        while starting:
            for channel in wait(starting):
                starting.remove(channel)
                slot, process = workers[channel]
                try:
                    error = channel.recv()
                except (OSError, EOFError):
                    error = worker_exit(process)
                if error is None:
                    ready.add(channel)
                else:
                    LOG.error("%s failed to start\n%s", slot.label, error)
                    errors.append(dict(worker=slot.label, phase="startup", kind="worker_start", detail=error))
        active = [channel for channel in workers if channel in ready]
        if warmup and not errors:
            warm_workers = [channel for channel in active if workers[channel][0].number == 1]
            worker_round(warm_workers, workers, warmup, 24, "warmup", lambda ep, report: None, errors)
        started = time.monotonic()
        counts = {}
        if not errors or args.benchmark_steps is None:
            counts = worker_round(active, workers, episodes, budget, "episode", on_result, errors)
        elapsed_seconds = time.monotonic() - started
    return elapsed_seconds, counts, errors


def run_benchmark(args, selected, warmup):
    reports = []
    elapsed, counts, errors = run_workers(args, selected, lambda ep, row: reports.append(row),
                                         args.benchmark_steps, warmup)
    latencies = sorted(latency for report in reports for latency in report.request_latencies)
    steps = sum(report.steps for report in reports)
    completed = sum(counts.values())
    report = {
        "episodes_total": len(selected),
        "episodes_completed": completed,
        "steps_per_episode_limit": args.benchmark_steps,
        "closed_loop_steps": steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": steps / elapsed if elapsed else 0,
        "successful_inference_requests": len(latencies),
        "requests_per_second": len(latencies) / elapsed if elapsed else 0,
        "p95_request_latency_seconds": latencies[math.ceil(len(latencies) * 0.95) - 1] if latencies else None,
        "episodes_per_worker": dict(counts),
        "errors": errors,
    }
    save_json(args.result_dir / "throughput.json", report)
    LOG.info("Measured %d/%d episodes in %.1fs at %.2f steps/s and %.2f successful requests/s",
             completed, len(selected), elapsed, report["steps_per_second"], report["requests_per_second"])
    return int(bool(errors) or completed != len(selected) or len(counts) != len(worker_slots(args)))


def run_evaluation(args, episodes, selected, ready):
    """Retain completed episodes and leave infrastructure failures pending."""
    rows = {}
    for episode in episodes:
        row = read_result(result_path(args.result_dir, episode), episode, args.vllm_model_name)
        if row is not None:
            rows[episode_key(episode)] = row

    def summarize():
        pending = [dict(batch=ep.batch, episode_id=ep.episode_id, scene_id=ep.scene)
                   for ep in episodes if episode_key(ep) not in rows]
        save_json(args.result_dir / "summary.json", {
            "model_name": args.vllm_model_name,
            "checkpoint_revision": CHECKPOINT_REVISION,
            "episodes_total": len(episodes),
            "episodes_completed": len(rows),
            "navigation_goals_total": sum(len(ep.goals) for ep in episodes),
            "navigation_goals_in_results": sum(len(row["stages"]) for row in rows.values()),
            "pending": pending,
            "metrics": aggregate_metrics([rows[episode_key(ep)] for ep in episodes if episode_key(ep) in rows]),
        })

    def save(episode, result, elapsed):
        row = {**result_metadata(episode, args.vllm_model_name), **result}
        save_json(result_path(args.result_dir, episode), row)
        rows[episode_key(episode)] = row
        summarize()
        LOG.info("Saved %s/%s (%d steps, %s, %.1fs), %d/%d total results",
                 *episode_key(episode), result["steps"], result["termination"], elapsed, len(rows), len(episodes))

    summarize()
    pending = []
    for episode in selected:
        label = "/".join(episode_key(episode))
        if episode_key(episode) in rows:
            LOG.info("Already complete %s", label)
        elif episode.scene not in ready:
            LOG.info("Pending %s (%s unavailable)", label, episode.scene)
        else:
            pending.append(episode)

    if pending and getattr(args, "sim_gpu_ids", None) is not None:
        def record(episode, report):
            if report.error is None:
                save(episode, report.result, report.elapsed_seconds)

        run_workers(args, pending, record, STEP_BUDGET)
    elif pending:
        run_serial(args, pending, save)

    completed = sum(episode_key(ep) in rows for ep in selected)
    LOG.info("Selected episodes %d/%d complete, unseen split %d/%d complete",
             completed, len(selected), len(rows), len(episodes))
    return int(completed != len(selected))


def run_serial(args, pending, save):
    try:
        policy = create_policy(args)
    except Exception:
        LOG.exception("Could not initialize the SimpleVLN inference client")
        return

    for count, episode in enumerate(pending, start=1):
        label = "/".join(episode_key(episode))
        LOG.info("Starting %d/%d %s (%s, %s)", count, len(pending), label, episode.robot, episode.scene)
        start = time.monotonic()
        try:
            with open_habitat_episode(args.hm3d_root, episode, args.gpu_device_id) as world:
                result = roll_out(episode, world, policy)
        except InferenceError:
            LOG.exception("Inference failed for %s. Remaining episodes are pending", label)
            break
        except Exception:
            LOG.exception("Scene evaluation failed for %s. Episode remains pending", label)
            continue
        save(episode, result, time.monotonic() - start)


def load_episode_list(path, episodes):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("expected a nonempty JSON array of episodes")
    indexed = {episode_key(episode): episode for episode in episodes}
    keys = [(record["batch"], record["episode_id"]) for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError("episode list contains duplicates")
    return [indexed[key] for key in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-archive", type=Path, default=ROOT / "data/LHPR-VLN/episode_task.zip")
    parser.add_argument("--hm3d-root", type=Path, default=ROOT / "data/LHPR-VLN/hm3d")
    parser.add_argument("--result-dir", "--result-path", type=Path, default=RESULT_DIR)
    parser.add_argument("--check-only", action="store_true", help="Check annotations and scene files without Habitat or vLLM")
    parser.add_argument("--max-episodes", type=int, help="Limit the selected split to the first N episodes")
    parser.add_argument("--robot", choices=SENSOR_HEIGHTS, help="Select a robot for a smoke run")
    parser.add_argument("--scene", help="Select one HM3D scene ID for a smoke run")
    parser.add_argument("--episode-list", type=Path, help="JSON array of batch and episode_id pairs in dispatch order")
    parser.add_argument("--gpu-device-id", type=int, default=0, help="Habitat renderer GPU index")
    parser.add_argument("--vllm-base-url", default="http://127.0.0.1:22001/v1")
    parser.add_argument("--vllm-model-name", default=MODEL)
    parser.add_argument("--sim-gpu-ids", help="Comma-separated Habitat GPU indices in serving port order")
    parser.add_argument("--vllm-port-start", type=int, default=22001)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--benchmark-steps", type=int, help="Measure throughput with this per-episode step limit")
    parser.add_argument("--warmup-list", type=Path, help="One additional benchmark warm-up episode per replica")
    args = parser.parse_args()
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    if args.gpu_device_id < 0:
        parser.error("--gpu-device-id must be nonnegative")
    if args.workers_per_gpu <= 0 or (args.sim_gpu_ids is None and args.workers_per_gpu != 1):
        parser.error("--workers-per-gpu must be positive and requires --sim-gpu-ids for parallel workers")
    if args.sim_gpu_ids is not None:
        try:
            args.sim_gpu_ids = [int(value) for value in args.sim_gpu_ids.split(",")]
        except ValueError:
            parser.error("--sim-gpu-ids must contain comma-separated GPU indices")
        if min(args.sim_gpu_ids) < 0 or len(set(args.sim_gpu_ids)) != len(args.sim_gpu_ids):
            parser.error("--sim-gpu-ids must contain distinct nonnegative GPU indices")
        if not 1 <= args.vllm_port_start <= 65536 - len(args.sim_gpu_ids):
            parser.error("invalid vLLM port range")
    if args.episode_list and (args.robot or args.scene or args.max_episodes):
        parser.error("--episode-list cannot be used with --robot, --scene or --max-episodes")
    if args.warmup_list and args.benchmark_steps is None:
        parser.error("--warmup-list requires --benchmark-steps")
    if args.benchmark_steps is not None:
        if not 1 <= args.benchmark_steps <= STEP_BUDGET:
            parser.error(f"--benchmark-steps must be in [1, {STEP_BUDGET}]")
        if args.result_dir.resolve() == RESULT_DIR:
            parser.error("--benchmark-steps requires a separate --result-dir")

    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    try:
        episodes = load_episodes(args.episode_archive)
    except (BadZipFile, EOFError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read {args.episode_archive} ({exc})")
    selected = [ep for ep in episodes if (args.robot is None or ep.robot == args.robot)
                and (args.scene is None or ep.scene == args.scene)][:args.max_episodes]
    warmup = []
    try:
        if args.episode_list:
            selected = load_episode_list(args.episode_list, episodes)
        if args.warmup_list:
            warmup = load_episode_list(args.warmup_list, episodes)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Invalid episode list ({exc})")
    if not selected:
        parser.error("No unseen episodes match the selection")
    if args.benchmark_steps is not None and len(selected) < len(worker_slots(args)):
        parser.error("Benchmark episode list must have at least one episode per worker")
    if warmup and (len(warmup) != len({slot.gpu for slot in worker_slots(args)}) or set(warmup) & set(selected)):
        parser.error("Warm-up needs one distinct episode per replica outside the measured episode list")

    args.hm3d_root = args.hm3d_root.resolve()

    def preflight():
        LOG.info("Unseen split has %d episodes, %d navigation goals and %d scenes in %d batches",
                 len(episodes), sum(len(ep.goals) for ep in episodes),
                 len({ep.scene for ep in episodes}), len({ep.batch for ep in episodes}))
        LOG.info("Selected %d episodes with %d navigation goals", len(selected), sum(len(ep.goals) for ep in selected))
        return check_hm3d(args.hm3d_root, selected + warmup)

    if args.check_only:
        available = preflight()
        return int(any(ep.scene not in available for ep in selected + warmup))

    with result_directory_lock(args.result_dir):
        handler = logging.FileHandler(args.result_dir / "progress.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
        try:
            available = preflight()
            if args.benchmark_steps is not None:
                if any(ep.scene not in available for ep in selected + warmup):
                    return 1
                return run_benchmark(args, selected, warmup)
            return run_evaluation(args, episodes, selected, available)
        finally:
            LOG.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
