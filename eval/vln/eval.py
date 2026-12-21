"""Evaluate navigation episodes against OpenAI-compatible vLLM servers."""

import argparse
import base64
from collections import Counter
from contextlib import ExitStack
from copy import copy, deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import chain
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import random
import sys
import time
from urllib.parse import urlsplit

import cv2
from episode_artifacts import EpisodeArtifacts, add_artifact_args
from habitat import Env
import habitat
import httpx
from habitat.core.agent import Agent
import numpy as np
from habitat_extensions import measures, task
_ = (measures, task)  # Register custom measures and datasets with Habitat.
from habitat.config.default import get_config
from habitat.config.default_structured_configs import TopDownMapMeasurementConfig
from PIL import Image
from tqdm import tqdm
from result_store import append_result, load_result_rows, result_directory_lock
from openai import OpenAI

RL_ROOT = Path(__file__).resolve().parents[2] / "RL"
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))
from recipe.vln_simplevln import prompt
from recipe.vln_simplevln.action import (
    FORWARD_DISTANCE,
    MAX_COMMANDS_PER_DECISION,
    TURN_ANGLE,
)
from recipe.vln_simplevln.cot import COT_PROMPT_VERSION, CoTState


def encode_image_base64(image, encoding="jpeg"):
    buffer = BytesIO()
    image.save(buffer, format=encoding.upper())
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def seed_all():
    np.random.seed(41)
    random.seed(41)


def require_cpu_renderer():
    from ctypes import CDLL, c_char_p, c_uint

    gl_get_string = CDLL("libOpenGL.so.0").glGetString
    gl_get_string.argtypes = [c_uint]
    gl_get_string.restype = c_char_p
    renderer = gl_get_string(0x1F01)  # GL_RENDERER
    if not renderer or not renderer.startswith(b"llvmpipe"):
        name = renderer.decode(errors="replace") if renderer else "no current renderer"
        raise RuntimeError(f"CPU Habitat requires Mesa llvmpipe, got {name}")


def evaluate_agent(result_queue, base_url, config, dataset, episode_queue, args) -> None:

    tasks = iter(episode_queue.get, None)
    first_task = next(tasks, None)
    if first_task is None:
        return
    initial_dataset = copy(dataset)
    initial_dataset.episodes = [dataset.episodes[first_task[0]]]

    with ExitStack() as resources:
        env = Env(config.habitat, initial_dataset)
        resources.callback(env.close)
        if args.cpu:
            require_cpu_renderer()
        artifacts = EpisodeArtifacts(args.result_path, save_video=args.save_video, save_metadata=args.save_metadata)
        resources.callback(artifacts.close)
        agent = SimpleVLN_Agent(
            base_url, args.vllm_model_name, resolution_ratio=args.resolution_ratio,
            max_completion_tokens=args.max_completion_tokens,
            on_model_output=artifacts.record_output if args.save_metadata else None,
        )

        EARLY_STOP_STALL_STEPS = 25
        EARLY_STOP_STEPS = 400
        benchmark = Path(args.exp_config).stem.removeprefix("vln_")

        for episode_index, trial_ids, artifact_group in chain((first_task,), tasks):
            target_ep = dataset.episodes[episode_index]
            scene_id = target_ep.scene_id.split('/')[-2]
            episode_id = target_ep.episode_id
            episode_instruction = target_ep.instruction.instruction_text
            for trial_id in trial_ids:
                episode_start_time = time.time()
                env.current_episode = target_ep
                obs = env.reset()
                info = env.get_metrics()
                iter_step = 0
                agent.reset()
                artifacts.start(
                    episode_id, episode_instruction, trial_id, args.pass_k, subdirectory=artifact_group,
                    benchmark=benchmark, scene_id=scene_id, model_name=args.vllm_model_name,
                    policy_format="cot", cot_prompt_version=COT_PROMPT_VERSION,
                    protocol_action_limit=MAX_COMMANDS_PER_DECISION,
                    action_spec={"forward_cm": args.forward_distance, "turn_degrees": args.turn_angle},
                )
                if args.save_video:
                    artifacts.write_frame(obs["rgb"], info["top_down_map"])

                unchanged_steps = 0
                last_distance = None
                termination_reason = None
                format_error = False
                while not env.episode_over:
                    distance = info["distance_to_goal"]
                    unchanged_steps = unchanged_steps + 1 if distance == last_distance else 0
                    last_distance = distance
                    action = agent.act(obs, info, episode_id)
                    if action is None:
                        termination_reason = agent.parse_failure
                        format_error = True
                        break

                    forced_stop = None
                    if unchanged_steps > EARLY_STOP_STALL_STEPS:
                        forced_stop = "stalled"
                    elif iter_step > EARLY_STOP_STEPS:
                        forced_stop = "step_limit"
                    if forced_stop:
                        action = {"action": 0}

                    obs = env.step(action)
                    if not forced_stop:
                        agent.confirm_action(env.episode_over)
                    iter_step += 1
                    info = env.get_metrics()
                    if args.save_metadata:
                        source = "forced_stop" if forced_stop else agent.action_source
                        artifacts.record_action(iter_step, action["action"], source, info["distance_to_goal"],
                                                command_index=None if forced_stop else agent.command_index)
                    if args.save_video:
                        artifacts.write_frame(obs["rgb"], info["top_down_map"])
                    if env.episode_over and action["action"] == 0:
                        termination_reason = forced_stop or "model_stop"

                if termination_reason is None:
                    step_limit = config.habitat.environment.max_episode_steps
                    termination_reason = "step_limit" if step_limit and iter_step >= step_limit else "environment_end"
                metrics = {
                    "success": 0.0 if format_error else info["success"],
                    "spl": 0.0 if format_error else info["spl"],
                    "os": info["oracle_success"],
                    "ne": info["distance_to_goal"],
                    "steps": iter_step,
                }
                if "ndtw" in info:
                    metrics["ndtw"] = info["ndtw"]
                if "sdtw" in info:
                    metrics["sdtw"] = 0.0 if format_error else info["sdtw"]
                if "path_length" in info:
                    metrics["path_length"] = info["path_length"]
                artifacts.finish(metrics["success"], termination_reason, metrics)
                result_queue.put({
                    "t_episode": time.time() - episode_start_time,
                    "success": float(metrics["success"]),
                    "result_row": {
                        "scene_id": scene_id,
                        "episode_id": int(episode_id) if str(episode_id).isdigit() else episode_id,
                        "trial_id": trial_id,
                        "trial_total": args.pass_k,
                        "episode_instruction": episode_instruction,
                        "cot_prompt_version": COT_PROMPT_VERSION,
                        **metrics,
                    },
                })


class NavigationAgent(Agent):
    def __init__(self, base_url, model_name, *, max_completion_tokens, temperature, top_p,
                 on_model_output=None, trust_env=True):
        self.on_model_output = on_model_output
        self.max_tokens = max_completion_tokens
        self.temperature = temperature
        self.top_p = top_p
        urls = [u.strip() for u in base_url.split(",") if u.strip()]
        self.clients = [
            OpenAI(base_url=url, api_key="dummy", timeout=600,
                   http_client=None if trust_env else httpx.Client(trust_env=False))
            for url in urls
        ]
        self._client_idx = 0
        self.model = model_name

    def predict_inference(self, messages):
        client = self.clients[self._client_idx % len(self.clients)]
        self._client_idx += 1
        outputs = client.chat.completions.create(
            messages=messages,
            model=self.model,
            max_completion_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        choice = outputs.choices[0]
        return choice.message.content, choice.finish_reason


class SimpleVLN_Agent(NavigationAgent):
    """R2R-CE and RxR-CE use the exact SFT prompts and command chunks of RL rollout."""

    def __init__(self, base_url, model_name, *, resolution_ratio=1.0, max_completion_tokens=None,
                 on_model_output=None):
        super().__init__(base_url, model_name, max_completion_tokens=max_completion_tokens or 1024,
                         temperature=0.3, top_p=0.95, on_model_output=on_model_output)
        self.resolution_ratio = resolution_ratio
        self.reset()

    def reset(self):
        self.cot_state = CoTState()
        self.frames = []
        self.steps = []
        self.cursor = 0
        self.parse_failure = None

    def act(self, observations, info, episode_id):
        rgb = observations["rgb"]
        if self.resolution_ratio < 1:
            rgb = cv2.resize(rgb, (0, 0), fx=self.resolution_ratio, fy=self.resolution_ratio)
        self.frames.append(encode_image_base64(Image.fromarray(rgb.astype("uint8")).convert("RGB")))
        if self.cursor == len(self.steps):
            messages, indices = prompt.build_simplevln_messages_b64(
                observations["instruction"]["text"], self.frames, cot=self.cot_state
            )
            response, finish_reason = self.predict_inference(messages)
            commands, self.steps, self.parse_failure = self.cot_state.read_response(response)
            self.cursor = 0
            if self.on_model_output is not None:
                self.on_model_output(indices, response, finish_reason, distance=info["distance_to_goal"],
                                     command_count=len(commands))
            if self.parse_failure:
                return None

        step = self.steps[self.cursor]
        self.command_index = step.command_index
        self.action_source = "fallback" if step.fallback else "model"
        return {"action": step.action_id}

    def confirm_action(self, episode_over):
        """Only include steps accepted by Habitat, never an overridden or pending command."""
        self.cursor += 1
        if episode_over or self.cursor == len(self.steps):
            self.cot_state.record_actions(self.steps[:self.cursor])


def resolve_vllm_urls(args):
    if args.vllm_base_url is not None:
        urls = [url.strip().rstrip("/") for url in args.vllm_base_url.split(",") if url.strip()]
        if not urls:
            raise ValueError("--vllm_base_url must contain at least one URL")
    else:
        if args.vllm_num_servers < 1:
            raise ValueError("--vllm_num_servers must be positive")
        host = args.vllm_host.strip().rstrip("/")
        parsed = urlsplit(host if "://" in host else "http://" + host)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.port or parsed.username:
            raise ValueError("--vllm_host must be a hostname, optionally prefixed with http:// or https://; use --vllm_base_url for full URLs")
        if not (1 <= args.vllm_port_start <= args.vllm_port_start + args.vllm_num_servers - 1 <= 65535):
            raise ValueError("vLLM ports must be between 1 and 65535")
        hostname = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        urls = [f"{parsed.scheme}://{hostname}:{args.vllm_port_start + i}/v1" for i in range(args.vllm_num_servers)]
    for url in urls:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid vLLM URL: {url}")
        _ = parsed.port  # validate port syntax/range
    return ",".join(urls)


def main():
    seed_all()
    parser = argparse.ArgumentParser()

    parser.add_argument("--exp-config",type=str,required=True,help="path to config yaml containing info about experiment")
    parser.add_argument("--split-num", type=int, required=True, help="maximum number of evaluation workers")
    parser.add_argument("--resolution-ratio",type=float,help="scale factor for observation images, in (0, 1]",default=1.0)
    parser.add_argument("--result-path",type=str,required=True,help="location to save results")
    parser.add_argument("--forward-distance", type=int, choices=(FORWARD_DISTANCE,), default=FORWARD_DISTANCE)
    parser.add_argument("--turn-angle", type=int, choices=(TURN_ANGLE,), default=TURN_ANGLE)
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="evaluate only the first N episodes (use a separate result directory)")
    renderer = parser.add_mutually_exclusive_group()
    renderer.add_argument("--cpu", action="store_true", help="use Mesa llvmpipe (configured by eval.sh)")
    renderer.add_argument("--sim-gpu-ids",
                          help="simulator GPU index per worker within CUDA_VISIBLE_DEVICES "
                               "(comma-separated, repeats allowed, shorter lists cycle)")
    # Accept the former no-op flag for existing launch commands; repetitions use pass-k.
    parser.add_argument("--num-generations",type=int,choices=(1,),help=argparse.SUPPRESS)
    parser.add_argument("--pass-k", type=int, default=1, help="run each trajectory k times")
    parser.add_argument("--vllm_base_url", type=str, default=None,
                        help="comma-separated full server URLs; overrides host/port options")
    parser.add_argument("--vllm_host", type=str, default="localhost",
                        help="vLLM server host")
    parser.add_argument("--vllm_port_start", type=int, default=22001,
                        help="starting port of vLLM servers")
    parser.add_argument("--vllm_num_servers", type=int, default=8,
                        help="number of vLLM servers (ports: port_start ~ port_start+num-1)")
    parser.add_argument("--vllm_model_name", type=str, default="qwen3vl")
    parser.add_argument("--policy-format", choices=("cot",), default="cot",
                        help="navigation prompt and response format")
    parser.add_argument("--cot-prompt-version", choices=(COT_PROMPT_VERSION,), default=COT_PROMPT_VERSION,
                        help=f"CoT prompt protocol, fixed to {COT_PROMPT_VERSION}")
    parser.add_argument("--max-completion-tokens", type=int, default=None,
                        help="maximum generated tokens per decision (default 1024)")
    add_artifact_args(parser)
    args = parser.parse_args()

    if args.sim_gpu_ids is not None:
        try:
            args.sim_gpu_ids = [int(value) for value in args.sim_gpu_ids.split(",")]
        except ValueError:
            parser.error("--sim-gpu-ids must contain comma-separated nonnegative integers")
        if min(args.sim_gpu_ids) < 0:
            parser.error("--sim-gpu-ids must contain nonnegative integers")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and (not visible or visible == "-1"
                or max(args.sim_gpu_ids) >= len(visible.split(","))):
            parser.error("--sim-gpu-ids must index the devices in CUDA_VISIBLE_DEVICES")
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    if args.max_completion_tokens is not None and args.max_completion_tokens <= 0:
        parser.error("--max-completion-tokens must be positive")
    try:
        vllm_base_url = resolve_vllm_urls(args)
    except ValueError as exc:
        parser.error(str(exc))
    for name in ("split_num", "pass_k"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    print(f"Using vLLM servers: {vllm_base_url}")
    print(f"CoT protocol: {COT_PROMPT_VERSION}")

    if not 0 < args.resolution_ratio <= 1:
        parser.error("--resolution-ratio must be in (0, 1]")
    with result_directory_lock(args.result_path):
        run_evaluation(args, vllm_base_url)


def exclude_unreachable_rxr_episodes(dataset):
    config = dataset.config
    if config.type != "R2RVLN-v1" or config.split != "val_unseen":
        return
    annotation_path = Path(config.data_path.format(split=config.split))
    # This digest identifies the RxR English guide annotations in the data manifest.
    annotation_sha256 = "47e4111691a3e1792a75f8a17a9bfc56fee5071208464880ac63d0b74ce85db5"
    if sha256(annotation_path.read_bytes()).hexdigest() != annotation_sha256:
        return

    # Each of these trajectories has three unreachable episodes in oLBMNvg9in8.
    unreachable_trajectory_ids = {
        "1011", "1291", "1680", "2073", "2242", "2265", "3136", "3803", "4148", "5247", "5602",
        "6975", "7085", "7598", "7665", "8334", "9156", "9206", "9318", "9558", "10363", "10646",
        "10738", "10884", "10996", "11226", "11327", "12970", "13523", "13557", "13686", "14574", "15754",
    }
    dataset.episodes = [
        episode for episode in dataset.episodes
        if Path(episode.scene_id).stem != "oLBMNvg9in8"
        or str(episode.trajectory_id) not in unreachable_trajectory_ids
    ]


def run_evaluation(args, vllm_base_url):
    config = get_config(args.exp_config)
    if abs(config.habitat.simulator.forward_step_size * 100 - args.forward_distance) > 1e-6:
        raise ValueError("--forward-distance (cm) must match simulator.forward_step_size (m)")
    if abs(config.habitat.simulator.turn_angle - args.turn_angle) > 1e-6:
        raise ValueError("--turn-angle must match simulator.turn_angle")
    if args.save_video:
        with habitat.config.read_write(config):
            config.habitat.task.measurements["top_down_map"] = TopDownMapMeasurementConfig()

    dataset = habitat.datasets.make_dataset(id_dataset=config.habitat.dataset.type, config=config.habitat.dataset)
    dataset.config = config.habitat.dataset
    exclude_unreachable_rxr_episodes(dataset)
    if getattr(args, "max_episodes", None) is not None:
        dataset.episodes = dataset.episodes[:args.max_episodes]
    num_episodes = len(dataset.episodes)
    if not num_episodes:
        raise ValueError("The configured dataset contains no episodes")
    episode_keys = [
        (ep.scene_id.split('/')[-2], str(ep.episode_id), ep.instruction.instruction_text)
        for ep in dataset.episodes
    ]
    trajectories = set(episode_keys)
    if len(trajectories) != num_episodes:
        raise ValueError("Dataset contains duplicate episode/instruction identities")
    required_metrics = tuple(name for name in ("path_length", "ndtw", "sdtw")
                             if name in config.habitat.task.measurements)
    done_rows = load_result_rows(args.result_path, pass_k=args.pass_k,
                                trajectories=trajectories, required_metrics=required_metrics)
    if any(row.get("cot_prompt_version") != COT_PROMPT_VERSION for row in done_rows.values()):
        raise ValueError(f"Existing results do not match {COT_PROMPT_VERSION}. Use a new result directory.")
    episode_id_counts = Counter(key[1] for key in episode_keys)
    pending = []
    for index in sorted(range(num_episodes), key=lambda i: dataset.episodes[i].scene_id):
        trial_ids = tuple(trial for trial in range(args.pass_k)
                          if (*episode_keys[index], trial, args.pass_k) not in done_rows)
        if trial_ids:
            key = episode_keys[index]
            artifact_group = ""
            if episode_id_counts[key[1]] > 1:
                artifact_group = "duplicates/" + sha256(json.dumps(key).encode("utf-8")).hexdigest()
            pending.append((index, trial_ids, artifact_group))

    target = num_episodes * args.pass_k
    workers = min(args.split_num, len(pending))
    print(f"Habitat workers: {workers}", flush=True)
    if workers:
        evaluate_pending(args, vllm_base_url, config, dataset, pending, workers, done_rows, target)

    rows = load_result_rows(args.result_path, pass_k=args.pass_k,
                            trajectories=trajectories, required_metrics=required_metrics)
    if len(rows) != target:
        raise RuntimeError(f"Expected {target} distinct complete records, found {len(rows)}; no summary was written")
    summary = summarize_results(rows.values(), args.pass_k)
    summary["cot_prompt_version"] = COT_PROMPT_VERSION
    print(json.dumps(summary, ensure_ascii=False))
    append_result(args.result_path, summary)


def stop_workers(processes):
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 5
    for process in processes:
        process.join(max(0, deadline - time.monotonic()))
        if process.is_alive():
            process.kill()
            process.join()


def evaluate_pending(args, vllm_base_url, config, dataset, pending, workers, done_rows, target):
    processes = []
    done_count = len(done_rows)
    succ_sum = sum(float(row["success"]) for row in done_rows.values())
    with mp.Manager() as manager:
        episode_queue = manager.Queue()
        result_queue = manager.Queue()
        for task in pending:
            episode_queue.put(task)
        for _ in range(workers):
            episode_queue.put(None)

        try:
            for i in range(workers):
                worker_config = config
                if args.cpu or args.sim_gpu_ids:
                    worker_config = deepcopy(config)
                    simulator = worker_config.habitat.simulator.habitat_sim_v0
                    with habitat.config.read_write(worker_config):
                        if args.cpu:
                            simulator.gpu_device_id = -1
                            simulator.gpu_gpu = False
                        else:
                            simulator.gpu_device_id = args.sim_gpu_ids[i % len(args.sim_gpu_ids)]
                process = mp.Process(target=evaluate_agent, daemon=True,
                                     args=(result_queue, vllm_base_url, worker_config, dataset, episode_queue, args))
                process.start()
                processes.append(process)

            with tqdm(total=target, initial=done_count, desc="Evaluating") as pbar:
                while True:
                    alive = [process for process in processes if process.is_alive()]
                    if alive and any(process.exitcode not in (None, 0) for process in processes):
                        stop_workers(alive)
                        alive = []
                    # Drain results already submitted by workers even after a failure.
                    try:
                        result = result_queue.get(timeout=1) if alive else result_queue.get_nowait()
                    except Empty:
                        if not alive:
                            break
                        continue
                    append_result(args.result_path, result.pop("result_row"))
                    done_count += 1
                    succ_sum += float(result["success"])
                    pbar.update(1)
                    pbar.set_postfix(sr=f"{succ_sum / done_count:.4f}", **result)
        finally:
            stop_workers(processes)

    failed_workers = [(p.pid, p.exitcode) for p in processes if p.exitcode != 0]
    if failed_workers or done_count != target:
        raise RuntimeError(
            f"Evaluation incomplete: {done_count}/{target} results; "
            f"failed workers (pid, exitcode): {failed_workers}. "
            "Completed episode rows are preserved for resume; no summary was written."
        )


def summarize_results(rows, pass_k):
    n_run = 0
    s_suc, s_spl, s_os, s_ne = 0.0, 0.0, 0.0, 0.0
    s_ndtw, n_ndtw = 0.0, 0
    s_sdtw, n_sdtw = 0.0, 0
    pl_vals = []
    step_vals = []
    traj_results = {}
    for item in rows:
        success = float(item["success"])
        spl = float(item["spl"])
        os_val = float(item["os"])
        ne = float(item["ne"])
        # Keep every run in core metrics, including nonfinite SPL and NE values.
        ndtw = float(item["ndtw"]) if item.get("ndtw") is not None else None
        ndtw = ndtw if ndtw is not None and np.isfinite(ndtw) else None
        sdtw = float(item["sdtw"]) if item.get("sdtw") is not None else None
        sdtw = sdtw if sdtw is not None and np.isfinite(sdtw) else None
        pl = float(item["path_length"]) if "path_length" in item else None
        if pl is not None and np.isfinite(pl):
            pl_vals.append(pl)
        if np.isfinite(float(item["steps"])):
            step_vals.append(float(item["steps"]))
        n_run += 1
        s_suc += success
        s_spl += spl
        s_os += os_val
        s_ne += ne
        if ndtw is not None and np.isfinite(ndtw):
            s_ndtw += ndtw
            n_ndtw += 1
        if sdtw is not None and np.isfinite(sdtw):
            s_sdtw += sdtw
            n_sdtw += 1
        traj_key = (item["scene_id"], str(item["episode_id"]), item["episode_instruction"])
        if traj_key not in traj_results:
            traj_results[traj_key] = {
                "pass_success": success,
                "pass_spl": spl,
                "pass_os": os_val,
                "pass_ne": ne,
                "pass_ndtw": ndtw,
                "pass_sdtw": sdtw,
            }
        else:
            traj_results[traj_key]["pass_success"] = max(traj_results[traj_key]["pass_success"], success)
            traj_results[traj_key]["pass_spl"] = max(traj_results[traj_key]["pass_spl"], spl)
            traj_results[traj_key]["pass_os"] = max(traj_results[traj_key]["pass_os"], os_val)
            traj_results[traj_key]["pass_ne"] = min(traj_results[traj_key]["pass_ne"], ne)
            if ndtw is not None:
                prev = traj_results[traj_key]["pass_ndtw"]
                traj_results[traj_key]["pass_ndtw"] = ndtw if prev is None else max(prev, ndtw)
            if sdtw is not None:
                prev = traj_results[traj_key]["pass_sdtw"]
                traj_results[traj_key]["pass_sdtw"] = sdtw if prev is None else max(prev, sdtw)

    n_traj = len(traj_results)
    if n_run and n_traj:
        pass_k_value = int(pass_k)
        pass_at_k_key = f"pass@{pass_k_value}"
        avg_k_key = f"avg{pass_k_value}"
        pass_suc = sum(v["pass_success"] for v in traj_results.values()) / n_traj
        pass_spl = sum(v["pass_spl"] for v in traj_results.values()) / n_traj
        pass_os = sum(v["pass_os"] for v in traj_results.values()) / n_traj
        pass_ne = sum(v["pass_ne"] for v in traj_results.values()) / n_traj
        ndtw_vals = [v["pass_ndtw"] for v in traj_results.values() if v["pass_ndtw"] is not None and np.isfinite(v["pass_ndtw"])]
        sdtw_vals = [v["pass_sdtw"] for v in traj_results.values() if v["pass_sdtw"] is not None and np.isfinite(v["pass_sdtw"])]
        avg_success = s_suc / n_run
        avg_spl = s_spl / n_run
        avg_os = s_os / n_run
        avg_ne = s_ne / n_run
        length_val = sum(pl_vals) / len(pl_vals) if pl_vals else None
        steps_avg = sum(step_vals) / len(step_vals) if step_vals else None
        summary = {
            "sucs_all": avg_success,
            "spls_all": avg_spl,
            "oss_all": avg_os,
            "ones_all": avg_ne,
            "length": length_val,
            "steps_avg": steps_avg,
            "pass_k": pass_k_value,
            pass_at_k_key: pass_suc,
            avg_k_key: avg_success,
            f"pass_spl@{pass_k_value}": pass_spl,
            f"pass_os@{pass_k_value}": pass_os,
            f"pass_ne@{pass_k_value}": pass_ne,
        }
        if n_ndtw:
            summary["ndtw"] = s_ndtw / n_ndtw
            summary[f"pass_ndtw@{pass_k_value}"] = sum(ndtw_vals) / len(ndtw_vals) if ndtw_vals else None
        if n_sdtw:
            summary["sdtw"] = s_sdtw / n_sdtw
            summary[f"pass_sdtw@{pass_k_value}"] = sum(sdtw_vals) / len(sdtw_vals) if sdtw_vals else None
    else:
        pass_k_value = int(pass_k)
        pass_at_k_key = f"pass@{pass_k_value}"
        avg_k_key = f"avg{pass_k_value}"
        summary = {
            "sucs_all": None,
            "spls_all": None,
            "oss_all": None,
            "ones_all": None,
            "length": None,
            "steps_avg": None,
            "pass_k": pass_k_value,
            pass_at_k_key: None,
            avg_k_key: None,
            f"pass_spl@{pass_k_value}": None,
            f"pass_os@{pass_k_value}": None,
            f"pass_ne@{pass_k_value}": None,
        }

    return summary

if __name__ == "__main__":
    main()
