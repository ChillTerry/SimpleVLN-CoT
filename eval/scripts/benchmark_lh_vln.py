"""Measure closed-loop four-GPU LH-VLN throughput and select a stable configuration."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, replace
import hashlib
from itertools import zip_longest
import json
import logging
from pathlib import Path
from random import Random
import re
import signal
import subprocess
import tempfile
import traceback

from run_lh_vln import (
    BASE_PORT, GPUS, LOG, RESULT_DIR, Configuration, cli_paths, gpu_query, handle_termination,
    replicas, result_directory_lock, run_evaluator,
)
from eval_lh_vln import CHECKPOINT_REVISION, STEP_BUDGET, episode_key, load_episode_list, load_episodes, save_json


BASELINE = Configuration(1, 1, 2048, 0.55, "eager")
SHORT_BUDGET = 128
SMOKE_EPISODES = {("batch_1", episode_id) for episode_id in ("episode_2", "episode_10", "episode_15", "episode_19")}
OOM = re.compile(r"out of memory|OutOfMemoryError|\bOOM\b", re.IGNORECASE)


def balanced_selection(episodes, per_robot):
    rng = Random(41)
    selections = []
    for robot in ("spot", "stretch"):
        grouped = defaultdict(list)
        for episode in episodes:
            if episode.robot == robot:
                grouped[episode.scene].append(episode)
        scenes = [grouped[scene] for scene in sorted(grouped)]
        rng.shuffle(scenes)
        for scene in scenes:
            rng.shuffle(scene)
        ordered = [episode for wave in zip_longest(*scenes) for episode in wave if episode is not None]
        if len(ordered) < per_robot:
            raise ValueError(f"Need {per_robot} {robot} episodes for the benchmark")
        selections.append(ordered[:per_robot])
    return [episode for pair in zip(*selections) for episode in pair]


def episode_list(path, expected, episodes):
    if path.exists():
        if load_episode_list(path, episodes) != expected:
            raise ValueError(f"Episode list {path} differs from the fixed benchmark selection")
    else:
        save_json(path, [dict(batch=ep.batch, episode_id=ep.episode_id, robot=ep.robot, scene=ep.scene)
                         for ep in expected])
    return path


def trial_name(config):
    return (f"w{config.workers_per_gpu}-t{config.max_num_batched_tokens}-"
            f"m{round(config.gpu_memory_utilization * 100):03d}-{config.execution_mode}")


def trial_inputs(config, budget, selected, warmup):
    return {"config": asdict(config), "gpus": list(GPUS), "base_port": BASE_PORT, "dtype": "bfloat16",
            "checkpoint_revision": CHECKPOINT_REVISION, "step_budget": budget,
            "episode_list_sha256": hashlib.sha256(selected.read_bytes()).hexdigest(),
            "warmup_list_sha256": hashlib.sha256(warmup.read_bytes()).hexdigest()}


def peak_memory(path):
    peaks = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for row in csv.reader(stream):
                if len(row) != 3 or not all(value.strip().isdigit() for value in row[1:]):
                    continue
                gpu, used = map(int, row[1:])
                peaks[gpu] = max(peaks.get(gpu, 0), used)
    return peaks


def service_errors(directory, mode):
    errors = []
    server_logs = sorted(directory.rglob("server_gpu*.log"))
    for log in server_logs:
        with log.open(encoding="utf-8", errors="replace") as stream:
            first_oom = next((line.strip() for line in stream if OOM.search(line)), None)
        if first_oom:
            errors.append({"kind": "oom", "detail": f"{log}: {first_oom}"})
        if mode == "cuda_graph" and "Graph capturing finished" not in log.read_text(errors="replace"):
            errors.append({"kind": "cuda_graph", "detail": f"Missing CUDA Graph capture in {log}"})
    return errors


def measure(directory, config, budget, selected, warmup, args):
    directory.mkdir(parents=True, exist_ok=True)
    inputs = trial_inputs(config, budget, selected, warmup)
    inputs_path = directory / "trial_inputs.json"
    if inputs_path.exists() and json.loads(inputs_path.read_text()) != inputs:
        raise ValueError(f"Mismatched benchmark invocation in {directory}")
    save_json(inputs_path, inputs)
    status_path = directory / "exit.status"
    error_path = directory / "launch_error.log"
    if status_path.is_file():
        status = int(status_path.read_text())
    else:
        LOG.info("Measuring %s with a %d-step budget", directory.relative_to(args.result_dir), budget)
        try:
            service_dir = Path(tempfile.mkdtemp(prefix="replicas.", dir=directory))
            with replicas(config, service_dir):
                with (directory / "gpu_memory.csv").open("w", encoding="utf-8") as stream:
                    sampler = subprocess.Popen([*gpu_query("timestamp,index,memory.used"), "--loop-ms=500"],
                                               stdout=stream)
                    try:
                        status = run_evaluator(config, directory, args.hm3d_root, args.episode_archive,
                                               directory / "console.log", "--episode-list", str(selected),
                                               "--warmup-list", str(warmup), "--benchmark-steps", str(budget))
                    finally:
                        sampler.terminate()
                        sampler.wait(timeout=5)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            LOG.exception("Trial failed in %s", directory)
            error_path.write_text(traceback.format_exc(), encoding="utf-8")
            status = 1
        status_path.write_text(f"{status}\n", encoding="utf-8")

    report_path = directory / "throughput.json"
    metrics = json.loads(report_path.read_text()) if report_path.is_file() else {}
    errors = metrics.get("errors", []) + service_errors(directory, config.execution_mode)
    if error_path.is_file():
        errors.append({"kind": "launch", "detail": error_path.read_text()})
    peaks = peak_memory(directory / "gpu_memory.csv")
    expected = len(json.loads(selected.read_text()))
    if status != 0 and not errors:
        errors.append({"kind": "evaluation_status", "detail": f"Evaluator exited with status {status}"})
    if status == 0 and set(peaks) != set(GPUS):
        errors.append({"kind": "gpu_memory", "detail": "Missing memory samples for one or more GPUs"})
    eligible = (status == 0 and not errors and set(peaks) == set(GPUS)
                and metrics.get("episodes_completed") == expected
                and len(metrics.get("episodes_per_worker", {})) == config.workers_per_gpu * len(GPUS)
                and metrics.get("successful_inference_requests", 0) > 0)
    result = {**metrics, **inputs, "gpu_peak_memory_mib": peaks, "errors": errors,
              "exit_status": status, "stable": eligible, "directory": str(directory)}
    save_json(directory / "trial.json", result)
    return result


def write_comparisons(root, trials):
    save_json(root / "comparison.json", trials)
    fields = ["phase", "round", "workers_per_gpu", "max_num_seqs", "max_num_batched_tokens",
              "gpu_memory_utilization", "execution_mode", "stable", "episodes_completed", "closed_loop_steps",
              "elapsed_seconds", "steps_per_second", "requests_per_second", "p95_request_latency_seconds",
              *(f"gpu{gpu}_peak_mib" for gpu in GPUS), "error_count", "directory"]
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for trial in trials:
            writer.writerow({**trial, **trial["config"], "error_count": len(trial["errors"]),
                             **{f"gpu{gpu}_peak_mib": peak for gpu, peak in trial["gpu_peak_memory_mib"].items()}})


def fastest(trials):
    stable = [trial for trial in trials if trial["stable"]]
    return max(stable, key=lambda trial: trial["steps_per_second"], default=None)


def full_comparison(config, trials):
    stable = all(trial["stable"] for trial in trials)
    return {"config": asdict(config), "stable": stable, "runs": len(trials),
            "steps_per_second": (sum(trial["closed_loop_steps"] for trial in trials) /
                                 sum(trial["elapsed_seconds"] for trial in trials)) if stable else None,
            "peak_memory_mib": max(peak for trial in trials for peak in trial["gpu_peak_memory_mib"].values())
            if stable else None,
            "p95_request_latency_seconds": max(trial["p95_request_latency_seconds"] for trial in trials)
            if stable else None}


def run_benchmarks(args):
    root = args.result_dir
    episodes = load_episodes(args.episode_archive)
    candidates = [ep for ep in episodes if episode_key(ep) not in SMOKE_EPISODES]
    short = balanced_selection(candidates, 32)
    warmup = balanced_selection([ep for ep in candidates if ep not in short], 2)
    selected = episode_list(root / "short_episodes.json", short, episodes)
    warmup_path = episode_list(root / "warmup_episodes.json", warmup, episodes)
    trials = []
    short_results = {}

    def trial(config, phase="short", repeat=1, sample=selected):
        folder = phase if phase == "short" else f"{phase}/round_{repeat}"
        result = measure(root / folder / trial_name(config), config,
                         SHORT_BUDGET if phase == "short" else STEP_BUDGET, sample, warmup_path, args)
        result.update(phase=phase, round=repeat)
        trials.append(result)
        write_comparisons(root, trials)
        LOG.info("%s %s yielded %.2f steps/s, stable=%s", phase, trial_name(config),
                 result.get("steps_per_second", 0), result["stable"])
        return result

    def short_trial(config):
        if config not in short_results:
            short_results[config] = trial(config)
        return short_results[config]

    short_trial(BASELINE)
    concurrency = [short_trial(replace(BASELINE, workers_per_gpu=workers, max_num_seqs=workers,
                                       max_num_batched_tokens=8192)) for workers in (2, 4, 8)]
    four, eight = concurrency[1:]
    if four["stable"] and eight["stable"] and eight["steps_per_second"] > 1.05 * four["steps_per_second"]:
        concurrency += [short_trial(replace(BASELINE, workers_per_gpu=workers, max_num_seqs=workers,
                                            max_num_batched_tokens=8192)) for workers in (12, 16)]
    best_concurrency = fastest([short_results[BASELINE], *concurrency])
    if best_concurrency is None:
        raise RuntimeError("No stable concurrency configuration")
    at_concurrency = Configuration(**best_concurrency["config"])
    token_trials = [short_trial(replace(at_concurrency, max_num_batched_tokens=tokens))
                    for tokens in (8192, 16384, 32768)]
    best_token_trial = fastest(token_trials)
    if best_token_trial is not None:
        at_tokens = Configuration(**best_token_trial["config"])
        short_trial(replace(at_tokens, gpu_memory_utilization=0.65))
        for memory in (0.55, 0.65):
            short_trial(replace(at_tokens, gpu_memory_utilization=memory, execution_mode="cuda_graph"))

    ranked = sorted((item for item in short_results.items() if item[1]["stable"]),
                    key=lambda item: -item[1]["steps_per_second"])
    if len(ranked) < 2:
        raise RuntimeError("Need two stable short trials for the full-budget comparison")
    finalists = [config for config, _ in ranked[:2]]
    full_count = max(16, len(GPUS) * max(config.workers_per_gpu for config in finalists))
    full_sample = episode_list(root / "full_episodes.json", short[:full_count], episodes)
    full_results = {config: [trial(config, "full", sample=full_sample)] for config in finalists}
    initial = [rows[0] for rows in full_results.values()]
    if all(row["stable"] for row in initial):
        low, high = sorted(row["steps_per_second"] for row in initial)
        if high > 1.05 * low:
            for config, rows in full_results.items():
                rows.append(trial(config, "full", repeat=2, sample=full_sample))
    compared = [full_comparison(config, rows) for config, rows in full_results.items()]
    stable = [row for row in compared if row["stable"]]
    if not stable:
        raise RuntimeError("Both full-budget configurations failed stability checks")
    maximum = max(row["steps_per_second"] for row in stable)
    selected_result = min((row for row in stable if row["steps_per_second"] >= 0.95 * maximum),
                          key=lambda row: (row["peak_memory_mib"], row["p95_request_latency_seconds"],
                                           -row["steps_per_second"]))
    save_json(root / "selection.json", {"winner": selected_result, "fastest_stable_steps_per_second": maximum,
                                        "full_budget_comparison": compared, "full_episode_count": full_count})
    LOG.info("Selected %s at %.2f steps/s, %.1f%% of fastest stable full-budget throughput",
             selected_result["config"], selected_result["steps_per_second"],
             100 * selected_result["steps_per_second"] / maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli_paths(parser)
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR / "benchmark")
    args = parser.parse_args()
    args.result_dir = args.result_dir.resolve()
    args.hm3d_root = args.hm3d_root.resolve()
    args.episode_archive = args.episode_archive.resolve()
    if args.result_dir == RESULT_DIR:
        parser.error("Use a benchmark directory separate from official results")
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    signal.signal(signal.SIGTERM, handle_termination)
    with result_directory_lock(RESULT_DIR / "vllm"), result_directory_lock(args.result_dir):
        run_benchmarks(args)


if __name__ == "__main__":
    main()
