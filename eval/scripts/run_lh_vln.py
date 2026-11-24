"""Start and supervise the four local LH-VLN replicas and evaluator."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import csv
import logging
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/vln"))
from eval_lh_vln import CHECKPOINT_REVISION, MODEL, RESULT_DIR, load_episodes, read_result, result_path, save_json
from result_store import result_directory_lock


GPUS = (0, 1, 2, 3)
GPU_LIST = ",".join(map(str, GPUS))
BASE_PORT = 22001
DEFAULT_HM3D = ROOT / "data/LHPR-VLN/hm3d"
DEFAULT_ARCHIVE = DEFAULT_HM3D.parent / "episode_task.zip"
MODEL_PATH = ROOT / "models" / f"{MODEL}_vllm"
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Configuration:
    workers_per_gpu: int
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    execution_mode: str

    def __post_init__(self):
        if min(self.workers_per_gpu, self.max_num_seqs, self.max_num_batched_tokens) <= 0:
            raise ValueError("Workers, sequences and batched tokens must be positive")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("GPU_MEMORY_UTILIZATION must be in (0, 1]")
        if self.execution_mode not in ("eager", "cuda_graph"):
            raise ValueError("EXECUTION_MODE must be eager or cuda_graph")

    def server_arguments(self):
        args = ["--host", "127.0.0.1", "--dtype", "bfloat16", "--max-model-len", "8192",
                "--max-num-seqs", str(self.max_num_seqs), "--max-num-batched-tokens",
                str(self.max_num_batched_tokens), "--limit-mm-per-prompt",
                '{"image":{"count":9,"width":512,"height":512},"video":0}']
        if self.execution_mode == "eager":
            args.append("--enforce-eager")
        return args


def base_environment():
    return {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": GPU_LIST,
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def gpu_query(fields):
    return ["nvidia-smi", "-i", GPU_LIST, f"--query-gpu={fields}", "--format=csv,noheader,nounits"]


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def wait_for_memory_release(seconds):
    deadline = time.monotonic() + seconds
    while True:
        report = subprocess.check_output(gpu_query("index,memory.used"), text=True, timeout=10)
        if all(int(used) <= 512 for _, used in csv.reader(report.splitlines())):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)


def healthy(port, opener):
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def serving_bin():
    override = os.environ.get("VLLM_BIN_DIR")
    local = ROOT / "data/envs/vllm/bin"
    if override:
        path = Path(override).resolve()
    elif (local / "vllm").is_file():
        path = local
    else:
        executable = shutil.which("vllm")
        if executable is None:
            raise FileNotFoundError("vllm not found, set VLLM_BIN_DIR to its environment's bin directory")
        path = Path(executable).resolve().parent
    if not (path / "vllm").is_file():
        raise FileNotFoundError(path / "vllm")
    return path


@contextmanager
def replicas(config, log_dir):
    """Launch all four independent service groups in parallel and reap them on exit."""
    log_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = serving_bin()
    env = {**base_environment(), "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
           "PYTHON": str(bin_dir / "python") if (bin_dir / "python").is_file() else sys.executable,
           "MODEL_PATH": str(MODEL_PATH), "MODEL_NAME": MODEL, "VLLM_NO_USAGE_STATS": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "GPU_MEMORY_UTILIZATION": str(config.gpu_memory_utilization)}
    ports = dict(zip(GPUS, range(BASE_PORT, BASE_PORT + len(GPUS))))
    for port in ports.values():
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    launches = {}
    try:
        for gpu, port in ports.items():
            gpu_logs = log_dir / f"gpu{gpu}"
            with (log_dir / f"serve_gpu{gpu}.log").open("w", encoding="utf-8") as stream:
                launches[gpu] = subprocess.Popen(
                    ["bash", str(ROOT / "eval/scripts/serve_vllm.sh"), "1", "1", *config.server_arguments()],
                    cwd=ROOT, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu), "BASE_PORT": str(port),
                                   "LOG_DIR": str(gpu_logs)},
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                )
        for gpu, process in launches.items():
            try:
                status = process.wait(timeout=int(env.get("STARTUP_TIMEOUT", "1800")) + 15)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"GPU {gpu} vLLM readiness timed out, check {log_dir}") from exc
            if status:
                raise RuntimeError(f"GPU {gpu} vLLM startup exited with status {status}, check {log_dir}")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        processes = {}
        for gpu, port in ports.items():
            if not healthy(port, opener):
                raise RuntimeError(f"GPU {gpu} replica is unavailable at 127.0.0.1:{port}")
            pidfile, = (log_dir / f"gpu{gpu}").glob("run.*/server.pids")
            pid = int(pidfile.read_text(encoding="utf-8").strip())
            processes[gpu] = {"api_pid": pid, "port": port, "log_dir": str(pidfile.parent)}
        save_json(log_dir / "replicas.json", processes)
        LOG.info("Four replicas ready on 127.0.0.1:%d–%d, logs %s", BASE_PORT, max(ports.values()), log_dir)
        yield
    finally:
        for process in launches.values():
            signal_group(process, signal.SIGTERM)
        if launches and not wait_for_memory_release(15):
            for process in launches.values():
                signal_group(process, signal.SIGKILL)
            if not wait_for_memory_release(10):
                LOG.error("GPU 0–3 still have more than 512 MiB allocated after stopping the replicas")
        for process in launches.values():
            process.wait(timeout=5)


def evaluator_command(result_dir, hm3d_root, archive):
    return [sys.executable, "-u", str(ROOT / "eval/vln/eval_lh_vln.py"), "--result-dir", str(result_dir),
            "--hm3d-root", str(hm3d_root), "--episode-archive", str(archive)]


def run_evaluator(config, result_dir, hm3d_root, archive, logfile, *extra_args):
    command = evaluator_command(result_dir, hm3d_root, archive)
    command += ["--sim-gpu-ids", GPU_LIST, "--vllm-port-start", str(BASE_PORT),
                "--workers-per-gpu", str(config.workers_per_gpu), *extra_args]
    with logfile.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=base_environment(), stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        misses = dict.fromkeys(range(BASE_PORT, BASE_PORT + len(GPUS)), 0)
        try:
            while True:
                try:
                    return process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    for port in misses:
                        misses[port] = 0 if healthy(port, opener) else misses[port] + 1
                        if misses[port] == 3:
                            raise RuntimeError(f"Replica on port {port} failed three consecutive health checks")
        finally:
            signal_group(process, signal.SIGTERM)
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    signal_group(process, signal.SIGKILL)
                    process.wait()


def run_official(config, args):
    subprocess.run([sys.executable, str(ROOT / "eval/scripts/prepare_lh_vln_checkpoint.py")], cwd=ROOT, check=True)
    subprocess.run([*evaluator_command(args.result_dir, args.hm3d_root, args.episode_archive), "--check-only"],
                   cwd=ROOT, check=True)
    episodes = load_episodes(args.episode_archive)
    if all(read_result(result_path(args.result_dir, episode), episode, MODEL) is not None for episode in episodes):
        return subprocess.call(evaluator_command(args.result_dir, args.hm3d_root, args.episode_archive), cwd=ROOT)

    (args.result_dir / "vllm").mkdir(parents=True, exist_ok=True)
    pid_path = args.result_dir / "run.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    save_json(args.result_dir / "run_config.json", {**asdict(config), "pid": os.getpid(), "gpus": list(GPUS),
                                                     "base_port": BASE_PORT, "dtype": "bfloat16",
                                                     "checkpoint_revision": CHECKPOINT_REVISION})
    for attempt in range(1, args.max_attempts + 1):
        log_dir = Path(tempfile.mkdtemp(prefix=f"attempt_{attempt}.", dir=args.result_dir / "vllm"))
        LOG.info("Evaluation attempt %d/%d, logs %s", attempt, args.max_attempts, log_dir)
        try:
            with replicas(config, log_dir):
                status = run_evaluator(config, args.result_dir, args.hm3d_root, args.episode_archive,
                                       log_dir / "evaluator.log")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            LOG.exception("Replica or evaluator infrastructure failed")
            status = 1
        if status == 0:
            LOG.info("All episodes complete. Summary %s", args.result_dir / "summary.json")
            return 0
        if attempt < args.max_attempts:
            LOG.warning("Resuming pending episodes with the same configuration after status %d", status)
    return status


def cli_paths(parser):
    parser.add_argument("--hm3d-root", type=Path, default=DEFAULT_HM3D)
    parser.add_argument("--episode-archive", type=Path, default=DEFAULT_ARCHIVE)


def handle_termination(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli_paths(parser)
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()
    args.result_dir = args.result_dir.resolve()
    args.hm3d_root = args.hm3d_root.resolve()
    args.episode_archive = args.episode_archive.resolve()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    try:
        config = Configuration(int(os.environ["WORKERS_PER_GPU"]), int(os.environ["MAX_NUM_SEQS"]),
                               int(os.environ["MAX_NUM_BATCHED_TOKENS"]), float(os.environ["GPU_MEMORY_UTILIZATION"]),
                               os.environ["EXECUTION_MODE"])
    except (KeyError, ValueError) as exc:
        parser.error(f"Invalid launcher configuration ({exc})")
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    signal.signal(signal.SIGTERM, handle_termination)
    with result_directory_lock(RESULT_DIR / "vllm"):
        return run_official(config, args)


if __name__ == "__main__":
    raise SystemExit(main())
