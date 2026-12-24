# SimpleVLN Reinforcement Learning

SimpleVLN uses full navigation episodes for online reinforcement learning. DAPO
filters groups with identical trajectory rewards and samples more episode groups
to fill the training batch.

Run the commands below from the `RL/` directory.

## Installation

### GPU Training Environment

Use a dedicated training environment. Install compatible CUDA builds of PyTorch
and vLLM and a Transformers version that supports the selected backbone.
Qwen3.5 also needs compatible `flash-linear-attention` and `causal-conv1d`
kernels. Its presets use padded attention by default.
[vLLM GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) ·
[veRL installation guide](https://verl.readthedocs.io/en/latest/start/install.html)

With the GPU environment active, install this checkout and the recipe dependencies.

```bash
uv pip install -e . -r recipe/vln_simplevln/requirements.txt
```

### PPU Training Environment

Start with a vendor environment containing matching PyTorch, vLLM,
FlashAttention, NumPy, and PPU SDK builds. A previously used setup had PPU
2.1.0 builds of PyTorch 2.10.0 and vLLM 0.23.0 with the CUDA 13.0 SDK. For
Qwen3-VL, the vendor's 25.11 image with vLLM 0.10.2 needs an upgrade.
[Alibaba Cloud PPU release notes](https://help.aliyun.com/zh/document_detail/2998453.html)

Load the SDK in the shell that will start Ray and run training. Install veRL
and the recipe into the vendor environment with constraints that preserve the
installed vendor builds.

```bash
export PYTHON=/path/to/vendor-env/bin/python
export PPU_SDK=/path/to/vendor-sdk
source recipe/vln_simplevln/ppu_env.sh

ppu_constraints=$(mktemp)
uv pip freeze --python "$PYTHON" --exclude-editable --exclude verl > "$ppu_constraints" &&
  uv pip install --python "$PYTHON" --constraint "$ppu_constraints" \
    -e . -r recipe/vln_simplevln/requirements.txt
rm -- "$ppu_constraints"
```

The helper selects the vendor Python and SDK tools, sets the dynamic library
paths, and sets the PPU vLLM and communication environment. When using
`NCCL_SOCKET_IFNAME`, select the interface that owns the Ray node IP.

### CPU Habitat

Use a separate Habitat Python environment. On Linux x86-64, the installer uses
conda or micromamba and `uv` to install Python 3.9, headless Habitat-Sim 0.3.3,
Habitat-Lab 0.3.3, NumPy 1.26.4, and OpenCV 4.11.0.86.
[Habitat-Sim headless installation](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/README.md#recommended-conda-packages)

```bash
# Mesa and OpenCV host packages for Ubuntu 24.04
sudo apt-get install libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 libglib2.0-0t64

bash recipe/vln_simplevln/env_server/install_cpu_habitat.sh /path/to/simplevln-habitat
export HABITAT_PYTHON=/path/to/simplevln-habitat/bin/python
```

Set `CONDA_EXE` to choose the conda or micromamba executable. Set
`HABITAT_LAB_WHEEL` to install a local Habitat-Lab 0.3.3 wheel.

## Training Data

Set the same absolute `TRAIN_FILE` in the training shell and in each Habitat
service shell. On each Habitat node, set `VLN_SCENE_ROOT` to the directory
containing `mp3d/` and `hm3d/train/`. Habitat routes each episode by
`(scene_id, episode_id)` and uses the instruction to resolve shared keys.

```bash
export VLN_SCENE_ROOT=/path/to/scene_datasets
```

### Without Subgoal Data

Use the released `manifests/vln_train.parquet` or build an episode manifest
from Habitat annotations. The default reward for this data is terminal success.
[SimpleVLN RL data release](https://huggingface.co/datasets/honglyhly/SimpleVLN_RL_Data)

```bash
export TRAIN_FILE=/path/to/release_rl_data/manifests/vln_train.parquet
```

For your own data, point a YAML `datasets` map at the source episode JSON or
JSON.gz files. Set each entry's `data_path` and, if the path uses `{split}`,
its `split`.

```bash
export TRAIN_FILE=/path/to/custom-episodes.parquet
python -m recipe.vln_simplevln.make_manifest \
  --config /path/to/custom-sources.yaml --output "$TRAIN_FILE"
```

### With Subgoal Data

Use a segmented episode manifest containing `episode`, `sub_instructions`,
and `sub_paths`. The two segment lists must correspond, and the
sub-instructions must reconstruct the episode instruction. Use the segmented
Parquet directly so Habitat can load the annotated intermediate endpoints.

```bash
export TRAIN_FILE=/path/to/vln_train_r2r_rxr_segmented.parquet
```

CoT adds 0.5 times the fraction of verified intermediate endpoints to
terminal success. Habitat verifies an endpoint when the model switches away
from its aligned subgoal at a geodesic distance under 1.5 m. Optional shaping
adds `VLN_PROGRESS_COEF * oracle_success`.
[Reward implementation](reward.py)

## Environment Service

Start Habitat in a separate shell with `HABITAT_PYTHON`, `TRAIN_FILE`, and
`VLN_SCENE_ROOT` set. Each worker serves one active episode. Choose
`HABITAT_WORKERS` for the available rendering resources. The four-GPU example uses 48 CPU workers. Set the pool size at least as large as the rollout window.

The examples bind to `127.0.0.1:8002`, the default rollout endpoint. For a
shared remote service, bind to a reachable interface and set
`VLN_ENV_SERVER_URL=http://ENV_HOST:8002` in the training shell. Before
starting training, use `curl -fsS http://127.0.0.1:8002/stats` to check
that the free-worker count matches the pool size and unhealthy workers are zero.
Idle sessions expire after 1,800 seconds by default, configurable through
`--session-ttl-sec`.

### GPU Habitat Worker

Use a headless Habitat 0.3.3 environment with GPU EGL rendering available.
Set `HABITAT_GPU_IDS` to the devices reserved for rendering. Habitat assigns
these IDs to worker processes in round-robin order.

```bash
export HABITAT_GPU_IDS=0,1,2,3
export HABITAT_WORKERS=48
"$HABITAT_PYTHON" -m recipe.vln_simplevln.env_server.launch \
  --config recipe/vln_simplevln/config/vln_datasets.yaml \
  --host 127.0.0.1 --port 8002 --pool-size "$HABITAT_WORKERS" --gpu-ids "$HABITAT_GPU_IDS"
```

### CPU Habitat Worker

Use the CPU Habitat environment and Mesa llvmpipe. `--cpu` configures
software rendering and sets `VLN_SIM_GPU_DEVICE_ID=-1`. For a custom
Habitat config, set `habitat.simulator.habitat_sim_v0.gpu_device_id=-1` and
`gpu_gpu=false`. The startup log should show `Renderer: llvmpipe`.

```bash
export HABITAT_WORKERS=48
env -u LD_LIBRARY_PATH -u LD_PRELOAD LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$HABITAT_PYTHON" -m recipe.vln_simplevln.env_server.launch \
  --config recipe/vln_simplevln/config/vln_datasets.yaml \
  --host 127.0.0.1 --port 8002 --pool-size "$HABITAT_WORKERS" --cpu
```

## Training

Start Habitat first. In the training shell, activate the GPU environment or
load the PPU environment. Export the same `TRAIN_FILE` used by Habitat. Set
`CUDA_VISIBLE_DEVICES` to your allocated device IDs before starting Ray.
Ray and the training launcher both use that device list.
[PPU environment setup](#ppu-training-environment)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
IFS=, read -r -a training_devices <<< "$CUDA_VISIBLE_DEVICES"

export RAY_TMPDIR="${RAY_LOG_DIR:-${RAY_TMPDIR:-/data/simplevln-ray}}"
bash recipe/vln_simplevln/start_ray.sh --port=6380 --num-gpus="${#training_devices[@]}"
export RAY_ADDRESS=127.0.0.1:6380
```

Both training launchers connect to existing Ray through `RAY_ADDRESS`,
which defaults to `auto`. At Ray startup, `RAY_LOG_DIR` sets the Ray
temporary root and `RAY_SPILL_DIR` sets the object-spill directory
(default `${RAY_TMPDIR}/spill`). The disk-usage threshold is
`RAY_LOCAL_FS_CAPACITY_THRESHOLD` (default `0.99`).

The launchers infer `NGPUS` from `CUDA_VISIBLE_DEVICES` and default FSDP to
all selected devices. Single-node Qwen3-VL-4B GPU training defaults to TP 1,
12 active CPU Habitat workers per GPU, and a matching rollout window and
agent count. PPU training keeps TP 1 and six workers per device.
Set `ROLLOUT_WINDOW` and `NUM_WORKERS` explicitly for smaller pools.

Actor and old-log-prob micro-batches default to 4 rows per GPU, measured
with LoRA on four 48 GiB RTX 5880 cards. Set `PPO_MICRO_BATCH_SIZE` and
`LOG_PROB_MICRO` to smaller values for memory-constrained runs or longer
contexts. The GPU profile uses 80% vLLM memory utilization, CUDA graphs, async
scheduling, prefix caching and chunked prefill. Each replica admits 16
sequences and up to 16,384 context and batched tokens. CoT prompt and
response limits remain 8,192 and 1,024. Use `GPU_MEM_UTIL`, `ROLLOUT_TP`,
`MAX_MODEL_LEN` or explicit Hydra options for overrides. For four devices
start the CPU Habitat command above before the training launcher.

The training and PPO mini-batch defaults start at 32 and adjust to the closest
valid sizes for the selected devices. Explicit values must satisfy the
device and micro-batch divisibility checks. The generation batch defaults
to 48 episode groups, with 8 trajectories sampled per group. Use
`DRY_RUN=1` with any command below to inspect the resolved Hydra command.
Append individual Hydra options such as `trainer.total_training_steps=20`.

<details>
<summary>Multi-node presets and training options</summary>

The multi-node GPU presets use [run_dapo.sh](run_dapo.sh) and default to
four nodes with eight GPUs each. Start Ray on the cluster and run the
training launcher once on the head node.
[Ray cluster guide](https://docs.ray.io/en/latest/cluster/vms/user-guides/launching-clusters/on-premises.html)

| Preset | Actor micro-batch per GPU | Log-prob micro-batch per GPU | Remove padding |
|---|---:|---:|---|
| `run_dapo_4node_qwen3vl_4b.sh` | 16 | 32 | True |
| `run_dapo_4node_qwen3vl_8b.sh` | 16 | 32 | True |
| `run_dapo_4node_qwen35_4b.sh` | 4 | 8 | False |
| `run_dapo_4node_qwen35_9b.sh` | 2 | 4 | False |

`FILTER_GROUPS_ENABLE=False` disables dynamic group filtering.
A positive `FILTER_MAX_GEN` caps generation batches per update. At the
cap, the trainer uses the useful groups collected so far. Zero leaves
the cap disabled. At the end of the final data epoch, remaining useful
groups form a partial update and the trainer saves the last model update
when checkpointing is enabled.

Training defaults to 40 steps or 20 epochs, whichever comes first.
The default checkpoint interval is 5 steps. KL loss and KL-in-reward are
disabled by default. Rollouts allow up to 64 model decisions and 200 atomic
steps with 90° RGB observations, 0.25 m forward steps, and 15° turns.

Validation is disabled by default. To enable it, set `VAL_FILE` to a
separate dataset, serve its episode keys, and set the trainer validation
options. Validation reports one result per episode and stops on failure.
Use `trainer.val_only=True` to run validation by itself.

`MODEL_PATH`, `TRAIN_FILE`, `VAL_FILE`, `AGENT_CFG`, `CKPT_DIR`, and
`LOG_FILE` configure file locations. Logging defaults to `console`.
Use `LOGGER=console,wandb` to add an installed W&B tracker.

</details>

### CoT

All training presets and the standalone rollout use the
[`simplevln_subgoals_summary_v3` SFT protocol](../../../sft/README.md#inputs).
The first reply supplies a YAML plan. Later requests include one line per
executed decision and the latest usable state summary. The reward tracker
reads the full state separately. Rollout executes the first two commands
of a valid reply. If the third command is `stop`, it executes immediately
after both commands. Any other third command is discarded before expansion.
`Executed actions` records only the steps Habitat confirms, preserving the
boundaries of adjacent commands even when they move in the same direction.

The launchers require `POLICY_FORMAT=cot` and
`COT_PROMPT_VERSION=simplevln_subgoals_summary_v3` when set. Both can be
omitted. Default experiment names end in `_cot_simplevln_subgoals_summary_v3`.
The prompt and response budgets are 8,192 and 1,024 tokens per decision.

#### GPU

```bash
MODEL_PATH=/path/to/qwen3-vl-4b-cot-checkpoint \
  bash recipe/vln_simplevln/run_dapo_1node_qwen3vl_4b_gpu.sh
```

#### PPU

```bash
MODEL_PATH=/path/to/qwen3-vl-4b-cot-checkpoint \
  bash recipe/vln_simplevln/run_dapo_1node_qwen3vl_4b_ppu.sh
```

## Checkpoints

Checkpoints are saved under `checkpoints/<project>/<experiment>/`; logs under
`logs/<experiment>.log`. Set `PROJECT` and `EXPERIMENT` to distinguish runs.
The trainer resumes from a compatible existing checkpoint when available.
Keep `data.pt` and `vln_progress.json` with the actor checkpoint. They
preserve the data cursor and epoch separately from the optimizer step count.
Training resume checks the protocol name and data checksum. Use the same
training data and batch configuration when resuming. For a new experiment,
select a matching SFT model with `MODEL_PATH` and a fresh `EXPERIMENT`.

Export an FSDP actor checkpoint to Hugging Face format:

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir checkpoints/simplevln-dapo/qwen3vl_4b_1node_4gpu_bs32_n8_cot_simplevln_subgoals_summary_v3/global_step_5/actor \
  --target_dir outputs/hf-checkpoint
```

## Verification

Run the recipe's CPU tests in the training environment:

```bash
uv pip install -r requirements-test.txt
PYTHONDONTWRITEBYTECODE=1 python -m pytest recipe/vln_simplevln/tests -q
```

They cover launcher options, dataset identity, action limits, HTTP failures,
session ownership, worker cleanup, validation alignment, and training batch layout.
They also exercise epoch limits, checkpoint retention, and resume behavior using
the actual verl checkpoint functions and a stateful dataloader. Runtime tests
check entrypoint imports and patch installation in a fresh process. These tests
require the training dependencies and are skipped if those dependencies are absent.
Tests use simulated workers and do not start Habitat, a Ray cluster, or a model.
Use the [standalone rollout tool](rollout_smoke.py) for
an actual environment/model check; its command-line options are shown with
`python -m recipe.vln_simplevln.rollout_smoke --help`.
