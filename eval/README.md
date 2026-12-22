# SimpleVLN Evaluation

Evaluation suite for **SimpleVLN** on the **R2R-CE**, **RxR-CE**, and **LHPR-VLN**
unseen benchmarks. Habitat provides the simulation environment, and vLLM serves the
SimpleVLN policy through an OpenAI-compatible API. The evaluation pipeline
supports parallel rollouts, distributed model serving, and resumable experiments.

[Installation](#installation) · [Data](#data-preparation) · [Evaluation](#evaluation) · [Metrics](#results-and-resume)

## Installation

The Habitat evaluator and vLLM server use separate Python environments.

### Habitat

**Python 3.9 · Habitat 0.3.3**

```bash
conda create -n simplevln-eval -c conda-forge -c aihabitat python=3.9 'habitat-sim=0.3.3=py3.9_headless_linux_*' -y
conda activate simplevln-eval
python -m pip install -r eval/requirements.txt
```

Habitat Sim must be installed before the Python dependencies. The requirements
install Habitat Lab from the upstream `v0.3.3` Git tag.

### vLLM

Install vLLM 0.18.0 in a separate environment. This release serves Qwen2.5-VL, Qwen3-VL, and Qwen3.5.

```bash
python -m pip install -r eval/requirements-vllm.txt
```

The [vLLM 0.18.0 GPU installation guide](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/) covers the CUDA build.

## Data Preparation

The evaluation annotations are included in `eval/data/vln_data/`.

| Benchmark | Split | Episodes |
|---|---|---:|
| R2R-CE | `val_unseen` | 1,839 |
| RxR-CE, English guide | `val_unseen` | 3,669 |

The evaluator runs 3,570 episodes from the bundled RxR annotations after filtering
99 known unreachable episodes.

The two benchmarks share **11 Matterport3D scenes**. The package also includes
RxR reference trajectories for nDTW and sDTW, scene identifiers, and checksums.
Annotations are loaded directly in `.json.gz` format; no extraction is needed.

Scene assets are subject to the
[Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf).
Prepare them using either option below. The evaluator uses `eval/data/vln_data/`
as its default data location.

### From a scene archive

If you have a scene archive packaged with `scene_datasets/` at its root, extract
it into the data directory and verify all annotations and scene assets:

```bash
tar -xzf /path/to/mp3d_val_unseen.tar.gz -C eval/data/vln_data
python eval/scripts/prepare_eval_data.py --data-root eval/data/vln_data --check-only
```

The extracted layout must be
`eval/data/vln_data/scene_datasets/mp3d/<scene>/`, containing
`<scene>.glb`, `<scene>.navmesh`, `<scene>.house`, and `<scene>_semantic.ply`.
The archive should have no additional enclosing directory.

### From an existing MP3D installation

Habitat-format assets can also be obtained through the
[Matterport3D access process](https://niessner.github.io/Matterport/#download).
Copy the required scenes from your local MP3D directory:

```bash
python eval/scripts/prepare_eval_data.py --mp3d-root /path/to/mp3d
```

The source directory should contain `<scene>/<scene>.glb` and its companion
files. The script copies only the 11 required scenes into `eval/data/vln_data/`
and verifies their checksums. Source files remain in place.

<details>
<summary>Custom data locations and validation</summary>

Prepare annotations and scenes at a custom location:

```bash
python eval/scripts/prepare_eval_data.py \
  --mp3d-root /path/to/mp3d \
  --data-root /path/to/eval-data
```

Set `VLN_DATA_ROOT` in the evaluation environment to use that location:

```bash
export VLN_DATA_ROOT=/path/to/eval-data
```

Validate the bundled annotations:

```bash
python eval/scripts/prepare_eval_data.py --check-only --annotations-only
```

Omit `--annotations-only` to verify scene assets as well. Use `--data-root` to
check a custom location. Full directory specifications and data terms are
provided in the [data guide](data/vln_data/README.md) and
[dataset notice](data/vln_data/NOTICE.md).

</details>

## Evaluation

### Model Serving

R2R-CE and RxR-CE require a [`simplevln_subgoals_summary_v3` checkpoint](../sft/README.md#inputs).
Start its vLLM service in the inference environment.

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/cot-checkpoint \
bash eval/scripts/serve_vllm.sh 1 1
```

`MODEL_PATH` points to the Hugging Face model directory containing the weights,
configuration, tokenizer, and processor. The server becomes available at
`http://localhost:22001/v1` after its health check passes.

The launcher arguments specify **GPU count** and **tensor-parallel size per
server**. For example, `8 1` launches eight model replicas, while `8 2` launches
four replicas with two GPUs each. The per-GPU memory budget defaults to 80% for local Qwen3-VL-4B models and 60% otherwise.
Set `GPU_MEMORY_UTILIZATION` to override it.

<details>
<summary>Multi-GPU serving</summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MODEL_PATH=/path/to/cot-checkpoint \
bash eval/scripts/serve_vllm.sh 8 1
```

The eight services listen on ports `22001`–`22008`. Set `BASE_PORT` to change the
first port and `MODEL_NAME` to customize the served model name (default: `qwen3vl`).
Server logs and process IDs are recorded under `eval/logs/vllm/run.*/`.

</details>

### Benchmark Evaluation

With the model service running, launch evaluation in the Habitat environment:

```bash
conda activate simplevln-eval
EXP_NAME=simplevln_qwen3vl_4b \
VLLM_NUM_SERVERS=1 \
SPLIT_NUM=8 \
bash eval/scripts/eval.sh
```

The launcher runs R2R-CE and RxR-CE in sequence, once per episode by default.
Workers pull episodes from a shared queue. Pass `r2r`, `rxr`, or `lhpr` to run
one benchmark. LHPR-VLN uses its dedicated [data and model setup](#lhpr-vln-unseen-evaluation).

For Qwen3-VL-4B, export the same local `MODEL_PATH` in both shells or set
`VLN_INFERENCE_PROFILE=qwen3vl_4b` for a remote CE service. The preset uses
one BF16 replica per GPU, 16 concurrent sequences per replica, 16,384 context
and batch tokens, prefix caching, asynchronous scheduling, and a limit of
nine 307,200-pixel images. CE evaluation defaults to CPU rendering with 20
workers per server (80 on four GPUs). Set `SPLIT_NUM` or `--gpu` to override.
Use `VLN_INFERENCE_PROFILE=standard` to opt out for other tasks.

Other presets default to GPU rendering. Use `SIM_GPU_IDS` to distribute CE workers
across visible GPUs. LHPR uses the first listed GPU for rendering.
Select `--cpu` to render with Mesa llvmpipe while still using the same model
service. Install `libopengl0` on Ubuntu along with the RL recipe's Mesa packages
so the evaluator can check the active renderer. Set `SPLIT_NUM` to configure
the number of evaluation workers.
[RL CPU Habitat setup and Mesa packages](../RL/recipe/vln_simplevln/README.md#cpu-habitat)

```bash
HABITAT_PYTHON=/path/to/simplevln-eval/bin/python \
EXP_NAME=rxr_cpu VLLM_BASE_URL=http://127.0.0.1:22001/v1 \
bash eval/scripts/eval.sh rxr --cpu
```

<details>
<summary>Evaluation options</summary>

| Variable | Launcher default | Description |
|---|---|---|
| `EXP_NAME` | Required | Experiment name for result directories |
| `HABITAT_PYTHON` | `PYTHON`, then `python` | Habitat interpreter |
| `VLLM_BASE_URL` | Generated for CE, `http://127.0.0.1:22001/v1` for LHPR | Model service URL or comma-separated URLs |
| `VLLM_HOST` | `http://localhost` | CE model server host when generating service URLs |
| `VLLM_PORT_START` | `22001` | First CE server port |
| `VLLM_NUM_SERVERS` | `8` | Number of consecutive CE server ports |
| `VLLM_MODEL_NAME` | `qwen3vl` for CE, `simplevln_lhpr` for LHPR | Served model name |
| `SIM_GPU_IDS` | `0` | Habitat GPU indices within `CUDA_VISIBLE_DEVICES` |
| `SPLIT_NUM` | `96` | Maximum number of simulator workers |
| `PASS_K` | `1` | CE trials per episode |
| `MAX_EPISODES` | All | Limit the CE run to the first N eligible episodes |
| `POLICY_FORMAT` | `cot` for CE, `simplevln_lhpr` for LHPR | Each benchmark accepts only its default policy. |
| `COT_PROMPT_VERSION` | `simplevln_subgoals_summary_v3` | Fixed SFT CoT protocol used by RL and CE evaluation |
| `MAX_COMPLETION_TOKENS` | `1024` | CE output token budget per decision. LHPR always uses 512. |
| `SAVE_VIDEO` | `0` | Set to `1` to save MP4s |
| `SAVE_METADATA` | `1` | Set to `0` to disable diagnostic JSON |
| `RESULT_ROOT` | `./results` | Output root, relative to the evaluation module |

Use a distinct `EXP_NAME` for each checkpoint and evaluation configuration.

</details>

### CoT SFT Checkpoints

The CE launcher selects the SFT protocol automatically. Other protocol names are rejected.

```bash
MODEL_PATH=/path/to/cot-checkpoint bash eval/scripts/serve_vllm.sh 1 1

EXP_NAME=cot_smoke VLLM_NUM_SERVERS=1 \
SPLIT_NUM=3 MAX_EPISODES=3 bash eval/scripts/eval.sh
```

The first reply must contain a nonempty YAML `<plan>` of `{id, text}`
entries and an `<actions>` block. Subsequent requests carry the plan, one
line per executed decision, and the latest nonempty JSON `summary` from
`<state>`. Missing or malformed state leaves the last usable summary intact.
A missing or invalid plan, missing actions, an empty chunk, more than three
commands, or a non-final STOP ends the trial with zero success, SPL and sDTW.

### Remote Inference

Specify full endpoint URLs to evaluate against services on other hosts or ports:

```bash
EXP_NAME=simplevln_remote \
VLLM_BASE_URL="http://SERVER_A:8001/v1,http://SERVER_B:9001/v1" \
SPLIT_NUM=8 \
bash eval/scripts/eval.sh r2r
```

`VLLM_BASE_URL` accepts one URL or a comma-separated list and overrides the host,
port range, and service count. HTTPS endpoints are supported. The evaluator's
`VLLM_MODEL_NAME` must match the server's `MODEL_NAME`.

### Single-Benchmark Evaluation

The Python entry point supports an individual benchmark configuration:

```bash
VLN_DATA_ROOT="${VLN_DATA_ROOT:-$PWD/eval/data/vln_data}" \
python eval/vln/eval.py \
  --exp-config eval/config/vln_r2r.yaml \
  --vllm_base_url http://localhost:22001/v1 \
  --split-num 8 \
  --pass-k 1 \
  --result-path eval/results/simplevln_r2r
```

Use `eval/config/vln_rxr.yaml` for RxR-CE and a separate output directory.

### Episode Videos and Metadata

The two outputs are independent. `--save-video` or `SAVE_VIDEO=1` saves an MP4
under `video/eval/`. `--save-metadata` saves a diagnostic JSON under `metadata/`
and defaults to on. Set `SAVE_METADATA=0` to turn it off. Both outputs use
`success/` and `failure/` subdirectories under the benchmark's result directory.
For one trial the filename stem is `<episode_id>`. Multiple trials add
`_<trial_id>` with a zero-based trial ID. LHPR files also nest under their batch.
If a CE dataset repeats an episode ID, its files use per-trajectory directories
under `duplicates/`.

Videos use H.264 at 1 FPS. R2R/RxR show RGB and the top-down map above the
instruction. LHPR shows the front RGB. Frame 0 is the reset observation and
each action adds a frame, including LHPR STOP actions.

The JSON includes the episode identity, model, instruction, action units, final
metrics, and `termination_reason`. `outputs` contains one entry per model request
with actual input frame indices in order, raw `model_output`, the service's
`finish_reason`, and distance before the decision in meters. Each executed
action records its resulting frame and goal distance with a source of `model`,
`fallback`, or `forced_stop`. LHPR includes zero-based goal indices and stage
results. If also recorded, `video_path` is relative to the benchmark result directory.

`termination_reason` is `model_stop`, `stalled`, `step_limit`, `missing_plan`,
`missing_actions`, `invalid_plan`, `invalid_actions`, or `environment_end`. An LHPR STOP ends the trial after the
last goal. For example, a reply truncated before `</actions>` can record
`finish_reason: "length"` and `termination_reason: "missing_actions"` in the same trace.

CE traces record `cot_prompt_version` and the regular command limit
(`protocol_action_limit=2`). A final third `stop` is an exception. Each decision
lists its `command_count`, zero-based `executed_command_indices` per atomic step
and the number of commands never started in `ignored_command_count`. Forced
stops have no model command index. Each CE result and summary also records
the protocol. Resume rejects matching trials with another or missing protocol.

A resumed run records trials that still need evaluation. Use a new result
directory to record trials that already have completed metrics.

### Evaluation Settings

| Setting | Value |
|---|---|
| Policy observations | Egocentric RGB |
| Image resolution | 640 × 480 |
| Camera field of view | 90° |
| Forward step | 0.25 m |
| Turn angle | 15° |
| Success threshold | 3 m |
| Historical observations per request | Up to 8, uniformly sampled |
| Decoding | Temperature 0.3, top-p 0.95, maximum 1,024 output tokens per decision |

The system prompt is `You are a visual language navigation model.`

The evaluator executes the first two commands of a valid reply. If the third
command is `stop`, it also executes that STOP before requesting another decision.
Any other third command is ignored, including unrecognized commands. Each
forward or turn command spans one to three atomic steps. An unrecognized command
in the first two positions produces one random movement recorded as `fallback`.
`Executed actions` includes only the steps taken and preserves command boundaries.

The current observation is provided alongside the sampled history. On the first
decision, the initial frame occupies both the history and current-observation
slots. The evaluator does not select a separate local-history frame.

The RxR configuration uses a 90° camera rather than the standard 79° setup;
include the camera setting when reporting results. Action arguments must match
the simulator configuration: `FORWARD_DISTANCE=25` cm and `TURN_ANGLE=15` degrees.

## Results and Resume

Evaluation writes per-trial records and aggregate metrics to:

```text
eval/results/simplevln_qwen3vl_4b/
├── r2r_pass1/result.json
└── rxr_pass1/result.json
```

Each file uses JSON Lines format, with one object per line. The aggregate summary
is also printed to the terminal.

| Field | Metric |
|---|---|
| `sucs_all` | Mean success rate (SR) |
| `spls_all` | Mean SPL |
| `oss_all` | Mean oracle success rate |
| `ones_all` | Mean final navigation error, in meters |
| `length` | Mean traveled distance, in meters |
| `steps_avg` | Mean step count |
| `ndtw`, `sdtw` | Mean nDTW and sDTW; enabled for RxR |
| `pass@k` | Fraction of episodes with at least one successful trial |

Rates are stored on a 0–1 scale. Use `sucs_all` for standard SR and multiply by
100 to report percentages. `pass@k` measures success across multiple attempts.
The supplied R2R configuration does not enable nDTW or sDTW.

Rerunning an experiment with the same configuration resumes completed trials.
Incomplete records are evaluated again, and aggregation retains the last complete
record for each trial. Failed navigation trials contribute to the reported metrics.
If a worker fails, completed records are preserved and no partial-run summary is
written. Nonfinite SPL/NE values are retained in aggregation and may produce
NaN/Infinity in the summary.

## Tests

```bash
python -m unittest discover -s eval/tests -v
```

The tests cover data preparation, navigation inputs and actions,
model serving, result aggregation, and resume. They use mock services and
simulators; real Habitat execution and checkpoint performance are evaluated
through the pipeline above.

## LHPR-VLN unseen evaluation

The evaluator runs single-view, closed-loop navigation on the LHPR-VLN long
tasks. It reads `data/LHPR-VLN/episode_task.zip` and selects scenes with numeric
IDs of at least 800 across all eight batches. The official archive yields 205
episodes, 545 ordered navigation goals, and 27 scenes.
[LHPR-VLN release](https://github.com/HCPLab-SYSU/LH-VLN)

Place the HM3D v0.2 validation assets under `data/LHPR-VLN/hm3d`, with
`hm3d_annotated_basis.scene_dataset_config.json` at the root and each scene's
`.basis.glb`, `.basis.navmesh`, `.semantic.glb`, and `.semantic.txt` under
`val/<scene-id>/`. Override these paths with `LHPR_EPISODE_ARCHIVE` and `HM3D_ROOT`.

LHPR always uses the `simplevln_lhpr` policy. In the vLLM environment, serve
a compatible Hugging Face checkpoint trained with the [LHPR prompt](../DataProcess/tool/lhpr_prompt.py).
Set `MODEL_NAME` to match the evaluator's default service name.

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=/path/to/lhpr-checkpoint \
MODEL_NAME=simplevln_lhpr bash eval/scripts/serve_vllm.sh 1 1 \
  --host 127.0.0.1 --limit-mm-per-prompt '{"image":9,"video":0}'
```

Run the evaluator in the Habitat environment. Leave `POLICY_FORMAT` unset.
Use `VLLM_MODEL_NAME` if the service uses another name. The policy stays fixed.

```bash
EXP_NAME=simplevln_lhpr_369 SPLIT_NUM=1 LHPR_PILOT=1 \
bash eval/scripts/eval.sh lhpr --cpu

# The full run reuses the three pilot episodes.
EXP_NAME=simplevln_lhpr_369 SPLIT_NUM=1 bash eval/scripts/eval.sh lhpr --cpu
```

For multiple servers, list the endpoints in `VLLM_BASE_URL` separated by
commas. With 96 workers and 16 endpoints, six workers share each endpoint.

```bash
endpoints=$(printf 'http://127.0.0.1:%s/v1\n' {22101..22116} | paste -sd, -)
EXP_NAME=simplevln_lhpr_369_multi VLLM_BASE_URL="$endpoints" \
bash eval/scripts/eval.sh lhpr --cpu
```

Habitat renders 512 × 512 front RGB frames and saves video at that resolution.
The policy resizes each frame directly to 369 × 369 with bicubic interpolation
and caches it as a lossless RGB PNG. With the standard Qwen3-VL processor this
becomes 384 × 384, or 144 visual tokens per image. The evaluator leaves the
rendered contrast unchanged.

The policy retains the latest 200 observations including the current frame.
It samples up to eight earlier frames uniformly across that window and appends
the current image. The first decision uses the initial frame in both slots.
After 200 observations this window differs from the training converter, which
samples from the entire episode. Requests use temperature 0.3, top-p 0.95 and
a maximum of 512 completion tokens. These LHPR settings are fixed.

The policy receives the full instruction and the number of previous STOPs.
It accepts up to three 25 cm or 30° movements per reply, or a standalone STOP.
Each STOP consumes one step from the 500-step budget, scores the active goal at
a geodesic distance below 1 m, and advances to the next goal with the same pose
and history. The final STOP ends the episode. [Official rollout and scoring](https://github.com/HCPLab-SYSU/LH-VLN/blob/9b7a2bf53b82eae950bd716ad3d86c56cb3ee2bc/habitat_base/simulation.py)

For objects matching the goal category and region, the evaluator projects their
semantic OBB centers onto the navigation mesh and takes the shortest geodesic distance.
Habitat-Sim 0.3.3 can shift the AABB center toward the world origin. Results
now record `target_center` as `obb.center`. Resume requires this setting.
Use a new `EXP_NAME` to keep earlier AABB results separate.

Results are written to `eval/results/<exp-name>/lhpr_vln/episodes/<batch>/<episode_id>.json`.
`summary.json` reports SR, OSR, SPL, NE, ISR, CSR, CGT, TAR, fallback actions, and pending episodes.
Episode results, the summary and diagnostic traces record the policy name,
inference settings and image settings. Resume reuses only matching version 2
episodes from the same service. Choose a new `EXP_NAME` when upgrading from
version 1 or changing the checkpoint to preserve previous results.
`LHPR_PILOT=1` selects one episode per goal count. The evaluator returns
status 1 when any episode selected for that invocation is pending.
