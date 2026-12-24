# Supervised fine-tuning

## Single-node Mixed SFT on 8 or 16 PPUs

Run the commands in this section from the repository root. Both Qwen3-VL-4B
launchers train a single [ms-swift](https://github.com/modelscope/ms-swift)
run from a local Qwen3-VL-4B-Instruct base model. They train the language
model, visual merger and DeepStack mergers while keeping the ViT frozen.

### Inputs

Run `bash sft/setup_env.sh` once on a host with the vendor PPU stack.
The launcher uses `.venv-sft` and loads `$PPU_SDK/envsetup.sh` (default
SDK root `/usr/local/PPU_SDK`). Set `SFT_VENV` or `MODEL_PATH` to override
the environment or the default `models/Qwen3-VL-4B-Instruct` directory.

Place or symlink a prepared CoT V3 JSONL at one of these paths. The table
gives reference sizes for the original exports. Swift derives the actual
number of updates from the input length.

| Preset | File relative to repo root | Reference rows | Updates in 3 epochs |
|---|---|---:|---:|
| `mixed` (default) | `data/simplevln-cot-v3/mixed/train.jsonl` | 567,726 | 26,613 |
| `rxr` | `data/simplevln-cot-v3/rxr/train.jsonl` | 355,712 | 16,674 |

The RxR reference contains 312,724 GT V5 and 42,988 correction V6 rows.
Mixed adds 126,910 R2R GT V7 and 85,104 R2R correction V7 rows. Seven
overlength R2R rows were excluded before training. The mixed export was
shuffled once with seed 42 without quota upsampling.

Each JSONL line contains `messages` (system, user and assistant messages
with `role` and `content`) and `images` (absolute paths in placeholder
order). Use the `simplevln_subgoals_summary_v3` layout with up to eight
history images and one current image. After the initial plan, include
`Executed actions` and the previous assessment summary when available.
The assistant supplies the initial `<plan>`, a `<state>` when required,
and `<actions>`. This is the SimpleVLN prompt version from the
`vln-cot-gen` exporter at commit `4a28702`. The [RL rollout](../RL/recipe/vln_simplevln/README.md#cot)
and [CE evaluator](../eval/README.md#cot-sft-checkpoints) use it automatically.
The first observation occupies both image slots. Later decisions use the entire
observation history for sampling and repeat only the latest state summary.
Each SFT action label contains one to three commands with at most three 25 cm
steps or three 15° turns per movement command. Preserve command boundaries
and place `stop` last when present. RL and CE execute the first two commands
and a third command only if it is `stop`. The next prompt includes only
the actions actually executed.

Prepare the merged JSONL and its images before launching. The launcher
checks that the file exists and is nonempty. Swift reads it directly
with strict lazy encoding, so an invalid image or overlength row can
interrupt training when encountered. Keep the file, row order and image
paths stable for the lifetime of the run. The Arrow cache instructions
below apply only to the separate multi-node GPU workflow.

### Launch

```bash
# Preview without creating a run directory or reserving devices.
bash sft/train_qwen_3_4b_8ppu.sh --dry-run

# Choose one command for a new run.
bash sft/train_qwen_3_4b_8ppu.sh
bash sft/train_qwen_3_4b_16ppu.sh
CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 bash sft/train_qwen_3_4b_8ppu.sh --preset rxr
bash sft/train_qwen_3_4b_16ppu.sh --dataset /path/to/train.jsonl
```

The default devices are 0–7 or 0–15. Disjoint eight-device jobs can run
concurrently. The launcher checks device availability and locks the selected
devices. Each new run gets a fresh subdirectory under `OUTPUT_DIR`
(default `outputs/sft/`). Swift writes `args.json`, `logging.jsonl` and
TensorBoard events under `runs/` in that directory.

| Setting | Mixed SFT |
|---|---|
| Global batch | 64, with one row per device and 8 or 4 accumulation steps on 8 or 16 PPUs |
| Schedule | 3 epochs, peak LR 2e-5, 5% warm-up, cosine decay |
| AdamW | Betas 0.9 and 0.999, weight decay 0.01, gradient clipping at 1 |
| Sequence | 6,400 tokens, 300 visual tokens per 640×480 frame, 307,200 pixels maximum |
| Execution | ZeRO-1, FP32 model loading, BF16 compute, FlashAttention, no gradient checkpointing |
| Sampling | Seed 42, shuffle in the training DataLoader only, no packing or length grouping |

### Checkpoints and resume

Trainer saves a full checkpoint every 1,000 updates and on the final
update. It keeps one checkpoint per run, including optimizer shards,
scheduler, RNG and trainer state. Allow about 127 GiB per concurrent
run for checkpoint rotation alone. The previous checkpoint remains on
disk while the new one is written (about 64 GiB each).

```bash
bash sft/train_qwen_3_4b_8ppu.sh --resume /path/to/run/checkpoint-10000
```

Use the original PPU count and the latest complete checkpoint. Resume
reads the base model and dataset from its `args.json`, reuses the parent
run directory and passes `--resume_from_checkpoint` to Swift. Choose
only one of `--resume`, `--preset` and `--dataset`. Starting a fresh run
with `MODEL_PATH` pointing at weights resets optimizer and scheduler state.

## Multi-node GPU training

The original four-node Megatron scripts support Qwen2.5-VL, Qwen3-VL and
Qwen3.5. See the [ms-swift setup instructions](https://github.com/modelscope/ms-swift)
and [SimpleVLN SFT dataset](https://huggingface.co/datasets/honglyhly/SimpleVLN_SFT_Data).
Run the following commands from `sft/`.

### 1. Cache Training Data

Set these paths when invoking [cache/cache_dataset.sh](cache/cache_dataset.sh):

```bash
export MODEL="/path/to/models/Qwen3-VL-4B-Instruct"
export CACHE_DIR="/path/to/cache_data"
```

Converted JSONs are read from `${CACHE_DIR}/annotations/` by default; set
`JSON_DIR` to override. Use absolute paths. Use a separate cache root when
changing tokenizer, template, or image processor settings.

Cache all five datasets, or select individual datasets:

```bash
bash cache/cache_all.sh

# Alternatively, prepare stage-1 inputs only:
# bash cache/cache_dataset.sh SFT/R2R SFT/RxR
```

`cache_all.sh` calls `cache_dataset.sh` with all five dataset names. The latter
only exports the cache: DAgger JSONs must already be converted with
`--mode atomic`, and every conversion uses `--max_history 8 --seed 0`.


The outputs are:

| Dataset | Converted JSON, relative to `CACHE_DIR` | Cache, relative to `CACHE_DIR` |
|---|---|---|
| SFT/R2R | `annotations/SFT/R2R.json` | `SFT/R2R/train/` |
| SFT/RxR | `annotations/SFT/RxR.json` | `SFT/RxR/train/` |
| SFT/ScaleVLN | `annotations/SFT/ScaleVLN.json` | `SFT/ScaleVLN/train/` |
| DAgger/R2R | `annotations/DAgger/R2R.json` | `DAgger/R2R/train/` |
| DAgger/RxR | `annotations/DAgger/RxR.json` | `DAgger/RxR/train/` |

The cache stores conversations, image paths, and sequence lengths. Training
still loads the images. Generated JSON files contain local image paths, so the
same absolute image paths must be accessible on every training node. Rebuild
the inputs after relocating the images. Use a fresh cache output directory
when regenerating: ms-swift rejects existing export directories by default.

The fast exporter assumes **640×480 images and patch size 16**. Qwen2.5 uses
patch size 14 and trains from the converted JSONs directly.

### 2. Stage 1 Pretrain
Choose a model and edit its stage-1 script:

| Field | What to set |
|---|---|
| `--model` | Local path to the matching base model |
| `OUTPUT_DIR` | Output directory for this model and stage |
| `CACHE_DIR` | Prepared cache root for Qwen3 / Qwen3.5 |
| `ANNOTATION_DIR` | Converted JSON root for Qwen2.5 |

The scripts contain `/path/to/...` placeholders. Replace them inside the
scripts before launching. Model, image, input, and output paths must be
accessible consistently on all four nodes. Each node must expose eight GPUs.

Run the same script **once on each node**, using node ranks `0`, `1`, `2`, and
`3`. Set the same reachable node-0 address and port on every node. For example,
on node 0:

```bash
export NODE_RANK=0
export MASTER_ADDR=192.0.2.10
export MASTER_PORT=29500

bash stage1/train_qwen_3_4b_stage1.sh
```

Replace the example address with node 0's actual address. Repeat on nodes 1–3
with their respective `NODE_RANK`. The scripts fix `NNODES=4` and
`NPROC_PER_NODE=8`; `megatron` starts torchrun internally. `NODE_RANK` is the
machine index, and `MASTER_PORT` defaults to `29500` when omitted.

For another model, change the script name. For example:

```bash
bash stage1/train_qwen_25_3b_stage1.sh
```

Stage 1 targets approximately 100–200 optimizer iterations at global batch
256. The recorded R2R/RxR packing count gives about 147 iterations for the
cached configuration; Qwen2.5 is estimated at about 189 after accounting for
its image token count. Actual iteration counts depend on the converted data,
tokenizer, and resulting packing. The scripts retain one epoch and let
ms-swift calculate the iteration count from the prepared dataset.

### 3. Stage 2 Train

Prepare all five datasets. Convert any missing JSON first (section 3), then
cache the datasets that were not exported for stage 1:

```bash
bash cache/cache_dataset.sh SFT/ScaleVLN DAgger/R2R DAgger/RxR
```

Skip this command if all five caches already exist. Qwen2.5 needs only the
converted JSONs. Then edit the matching stage-2 script:

- Replace `--model /path/to/sft_checkpoint` with the **actual stage-1 checkpoint
  directory for the same model**, containing `config.json` and model weights.
- Set `OUTPUT_DIR` for the new stage.
- Set `CACHE_DIR` or `ANNOTATION_DIR` to the prepared inputs, as in stage 1.

Locate the checkpoint under the stage-1 script's `OUTPUT_DIR`. ms-swift may
create a versioned run directory beneath it; use the saved checkpoint path
reported by the completed run.

With `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` configured on all four nodes,
run the corresponding script once per node:

```bash
bash stage2/train_qwen_3_4b_stage2.sh

# For Qwen2.5-3B, select this script instead:
# bash stage2/train_qwen_25_3b_stage2.sh
```

Stage 2 initializes from stage-1 weights with `--finetune true` and trains for
two epochs with global batch 1024. Its iteration count is calculated from all
five datasets; the stage-1 estimate of 100–200 iterations applies to stage 1.
