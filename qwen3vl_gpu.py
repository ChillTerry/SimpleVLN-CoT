"""Single-node Qwen3-VL-4B inference defaults shared by CE and GPU DAPO."""

import json
import os
from pathlib import Path
import sys

MEMORY = 0.8
CONTEXT = 16384
BATCH_TOKENS = 16384
MAX_PIXELS = 307200
LIMIT = {"image": 9, "video": 0}
SEQUENCES = 16
EVAL_WORKERS = 20
ROLLOUT_WORKERS = 12


def selected(model):
    profile = os.getenv("VLN_INFERENCE_PROFILE", "auto")
    if profile != "auto":
        if profile not in ("standard", "qwen3vl_4b"):
            raise ValueError("Expected auto, standard or qwen3vl_4b")
        return profile == "qwen3vl_4b"
    if not model:
        return False
    path = Path(model) / "config.json"
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    text = data.get("text_config", {})
    return (
        data.get("model_type") == "qwen3_vl"
        and text.get("hidden_size") == 2560
        and text.get("num_hidden_layers") == 36
    )


def serve_options():
    return [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(CONTEXT),
        "--max-num-seqs",
        str(SEQUENCES),
        "--max-num-batched-tokens",
        str(BATCH_TOKENS),
        "--limit-mm-per-prompt",
        json.dumps(LIMIT),
        "--mm-processor-kwargs",
        json.dumps({"max_pixels": MAX_PIXELS}),
        "--chat-template-content-format",
        "openai",
        "--mm-encoder-tp-mode",
        "data",
        "--async-scheduling",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--gpu-memory-utilization",
        str(MEMORY),
    ]


def rollout_options():
    return [
        f"++data.mm_processor_kwargs.max_pixels={MAX_PIXELS}",
        "actor_rollout_ref.rollout.dtype=bfloat16",
        "actor_rollout_ref.rollout.enable_chunked_prefill=True",
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True",
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data",
        f"++actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_kwargs.max_pixels={MAX_PIXELS}",
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={"
        + ",".join(f"{key}:{value}" for key, value in LIMIT.items())
        + "}",
    ]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "rollout":
        print(MEMORY, CONTEXT, BATCH_TOKENS, SEQUENCES, ROLLOUT_WORKERS)
        print(*rollout_options(), sep="\n")
    elif selected(os.getenv("MODEL_PATH")):
        if mode == "eval":
            print(EVAL_WORKERS)
        elif mode == "serve":
            print(*serve_options(), sep="\n")
