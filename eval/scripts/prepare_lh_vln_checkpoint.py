"""Verify the pinned RL weights and prepare metadata for vLLM 0.18."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WEIGHT_SHA256 = "b72a10c2b89a78f43c3c8bb05c4495b7d76dee85ec79f7125d9d795302aaa54b"
DEFAULT_MODEL = ROOT / "models/SimpleVLN_Qwen3VL_4B_RL"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compatible_configs(source):
    # The checkpoint uses the Transformers 5 layout. vLLM 0.18 uses Transformers 4.
    model = read_json(source / "config.json")
    rope = model["text_config"].pop("rope_parameters")
    model["text_config"]["rope_theta"] = rope.pop("rope_theta")
    model["text_config"]["rope_scaling"] = rope

    tokenizer = read_json(source / "tokenizer_config.json")
    tokenizer["additional_special_tokens"] = tokenizer.pop("extra_special_tokens")

    processor = read_json(source / "processor_config.json")
    image_processor = processor.pop("image_processor")
    video_processor = processor.pop("video_processor")
    return {
        "config.json": model,
        "tokenizer_config.json": tokenizer,
        "processor_config.json": processor,
        "preprocessor_config.json": {**processor, **image_processor},
        "video_preprocessor_config.json": {**processor, **video_processor},
    }


def prepare(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if source == destination:
        raise ValueError("The serving directory must differ from the official checkpoint directory")

    digest = hashlib.sha256()
    with (source / "model.safetensors").open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError("RL model.safetensors does not match revision 4078dab")

    configs = {
        destination / name: json.dumps(value, indent=2) + "\n"
        for name, value in compatible_configs(source).items()
    }
    links = {destination / name: source / name for name in (
        "model.safetensors", "tokenizer.json", "chat_template.jinja", "generation_config.json",
    )}
    for target, asset in links.items():
        if not asset.is_file():
            raise FileNotFoundError(asset)
        if target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve() != asset.resolve():
                raise FileExistsError(f"Serving asset path already exists, {target}")
    for target, contents in configs.items():
        if target.is_symlink() or (target.exists() and target.read_text(encoding="utf-8") != contents):
            raise FileExistsError(f"Serving config path already exists, {target}")

    destination.mkdir(parents=True, exist_ok=True)
    for target, asset in links.items():
        if not target.is_symlink():
            target.symlink_to(asset)
    for target, contents in configs.items():
        if not target.is_file():
            with target.open("x", encoding="utf-8") as stream:
                stream.write(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--serve-dir", type=Path, default=DEFAULT_MODEL.with_name(f"{DEFAULT_MODEL.name}_vllm"))
    args = parser.parse_args()
    try:
        prepare(args.model_dir, args.serve_dir)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified revision 4078dab weight SHA-256. Serve from {args.serve_dir.resolve()}")


if __name__ == "__main__":
    main()
