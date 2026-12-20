"""Exercise the Mixed SFT CLI without importing the vendor stack or using PPUs."""

import fcntl
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class MixedSFTLauncherTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.env = {
            "PATH": os.environ["PATH"],
            "SFT_VENV": str(self.work),
            "TMPDIR": str(self.work),
            "OUTPUT_DIR": str(self.work / "output root"),
        }

    def launch(self, count, *args, dry=True, error=None):
        script = ROOT / f"sft/train_qwen_3_4b_{count}ppu.sh"
        result = subprocess.run(
            ["bash", script, *args, *(["--dry-run"] if dry else [])],
            cwd=self.work,
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return shlex.split(result.stdout)

    def test_mixed_defaults(self):
        for count in (8, 16):
            with self.subTest(count=count):
                cmd = self.launch(count)
                self.assertIn(f"--nproc_per_node={count}", cmd)
                self.assertIn(
                    "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, range(count))), cmd
                )
                self.assertIn("MAX_PIXELS=307200", cmd)
                self.assertIn("IMAGE_MAX_TOKEN_NUM=300", cmd)
                args = cmd[cmd.index("--model") :]
                options = dict(zip(args[::2], args[1::2], strict=True))
                self.assertEqual(len(args), len(options) * 2)
                self.assertNotIn("--cached_dataset", options)
                self.assertNotIn("--max_steps", options)
                for key, value in {
                    "dataset": str(ROOT / "data/simplevln-cot-v3/mixed/train.jsonl"),
                    "num_train_epochs": "3",
                    "max_length": "6400",
                    "freeze_aligner": "false",
                    "freeze_vit": "true",
                    "per_device_train_batch_size": "1",
                    "gradient_accumulation_steps": str(64 // count),
                    "torch_dtype": "float32",
                    "bf16": "true",
                    "gradient_checkpointing": "false",
                    "packing": "false",
                    "padding_free": "false",
                    "lazy_tokenize": "true",
                    "dataset_shuffle": "false",
                    "train_dataloader_shuffle": "true",
                    "learning_rate": "2e-5",
                    "adam_beta2": "0.999",
                    "weight_decay": "0.01",
                    "save_strategy": "steps",
                    "save_steps": "1000",
                    "save_total_limit": "1",
                    "save_only_model": "false",
                    "load_best_model_at_end": "false",
                }.items():
                    self.assertEqual(options["--" + key], value, key)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_device_and_input_selection(self):
        self.env["CUDA_VISIBLE_DEVICES"] = "8,9,10,11,12,13,14,15"
        cmd = self.launch(8, "--preset", "rxr")
        self.assertIn("CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15", cmd)
        self.assertIn(str(ROOT / "data/simplevln-cot-v3/rxr/train.jsonl"), cmd)
        self.launch(8, "--dataset", "file.jsonl", "--preset", "rxr", error="Usage")
        self.launch(8, "--preset", "stage2", error="Usage")
        self.launch(16, error="distinct")
        self.env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,6"
        self.launch(8, error="distinct")

    def test_real_launch_with_stub_sdk_and_torchrun(self):
        model = self.work / "test model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        self.env.update(MODEL_PATH=str(model), PPU_SDK=str(self.work))
        (self.work / "envsetup.sh").write_text('export PATH="$PPU_SDK/bin:$PATH"\n')
        binaries = self.work / "bin"
        binaries.mkdir()
        smi = binaries / "nvidia-smi"
        smi.write_text('#!/bin/bash\nfor i in {0..7}; do echo "$i, 10"; done\n')
        smi.chmod(0o755)
        python = binaries / "python"
        python.write_text('#!/bin/bash\nprintf "%q " "$@"\n')
        python.chmod(0o755)
        data = self.work / "training data.jsonl"
        self.launch(8, "--dataset", data, dry=False, error="Missing or empty")
        data.write_text("{}\n")
        with (self.work / "simplevln-sft-ppu-0.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.launch(8, "--dataset", data, dry=False, error="already reserved")
        with (self.work / "simplevln-sft-16ppu.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            self.launch(16, "--dataset", data, dry=False, error="launcher is active")
        outputs = set()
        for _ in range(2):
            cmd = self.launch(8, "--dataset", data, dry=False)
            self.assertEqual(cmd[cmd.index("--model") + 1], str(model))
            self.assertEqual(cmd[cmd.index("--dataset") + 1], str(data))
            outputs.add(cmd[cmd.index("--output_dir") + 1])
        self.assertEqual(len(outputs), 2)
        smi.write_text('#!/bin/bash\nfor i in {0..7}; do echo "$i, 4096"; done\n')
        self.launch(8, "--dataset", data, dry=False, error="idle")

    def test_resume_reuses_original_run_and_requires_full_state(self):
        checkpoint = self.work / "original run" / "checkpoint-1000"
        state = checkpoint / "global_step1000"
        state.mkdir(parents=True)
        (checkpoint / "latest").write_text(state.name)
        (checkpoint / "trainer_state.json").write_text('{"global_step": 1000}')
        (checkpoint / "args.json").write_text(
            json.dumps(
                {
                    "model": "/base",
                    "dataset": ["/original dataset.jsonl"],
                    "global_world_size": 8,
                    "gradient_accumulation_steps": 8,
                    "num_train_epochs": 3,
                }
            )
        )
        (state / "mp_rank_00_model_states.pt").write_bytes(b"stub")
        self.launch(8, "--resume", checkpoint, error="optimizer shard")
        for rank in range(8):
            (
                state / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
            ).write_bytes(b"stub")
        cmd = self.launch(8, "--resume", checkpoint)
        for key, expected in [
            ("--dataset", "/original dataset.jsonl"),
            ("--model", "/base"),
            ("--output_dir", str(checkpoint.parent)),
            ("--resume_from_checkpoint", str(checkpoint)),
        ]:
            self.assertEqual(cmd[cmd.index(key) + 1], expected)
        self.launch(16, "--resume", checkpoint, error="original PPU count")
        (checkpoint.parent / "checkpoint-2000").mkdir()
        self.launch(8, "--resume", checkpoint, error="latest checkpoint")
