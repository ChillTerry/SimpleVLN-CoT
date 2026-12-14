"""Run ms-swift SFT with the inherited PPU runtime."""

import math
import os
import shutil
from functools import partial
from itertools import islice

import torch
import torch.distributed as dist
from ppu_compat import apply_zero2_accumulation_fix, separate_bf16_optimizer_modes
from swift.llm.data_loader import DataLoaderShard
from swift.llm.train.sft import SwiftSft
from swift.trainers import Seq2SeqTrainer, TrainerFactory
from torch.utils.data import DistributedSampler

STAGE1_ROWS = 542_757
STAGE1_PACKS = 39_078
STAGE1_BUCKETS = 8
STAGE = os.getenv("SIMPLEVLN_SFT_STAGE")


def stage1_batches(rank, world_size, steps, accumulation):
    # Each original bucket feeds one rank on 8 PPUs or two interleaved ranks on 16.
    ranks_per_bucket = world_size // STAGE1_BUCKETS
    bucket_id, offset = divmod(rank, ranks_per_bucket)
    bucket_size = STAGE1_PACKS // STAGE1_BUCKETS
    bucket = torch.randperm(bucket_size, generator=torch.Generator().manual_seed(0))
    stop = steps * accumulation * ranks_per_bucket
    indices = bucket[offset:stop:ranks_per_bucket] + bucket_id * bucket_size
    return [[index] for index in indices.tolist()]


def lr_ratio(step, total_steps, warmup_ratio):
    warmup = total_steps * warmup_ratio
    if step < warmup:
        return step / warmup
    phase = math.pi * (step - warmup) / (total_steps - warmup)
    return 0.1 + 0.45 * (1 + math.cos(phase))


class FullUpdateBatchSampler:
    """Shuffle all packs each epoch and yield only complete distributed updates."""

    def __init__(self, dataset, rank, world_size, accumulation, seed, skip_batches):
        self.sampler = DistributedSampler(dataset, world_size, rank, shuffle=True, seed=seed, drop_last=True)
        self.updates_per_epoch = len(self.sampler) // accumulation
        if not self.updates_per_epoch:
            raise ValueError(f"Stage 2 needs at least {world_size * accumulation} packed examples")
        self.num_batches = self.updates_per_epoch * accumulation
        self.skip_batches = skip_batches

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __iter__(self):
        return ([index] for index in islice(self.sampler, self.skip_batches, self.num_batches))

    def __len__(self):
        return self.num_batches - self.skip_batches


class PpuSftTrainer(Seq2SeqTrainer):
    _checked_deepspeed = False

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        optimizer = super().create_optimizer()
        # Bound DeepSpeed's contiguous weight/gradient buffers during initialization.
        groups = []
        for group in optimizer.param_groups:
            size = 0
            for param in group["params"]:
                if not size or size + param.numel() > 450_000_000:
                    groups.append(dict(group, params=[]))
                    size = 0
                groups[-1]["params"].append(param)
                size += param.numel()
        optimizer.param_groups = groups
        return optimizer

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            schedule = partial(lr_ratio, total_steps=num_training_steps, warmup_ratio=self.args.warmup_ratio)
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer or self.optimizer, schedule)
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def get_train_dataloader(self, skip_batches=0):
        args, dataset = self.args, self.train_dataset
        accumulation = args.gradient_accumulation_steps
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size not in (8, 16) or args.per_device_train_batch_size != 1:
            raise ValueError("This recipe requires 8 or 16 ranks and micro batch 1")
        global_batch = 256 if STAGE == "1" else 1024
        if world_size * accumulation != global_batch:
            raise ValueError(f"Stage {STAGE} requires global batch {global_batch}")
        if self.model.config.text_config._attn_implementation != "flash_attention_2":
            raise ValueError("This recipe requires FlashAttention 2 for packed inputs")
        if not all(
            param.requires_grad == (not name.startswith("model.visual."))
            for name, param in self.model.named_parameters()
        ):
            raise ValueError("Visual weights must be frozen and the language model must be trainable")

        if STAGE == "1":
            if len(dataset) != STAGE1_PACKS or len(dataset.dataset) != STAGE1_ROWS:
                raise ValueError("Stage 1 requires the original CoT v1 RxR and R2R packing")
            batches = stage1_batches(rank, world_size, args.max_steps, accumulation)[skip_batches:]
        else:
            batches = FullUpdateBatchSampler(dataset, rank, world_size, accumulation, args.data_seed, skip_batches)
            if skip_batches:
                # Swift rebuilds the loader when it skips batches on resume.
                batches.set_epoch(self.state.global_step // batches.updates_per_epoch)
        return DataLoaderShard(
            dataset,
            batch_sampler=batches,
            collate_fn=self.data_collator,
            num_workers=args.dataloader_num_workers,
            pin_memory=args.dataloader_pin_memory,
            persistent_workers=args.dataloader_persistent_workers,
            prefetch_factor=args.dataloader_prefetch_factor,
            generator=torch.Generator().manual_seed(args.data_seed + rank),
        )

    def _check_deepspeed(self):
        engine = self.model_wrapped
        optimizer = engine.optimizer
        world_size = dist.get_world_size()
        if (
            engine.train_batch_size() != world_size * self.args.gradient_accumulation_steps
            or engine.zero_optimization_stage() != 1
            or getattr(optimizer, "partition_count", None) != [world_size] * len(optimizer.param_groups)
            or engine.get_data_types() != (torch.bfloat16, torch.float32)
            or engine.communication_data_type != torch.float32
            or optimizer.grad_acc_dtype != torch.float32
            or any(group.dtype != torch.float32 for group in optimizer.fp32_groups_flat_partition)
        ):
            raise RuntimeError("Expected ZeRO-1 optimizer shards, BF16 compute, and FP32 gradients and state")
        if not (self.model_accepts_loss_kwargs and self.args.average_tokens_across_devices):
            raise RuntimeError("Packed training requires loss normalization across all supervised tokens")
        self._checked_deepspeed = True

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        if not self._checked_deepspeed:
            self._check_deepspeed()
        batches = []
        targets = 0
        for batch in islice(epoch_iterator, num_batches):
            labels = batch["labels"][0]
            starts = batch["text_position_ids"][0] == 0
            if labels[starts].ne(-100).any():
                raise ValueError("The first label in each packed sequence must be masked")
            targets += int(labels.ne(-100).sum())

            # Keep the update on the host and release worker shared buffers before reading more batches.
            for key, value in batch.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if key == "pixel_values" and not self.args.dataloader_pin_memory:
                    batch[key] = value.to(dtype=torch.bfloat16, copy=value.is_shared())
                elif value.is_shared() and not value.is_pinned():
                    batch[key] = value.clone()
            batches.append(batch)

        # Transformers can poll an exhausted iterator after skipping batches on resume.
        if not batches:
            return [], None
        if len(batches) != self.args.gradient_accumulation_steps:
            raise RuntimeError("The data loader returned a partial gradient accumulation window")
        total = torch.tensor(targets, dtype=torch.long, device=device)
        dist.all_reduce(total)
        if not total.item():
            raise ValueError("The global update contains no supervised tokens")
        return batches, total

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss = result[0] if return_outputs else result
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss")
        return result

    def training_step(self, model, inputs, *args, **kwargs):
        loss = super().training_step(model, inputs, *args, **kwargs)
        # The trainer retains the batch list until the next update has been loaded.
        inputs.pop("pixel_values", None)
        return loss

    def log(self, logs, *args, **kwargs):
        norm = logs.get("grad_norm")
        if norm is not None and not (math.isfinite(norm) and norm > 0):
            raise FloatingPointError(f"Invalid gradient norm: {norm}")
        super().log(logs, *args, **kwargs)

    def _save_checkpoint(self, *args, **kwargs):
        if shutil.disk_usage(self.args.output_dir).free < 68 * (1 << 30):
            raise RuntimeError("Insufficient disk space to save the full PPU checkpoint")
        super()._save_checkpoint(*args, **kwargs)


if __name__ == "__main__":
    if STAGE in {"1", "2"}:
        # ZeRO-1 with FP32 accumulation uses BF16_Optimizer, outside the ZeRO-2 epilogue.
        separate_bf16_optimizer_modes()
        TrainerFactory.TRAINER_MAPPING["causal_lm"] = f"{__name__}.PpuSftTrainer"
    else:
        apply_zero2_accumulation_fix()
    SwiftSft().main()
    if dist.is_initialized():
        dist.destroy_process_group()
