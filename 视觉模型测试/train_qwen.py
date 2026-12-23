"""Fine-tune Qwen3.5-2B on one observed prefix per training drawing."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from types import MethodType

import numpy as np
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from bench_qwen_train import (LORA_MODULES, QWEN_DELTA_DISPATCH, ROOT, SIDE,
                              classify_prompt, encode_prefixes, forward, linear_patch_embed, qwen)

sys.path.insert(0, str(ROOT.parent))
from prepare_data import CAP, CLASSES, DATA, sha256


MODEL = ROOT / "Qwen3.5-2B"
RUN = ROOT.parent / "results" / "qwen_2b-101"
DTYPE = torch.float16
SEED = 101
LORA_RANK = 8
LORA_ALPHA = 16
PEAK_LR = 2e-4
FINAL_LR = 2e-5
WARMUP = 200


def atomic_json(path, obj):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_save(path, obj):
    temporary = path.with_suffix(".partial.pt")
    torch.save(obj, temporary)
    temporary.replace(path)


def journal(run, event, **fields):
    row = dict(event=event, timestamp=time.time(), **fields)
    line = json.dumps(row, ensure_ascii=False)
    with (run / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def load_model(training):
    qwen.torch_chunk_gated_delta_rule = inspect.unwrap(QWEN_DELTA_DISPATCH)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(MODEL), local_files_only=True, dtype=DTYPE, device_map={"": 0},
        attn_implementation="sdpa", use_kernels=False,
    )
    embed = model.model.visual.patch_embed
    projection = embed.proj
    if not (projection.groups == 1 and projection.padding == (0, 0, 0)
            and projection.dilation == (1, 1, 1) and projection.stride == projection.kernel_size):
        raise ValueError("The visual patch projection is incompatible with the linear implementation")
    embed.forward = MethodType(linear_patch_embed, embed)
    adapter = get_peft_model(model, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
        target_modules=LORA_MODULES, bias="none",
    ))
    backbone = adapter.get_base_model().model
    head = nn.Linear(model.config.text_config.hidden_size, len(CLASSES), device="cuda")
    backbone.train(training)
    head.train(training)
    backbone.visual.eval()
    if any(param.requires_grad for param in backbone.visual.parameters()):
        raise RuntimeError("LoRA unexpectedly included the visual encoder")
    return processor, adapter, backbone, head


def select_views(lengths):
    """Draw a seeded permutation of the eight desired stages within each class."""
    rng = np.random.default_rng(SEED)
    nominal = np.resize(np.arange(1, CAP + 1, dtype=np.int8), len(lengths))
    rng.shuffle(nominal)
    return np.minimum(nominal, lengths).astype(np.int8) - 1


def load_sampled(split, expected_hash, sample_count=None):
    path = DATA / f"{split}.npz"
    if sha256(path) != expected_hash:
        raise ValueError(f"Data hash differs from manifest for {split}")
    with np.load(path) as arrays:
        labels, lengths, keys = (arrays[name] for name in ("y", "length", "key"))
        if (len(np.unique(keys)) != len(keys) or labels.min() < 0
                or labels.max() >= len(CLASSES) or lengths.min() < 1):
            raise ValueError(f"Invalid sketch metadata in {split}")
        stages = np.empty(len(labels), dtype=np.int8)
        for label in range(len(CLASSES)):
            mask = labels == label
            stages[mask] = select_views(lengths[mask])
        order = np.random.default_rng(SEED + 1).permutation(len(labels))[:sample_count]
        images = arrays["x"][order, stages[order]]
    return images, labels[order], stages[order], keys[order]


def restore_weights(adapter, head, payload):
    result = set_peft_model_state_dict(adapter, payload["adapter"])
    if result.unexpected_keys or any("lora_" in name for name in result.missing_keys):
        raise ValueError(f"LoRA checkpoint does not match the model: {result}")
    head.load_state_dict(payload["head"])


def weights(adapter, head):
    return {"adapter": get_peft_model_state_dict(adapter), "head": head.state_dict()}


@torch.inference_mode()
def measure_sampled(backbone, head, processor, prompt, sample, batch_size):
    backbone.eval()
    head.eval()
    images, targets, _, _ = sample
    loss_sum, correct = 0.0, 0
    try:
        for offset in range(0, len(targets), batch_size):
            chunk = slice(offset, offset + batch_size)
            labels = torch.as_tensor(targets[chunk], dtype=torch.long, device="cuda")
            encoded = encode_prefixes(processor, prompt, images[chunk], DTYPE)
            logits = forward(backbone, head, encoded)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(-1) == labels).sum().item()
    finally:
        backbone.train()
        backbone.visual.eval()
        head.train()
    result = {"samples": len(targets), "accuracy": correct / len(targets),
              "loss": loss_sum / len(targets)}
    if not math.isfinite(result["loss"]):
        raise FloatingPointError(f"Non-finite validation loss: {result}")
    return result


def learning_rate(step, total_steps):
    warmup = min(WARMUP, max(1, total_steps // 10))
    if step < warmup:
        return PEAK_LR * (step + 1) / warmup
    fraction = (step - warmup) / max(1, total_steps - warmup - 1)
    return FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + math.cos(math.pi * fraction)) / 2


def train_batch(backbone, head, optimizer, scaler, parameters, encoded, truth):
    for retry in range(12):
        optimizer.zero_grad(set_to_none=True)
        logits = forward(backbone, head, encoded)
        loss = F.cross_entropy(logits, truth)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters, 1.0, foreach=True)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            return loss.item(), int((logits.argmax(-1) == truth).sum().item()), retry
    raise FloatingPointError("FP16 gradients repeatedly overflowed while replaying the same batch")


def train(args):
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "latest.pt"
    completion = run / "run.json"
    manifest = json.loads((DATA / "scale_manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["raster_sha256"]
    config = {
        "seed": SEED, "model": MODEL.name, "revision": json.loads(
            (MODEL / "download_verified.json").read_text(encoding="utf-8"))["revision"],
        "precision": "FP16 backbone, FP32 LoRA and classifier",
        "classes": list(CLASSES), "batch_size": args.batch_size, "input_side": SIDE,
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "peak_learning_rate": PEAK_LR,
        "final_learning_rate": FINAL_LR, "max_warmup_steps": WARMUP, "optimizer": "fused AdamW",
        "clip_norm": 1.0, "sampling": "class-balanced desired prefix 1–8, capped by drawing length",
        "data_sha256": hashes, "sample_count": args.sample_count, "version": 1,
    }
    if completion.exists():
        info = json.loads(completion.read_text(encoding="utf-8"))
        if info["config"] != config or sha256(run / "adapter_head.pt") != info["weights_sha256"]:
            raise ValueError(f"Finished run at {run} has different settings or damaged weights")
        journal(run, "already_complete", samples=info["samples"], steps=info["steps"])
        return
    if args.sample_count is not None and run == RUN.resolve():
        raise ValueError("Use a separate --run directory for a smoke test")
    previous = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if previous is not None and previous["config"] != config:
        raise ValueError(f"Cannot resume a run with different settings: {run}")
    journal(run, "loading", resume_step=previous["step"] if previous else 0)
    images, labels, stages, keys = load_sampled("scale_train", hashes["scale_train"], args.sample_count)
    if args.sample_count is None and np.bincount(labels).tolist() != [8000] * len(CLASSES):
        raise ValueError("Expected 8,000 training drawings per class")
    sample = load_sampled("scale_model_val", hashes["scale_model_val"], args.validation_samples)
    if np.intersect1d(keys, sample[-1]).size:
        raise ValueError("Training and validation IDs overlap")
    view_hash = hashlib.sha256(keys.tobytes() + stages.tobytes()).hexdigest()
    if previous is not None and previous["view_hash"] != view_hash:
        raise ValueError("Resume order or sampled prefixes differ from the checkpoint")

    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    processor, adapter, backbone, head = load_model(training=True)
    prompt = classify_prompt(processor)
    parameters = [p for p in adapter.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=PEAK_LR, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    count = len(labels)
    steps = math.ceil(count / args.batch_size)
    step, loss_sum, correct, overflows, prior_seconds = 0, 0.0, 0, 0, 0.0
    if previous is not None:
        restore_weights(adapter, head, previous)
        optimizer.load_state_dict(previous["optimizer"])
        scaler.load_state_dict(previous["scaler"])
        torch.set_rng_state(previous["rng"])
        torch.cuda.set_rng_state(previous["cuda_rng"])
        step, loss_sum, correct, overflows, prior_seconds = (
            previous[key] for key in ("step", "loss_sum", "correct", "overflows", "train_seconds")
        )
        del previous
    prefix_counts = np.bincount(stages + 1, minlength=CAP + 1)[1:].tolist()
    journal(run, "ready", total_samples=count, total_steps=steps, resume_step=step,
            prefix_counts=prefix_counts, view_sha256=view_hash, device=torch.cuda.get_device_name(),
            trainable_parameters=sum(p.numel() for p in parameters))
    started = window_start = time.perf_counter()
    window_samples, window_loss, window_correct, validation_seconds = 0, 0.0, 0, 0.0
    start_step = step
    limit = steps if args.stop_after_steps is None else min(steps, args.stop_after_steps)
    for index in range(step, limit):
        offset = index * args.batch_size
        batch = slice(offset, offset + args.batch_size)
        encoded = encode_prefixes(processor, prompt, images[batch], DTYPE)
        truth = torch.as_tensor(labels[batch], dtype=torch.long, device="cuda")
        lr = learning_rate(index, steps)
        optimizer.param_groups[0]["lr"] = lr
        loss, hits, retries = train_batch(backbone, head, optimizer, scaler, parameters, encoded, truth)
        batch_samples = len(truth)
        loss_sum += loss * batch_samples
        correct += hits
        overflows += retries
        window_samples += batch_samples
        window_loss += loss * batch_samples
        window_correct += hits
        step = index + 1
        if step % args.log_every == 0 or step == limit:
            rate = window_samples / (time.perf_counter() - window_start)
            journal(run, "train", step=step, total_steps=steps, seen=min(step * args.batch_size, count),
                    samples_per_second=rate, loss=window_loss / window_samples,
                    accuracy=window_correct / window_samples, lr=lr, overflow_retries=overflows,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    eta_training_seconds=(count - min(step * args.batch_size, count)) / rate)
            window_samples, window_loss, window_correct = 0, 0.0, 0
            window_start = time.perf_counter()
        if step % args.save_every == 0 or step == limit:
            optimizer.zero_grad(set_to_none=True)
            payload = dict(weights(adapter, head), config=config, view_hash=view_hash, step=step,
                           loss_sum=loss_sum, correct=correct, overflows=overflows,
                           train_seconds=prior_seconds + time.perf_counter() - started - validation_seconds,
                           optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                           rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
            atomic_save(checkpoint, payload)
            del payload
            journal(run, "checkpoint", step=step)
        if step % args.validate_every == 0 and step != steps:
            optimizer.zero_grad(set_to_none=True)
            began = time.perf_counter()
            validation = measure_sampled(backbone, head, processor, prompt, sample, args.batch_size)
            validation_seconds += time.perf_counter() - began
            window_start += time.perf_counter() - began
            journal(run, "validation", step=step, **validation)

    if step < steps:
        journal(run, "paused_at_step", step=step, start_step=start_step)
        return
    training_seconds = prior_seconds + time.perf_counter() - started - validation_seconds
    atomic_save(run / "adapter_head.pt", dict(weights(adapter, head), config=config))
    optimizer.zero_grad(set_to_none=True)
    validation = measure_sampled(backbone, head, processor, prompt, sample, args.batch_size)
    info = {"config": config, "samples": count, "steps": steps, "train_loss": loss_sum / count,
            "train_accuracy": correct / count, "sampled_validation": validation,
            "overflow_retries": overflows, "train_seconds": training_seconds, "view_sha256": view_hash,
            "prefix_counts": prefix_counts, "weights_sha256": sha256(run / "adapter_head.pt")}
    atomic_json(completion, info)
    journal(run, "training_complete", **{key: info[key] for key in
            ("samples", "steps", "train_loss", "train_accuracy", "sampled_validation", "train_seconds")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--validate-every", type=int, default=5000)
    parser.add_argument("--validation-samples", type=int, default=200)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, int) and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    train(args)


if __name__ == "__main__":
    main()
