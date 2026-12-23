"""Measure local 16-bit LoRA training on the course experiment's sketch prefixes."""
from pathlib import Path
import argparse
from collections import defaultdict
from contextlib import ExitStack
import gc
import importlib.metadata
import inspect
import json
import platform
import time
from types import MethodType
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
import transformers
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "train.npz"
MIB = 1024 * 1024
SIDE = 224
CLASSES = "bear, bird, butterfly, cat, crab, dog, elephant, fish, panda, rabbit"
PROMPT = f"Classify this partial animal sketch. The ten possible classes are: {CLASSES}."
LORA_MODULES = (
    r"model\.language_model\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
)
QWEN_DELTA_DISPATCH = qwen.torch_chunk_gated_delta_rule


def classify_prompt(processor):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode_prefixes(processor, prompt, ink_images, dtype):
    images = []
    for ink in ink_images:
        gray = Image.fromarray(255 - ink).resize((SIDE, SIDE), Image.Resampling.BICUBIC)
        images.append(gray.convert("RGB"))
    inputs = processor(images=images, text=[prompt] * len(images), return_tensors="pt", padding=True)
    return {key: value.to(device="cuda", dtype=dtype if value.is_floating_point() else value.dtype)
            for key, value in inputs.items() if isinstance(value, torch.Tensor)}


class SketchBatches:
    def __init__(self, processor, dtype):
        self.processor = processor
        self.dtype = dtype
        self.rng = np.random.default_rng(109)
        with np.load(DATA) as f:
            self.data = {name: f[name] for name in ("x", "y", "length")}
        self.prompt = classify_prompt(processor)

    def batch(self, size):
        i = self.rng.integers(len(self.data["y"]), size=size)
        stage = self.rng.choice((1, 2, 3, 5), size=size)
        stage = np.minimum(stage, self.data["length"][i]) - 1
        encoded = encode_prefixes(self.processor, self.prompt, self.data["x"][i, stage], self.dtype)
        labels = torch.as_tensor(self.data["y"][i], dtype=torch.long, device="cuda")
        return encoded, labels


def forward(backbone, head, encoded):
    states = backbone(**encoded, use_cache=False).last_hidden_state
    return head(states[:, -1].float())


def linear_patch_embed(module, pixels):
    weight = module.proj.weight.flatten(1)
    return F.linear(pixels.reshape(-1, weight.shape[1]).to(weight.dtype), weight, module.proj.bias)


def profile_forward(backbone, head, encoded):
    timings = defaultdict(list)

    def start():
        torch.cuda.synchronize()
        return time.perf_counter()

    def finish(name, began):
        timings[name].append((start() - began) * 1000)

    def hook(stack, module, name):
        began = 0

        def before(*args):
            nonlocal began
            began = start()

        def after(*args):
            finish(name, began)

        stack.enter_context(module.register_forward_pre_hook(before))
        stack.enter_context(module.register_forward_hook(after))

    def wrapped(function, name):
        def call(*args, **kwargs):
            began = start()
            value = function(*args, **kwargs)
            finish(name, began)
            return value
        return call

    with torch.no_grad(), ExitStack() as stack:
        forward(backbone, head, encoded)
        hook(stack, backbone.visual, "vision")
        hook(stack, backbone.visual.patch_embed, "vision_patch_embed")
        hook(stack, backbone.visual.merger, "vision_merger")
        for block in backbone.visual.blocks:
            hook(stack, block, "vision_block")
            hook(stack, block.attn, "vision_attention")
            hook(stack, block.mlp, "vision_mlp")
        hook(stack, backbone.language_model, "language")
        for layer in backbone.language_model.layers:
            hook(stack, layer, "decoder_layer")
            hook(stack, layer.mlp, "mlp")
            if layer.block_type == "linear_attention":
                hook(stack, layer.linear_attn, "linear_attention")
            else:
                hook(stack, layer.self_attn, "full_attention")
        for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
            stack.enter_context(patch.object(qwen, name, wrapped(getattr(qwen, name), name)))
        began = start()
        forward(backbone, head, encoded)
        finish("whole_forward", began)
    return {name: {"calls": len(values), "total_ms": sum(values),
                   "median_ms": float(np.median(values))} for name, values in timings.items()}


def compare_delta_kernels(backbone, head, adapter_parameter, data):
    encoded, labels = data.batch(2)
    accelerated = qwen.torch_chunk_gated_delta_rule
    native = inspect.unwrap(QWEN_DELTA_DISPATCH)

    def evaluate_delta(implementation):
        qwen.torch_chunk_gated_delta_rule = implementation
        logits = forward(backbone, head, encoded)
        loss = F.cross_entropy(logits, labels)
        gradient, = torch.autograd.grad(loss, adapter_parameter)
        return logits.detach(), gradient.detach().flatten().float(), loss.item()

    try:
        fast_logits, fast_gradient, fast_loss = evaluate_delta(accelerated)
        ref_logits, ref_gradient, ref_loss = evaluate_delta(native)
    finally:
        qwen.torch_chunk_gated_delta_rule = accelerated
    return {
        "prefixes": len(labels),
        "same_top_class": int((fast_logits.argmax(-1) == ref_logits.argmax(-1)).sum()),
        "relative_logit_l2": ((fast_logits - ref_logits).norm() / ref_logits.norm()).item(),
        "loss_abs_diff": abs(fast_loss - ref_loss),
        "adapter_grad_cosine": F.cosine_similarity(fast_gradient, ref_gradient, dim=0).item(),
    }


def measure(backbone, head, opt, scaler, data, size, steps, warmup, profile_steps):
    profile = {}

    def step(timing=False):
        started = time.perf_counter()

        def mark(stage):
            nonlocal started
            if timing:
                torch.cuda.synchronize()
                now = time.perf_counter()
                profile.setdefault(stage, []).append((now - started) * 1000)
                started = now

        encoded, y = data.batch(size)
        mark("preprocess_and_transfer_ms")
        opt.zero_grad(set_to_none=True)
        logits = forward(backbone, head, encoded)
        loss = F.cross_entropy(logits, y)
        mark("forward_ms")
        scaler.scale(loss).backward()
        mark("backward_ms")
        scaler.step(opt)
        scaler.update()
        mark("optimizer_ms")
        return loss.detach(), encoded["input_ids"].shape[-1]

    warmup_started = time.perf_counter()
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_started
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    before = head.weight.detach().clone()
    adapter_parameter = next(p for p in opt.param_groups[0]["params"][:-2] if p.grad is not None)
    before_adapter = adapter_parameter.detach().clone()
    started = time.perf_counter()
    for _ in range(steps):
        start = time.perf_counter()
        loss, tokens = step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        losses.append(loss.item())
    dt = time.perf_counter() - started
    assert not torch.equal(before, head.weight)
    assert not torch.equal(before_adapter, adapter_parameter)
    assert np.isfinite(losses).all()
    reserved = torch.cuda.max_memory_reserved() / MIB
    allocated = torch.cuda.max_memory_allocated() / MIB
    free, total = torch.cuda.mem_get_info()
    for _ in range(profile_steps):
        step(timing=True)
    return {"batch_size": size, "status": "ok", "steps": steps, "warmup": warmup,
            "warmup_seconds": warmup_seconds,
            "tokens_per_prefix": tokens, "samples_per_second": size * steps / dt,
            "median_step_ms": float(np.median(times) * 1000),
            "p90_step_ms": float(np.quantile(times, .9) * 1000),
            "peak_allocated_mib": allocated, "peak_reserved_mib": reserved,
            "free_after_mib": free / MIB, "device_total_mib": total / MIB,
            "loss_range": [min(losses), max(losses)],
            "phase_medians_ms": {key: float(np.median(values)) for key, values in profile.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("0.8B", "2B"), default="0.8B")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--delta-attention", choices=("torch", "fla"), default="torch")
    parser.add_argument("--compare-delta-kernels", action="store_true")
    parser.add_argument("--linear-patch-embed", action="store_true")
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 2, 4, 8))
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--infer-runs", type=int, default=20)
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--trace-forward", type=Path)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "training_benchmark.json")
    args = parser.parse_args()
    if args.compare_delta_kernels and args.delta_attention != "fla":
        parser.error("--compare-delta-kernels requires --delta-attention fla")
    if args.delta_attention == "fla":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        qwen.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    else:
        qwen.torch_chunk_gated_delta_rule = inspect.unwrap(QWEN_DELTA_DISPATCH)
    torch.manual_seed(105)
    torch.set_num_threads(6)
    model_directory = ROOT / f"Qwen3.5-{args.size}"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    initial_free, total = torch.cuda.mem_get_info()
    processor = AutoProcessor.from_pretrained(str(model_directory), local_files_only=True)
    started = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_directory), local_files_only=True, dtype=dtype, device_map={"": 0},
        attn_implementation="sdpa", use_kernels=False)
    patch_embed = model.model.visual.patch_embed
    patch_comparison = None
    if args.linear_patch_embed:
        projection = patch_embed.proj
        assert projection.groups == 1 and projection.padding == (0, 0, 0)
        assert projection.dilation == (1, 1, 1) and projection.stride == projection.kernel_size
        verification = SketchBatches(processor, dtype)
        with torch.no_grad():
            sample, _ = verification.batch(2)
            pixel_values = sample["pixel_values"]
            reference = patch_embed(pixel_values).float()
            actual = linear_patch_embed(patch_embed, pixel_values).float()
            patch_comparison = {
                "prefixes": 2,
                "max_abs_difference": (actual - reference).abs().max().item(),
                "relative_l2": ((actual - reference).norm() / reference.norm()).item(),
            }
        assert patch_comparison["relative_l2"] < 0.005, patch_comparison
        patch_embed.forward = MethodType(linear_patch_embed, patch_embed)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    data = SketchBatches(processor, dtype)
    loaded_mib = torch.cuda.memory_allocated() / MIB

    # Time the same single-prefix, non-generative readout used by the classifier.
    model.eval()
    inference_times = []
    with torch.inference_mode():
        for index in range(args.infer_runs):
            start = time.perf_counter()
            image, _ = data.batch(1)
            hidden = model.model(**image, use_cache=False).last_hidden_state
            model.lm_head(hidden[:, -1])
            torch.cuda.synchronize()
            if index >= min(4, args.infer_runs // 2):
                inference_times.append(time.perf_counter() - start)
    adapter = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                               target_modules=LORA_MODULES, bias="none"))
    model = adapter.get_base_model()
    assert not any(p.requires_grad for p in model.model.visual.parameters())
    lora = [p for p in adapter.parameters() if p.requires_grad]
    assert len(lora) > 0
    backbone = model.model
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.train()
    head = nn.Linear(model.config.text_config.hidden_size, 10, device="cuda")
    head.train()
    opt = torch.optim.AdamW([*lora, *head.parameters()], lr=2e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=2**8, enabled=dtype == torch.float16)
    baseline_free, _ = torch.cuda.mem_get_info()
    try:
        fla_version = importlib.metadata.version("flash-linear-attention")
    except importlib.metadata.PackageNotFoundError:
        fla_version = None
    info = {
        "device": torch.cuda.get_device_name(),
        "model": model_directory.name,
        "system": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "revision": json.loads((model_directory / "download_verified.json").read_text(
            encoding="utf-8"))["revision"],
        "precision": f"{args.dtype.upper()} backbone, FP32 head/adapters with PEFT default adapter dtype",
        "attention_backend": "PyTorch SDPA; Transformers remote kernels disabled",
        "delta_attention": "FLA Triton" if args.delta_attention == "fla" else "PyTorch reference",
        "vision_patch_projection": "linear" if args.linear_patch_embed else "conv3d",
        "vision_patch_comparison": patch_comparison,
        "local_fla_version": fla_version,
        "gradient_checkpointing": args.checkpointing,
        "input_resolution": [SIDE, SIDE],
        "trainable_parameters": sum(p.numel() for p in (*lora, *head.parameters())),
        "lora_rank": 8,
        "train_step": "PIL resize + processor + transfer + forward + cross entropy + backward + fused AdamW",
        "initial_free_mib": initial_free / MIB,
        "device_total_mib": total / MIB,
        "loaded_model_mib": loaded_mib,
        "free_before_training_mib": baseline_free / MIB,
        "weights_load_seconds": load_seconds,
        "single_prefix_inference_median_ms": (float(np.median(inference_times) * 1000)
                                             if inference_times else None),
        "single_prefix_inference_p90_ms": (float(np.quantile(inference_times, .9) * 1000)
                                          if inference_times else None),
        "runs": [],
    }
    print({k: v for k, v in info.items() if k != "runs"}, flush=True)
    if args.trace_forward:
        encoded, _ = data.batch(args.batches[0])
        trace = profile_forward(backbone, head, encoded)
        args.trace_forward.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        print(trace, flush=True)
    for size in args.batches:
        gc.collect()
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        try:
            row = measure(backbone, head, opt, scaler, data, size, args.steps, args.warmup,
                          args.profile_steps)
        except torch.cuda.OutOfMemoryError:
            row = {"batch_size": size, "status": "out_of_memory"}
        info["runs"].append(row)
        args.output.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(row, flush=True)
        if row["status"] == "out_of_memory":
            break
    if args.compare_delta_kernels and info["runs"][0]["status"] == "ok":
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        comparison = compare_delta_kernels(backbone, head, lora[1], data)
        info["delta_kernel_comparison"] = comparison
        args.output.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(comparison, flush=True)


if __name__ == "__main__":
    main()
