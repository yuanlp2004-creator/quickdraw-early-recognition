"""Prospective first-stroke test. Match continued head training with and without visual LoRA."""
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train_qwen import (RUN, MODEL, DTYPE, load_model, restore_weights, encode_prefixes,
                        classify_prompt, DATA, sha256, atomic_save, atomic_json, journal, train_batch)

OUT = RUN.parent / "first_qwen-101"
SEED, PER_CLASS, BATCH = 101, 400, 2
DEPTHS = (20, 21, 22, 23)
RANK, ALPHA = 8, 16


class VisualLoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, RANK, bias=False, device="cuda", dtype=torch.float32)
        self.up = nn.Linear(RANK, base.out_features, bias=False, device="cuda", dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        delta = self.up(self.down(x.float())) * (ALPHA / RANK)
        return self.base(x) + delta.to(x.dtype)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_lora(backbone):
    for i in DEPTHS:
        attn = backbone.visual.blocks[i].attn
        for slot in ("qkv", "proj"):
            setattr(attn, slot, VisualLoRA(getattr(attn, slot)))
    trainable = {k: v for k, v in backbone.named_parameters() if v.requires_grad}
    assert len(trainable) == len(DEPTHS) * 4
    assert all(k.startswith("visual.blocks.") for k in trainable)
    return trainable


def extract_train():
    with np.load(DATA / "scale_train.npz") as a:
        rng = np.random.default_rng(SEED)
        y = a["y"]
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), PER_CLASS, replace=False)
                              for c in range(10)])
        rng.shuffle(idx)
        return a["x"][idx, 0], y[idx], a["key"][idx]


def schedule(step, total):
    if step < 100:
        return 1e-4 * (step + 1) / 100
    return 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step - 100) / (total - 101)))


def train_arm(tag, backbone, head, extra, inputs, images, labels, protocol):
    final = OUT / f"{tag}.pt"
    saved = OUT / f"{tag}_resume.pt"
    params = list(head.parameters()) + list(extra.values())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    start, losses, retries, elapsed = 0, 0., 0, 0.
    if final.exists() or saved.exists():
        record = torch.load(final if final.exists() else saved, map_location="cpu", weights_only=True)
        assert record["protocol"] == protocol and set(record["extra"]) == set(extra)
        head.load_state_dict(record["head"])
        with torch.no_grad():
            for name, param in extra.items():
                param.copy_(record["extra"][name])
        if final.exists():
            return
        start, losses, retries, elapsed = (record[k] for k in ("step", "losses", "retries", "seconds"))
        opt.load_state_dict(record["opt"])
        scaler.load_state_dict(record["scaler"])
    total = len(labels) // BATCH
    journal(OUT, "start", arm=tag, step=start, total_steps=total,
            trainable=sum(p.numel() for p in params))
    begin = time.perf_counter()
    for i in range(start, total):
        chunk = slice(i * BATCH, (i + 1) * BATCH)
        opt.param_groups[0]["lr"] = schedule(i, total)
        truth = torch.as_tensor(labels[chunk], device="cuda", dtype=torch.long)
        loss, _, overflow = train_batch(backbone, head, opt, scaler, params, inputs(images[chunk]), truth)
        retries += overflow
        losses += loss
        if (i + 1) % 100 == 0 or i == 0:
            journal(OUT, "train", arm=tag, step=i + 1, mean_loss=losses / (i + 1), retries=retries,
                    seconds=elapsed + time.perf_counter() - begin,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        if (i + 1) % 250 == 0 or i + 1 == total:
            state = dict(step=i + 1, head=head.state_dict(), extra={k: p.detach() for k, p in extra.items()},
                         protocol=protocol, losses=losses, retries=retries,
                         seconds=elapsed + time.perf_counter() - begin)
            if i + 1 == total:
                assert (not extra or all(torch.isfinite(p).all() and p.count_nonzero() for p in extra.values()))
                atomic_save(final, state)
            else:
                atomic_save(saved, dict(state, opt=opt.state_dict(), scaler=scaler.state_dict()))
    opt.zero_grad(set_to_none=True)


@torch.inference_mode()
def predict(backbone, heads, images, inputs, tag):
    values = {k: [] for k in heads}
    for start in range(0, len(images), 8):
        states = backbone(**inputs(images[start:start+8]), use_cache=False).last_hidden_state[:, -1].float()
        for name, head in heads.items():
            values[name].append(head(states).cpu().numpy())
        if (start + 8) % 1000 == 0:
            journal(OUT, "scored", group=tag, n=start + 8)
    result = {name: np.concatenate(parts) for name, parts in values.items()}
    assert all(np.isfinite(x).all() for x in result.values())
    return result


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    info = read(RUN / "run.json")
    source = RUN / "adapter_head.pt"
    verify = read(MODEL / "download_verified.json")
    assert verify["revision"] == info["config"]["revision"]
    assert sha256(MODEL / verify["checkpoint"]) == verify["sha256"]
    assert sha256(source) == info["weights_sha256"]
    assert sha256(DATA / "scale_train.npz") == info["config"]["data_sha256"]["scale_train"]
    images, labels, keys = extract_train()
    first = read(DATA / "first_manifest.json")
    assert first["prior_ids"] == 121000 and first["new_ids"] == 6000
    protocol = dict(seed=SEED, stage=1, per_class=PER_CLASS, batch=BATCH,
                    order_sha256=hashlib.sha256(keys.tobytes()).hexdigest(),
                    train_sha256=info["config"]["data_sha256"]["scale_train"],
                    first_sha256=first["raster_sha256"], original_sha256=info["weights_sha256"],
                    blocks=list(DEPTHS), projections=["qkv", "proj"], rank=RANK, alpha=ALPHA,
                    steps=len(labels)//BATCH, lr_peak=1e-4, lr_min=1e-5, warmup=100,
                    selection="fixed last step in both arms", implementation=1)
    plan = OUT / "protocol.json"
    if plan.exists() and protocol != read(plan):
        raise ValueError("Protocol changed")
    atomic_json(plan, protocol)
    if (OUT / "evaluation.json").exists():
        for name, value in read(OUT / "evaluation.json")["sha256"].items():
            assert sha256(OUT / name) == value
        print("Completed first-stroke comparison verified", flush=True)
        return
    processor, adapter, backbone, original = load_model(training=False)
    restore_weights(adapter, original, torch.load(source, map_location="cpu", weights_only=True))
    adapter.requires_grad_(False)
    backbone.eval()
    prompt = classify_prompt(processor)
    def inputs(batch):
        return encode_prefixes(processor, prompt, batch, DTYPE)
    head_only, joint = copy.deepcopy(original), copy.deepcopy(original)
    train_arm("head", backbone, head_only, {}, inputs, images, labels, protocol)
    probe = inputs(images[:BATCH])
    with torch.no_grad():
        reference = backbone(**probe, use_cache=False).last_hidden_state[:, -1].clone()
    torch.manual_seed(SEED)
    extra = add_lora(backbone)
    with torch.no_grad():
        actual = backbone(**probe, use_cache=False).last_hidden_state[:, -1]
        torch.testing.assert_close(reference, actual, rtol=0, atol=0)
    train_arm("joint", backbone, joint, extra, inputs, images, labels, protocol)
    # Both arms are now fixed. Only now access fresh test inputs and compute predictions.
    assert sha256(DATA / "first_test.npz") == protocol["first_sha256"]
    with np.load(DATA / "first_test.npz") as a:
        x, key, y = a["x"], a["key"], a["y"]
    assert not np.intersect1d(key, keys).size
    torch.cuda.empty_cache()
    outputs = predict(backbone, {"joint": joint}, x, inputs, "joint")
    with torch.no_grad():
        for name, param in extra.items():
            if name.endswith(".up.weight"):
                param.zero_()
        torch.testing.assert_close(reference, backbone(**probe, use_cache=False).last_hidden_state[:, -1],
                                   rtol=0, atol=0)
    outputs.update(predict(backbone, {"original": original, "head": head_only}, x, inputs, "frozen"))
    np.savez_compressed(OUT / "first_predictions.npz", y=y, key=key, train_key=keys, **outputs)
    accuracies = {k: float((v.argmax(1) == y).mean()) for k, v in outputs.items()}
    paths = ["first_predictions.npz", "protocol.json", "head.pt", "joint.pt"]
    atomic_json(OUT / "evaluation.json", dict(accuracy=accuracies, n=len(y),
                visual_parameters=sum(v.numel() for v in extra.values()),
                sha256={p: sha256(OUT / p) for p in paths}))
    journal(OUT, "complete", **accuracies)


if __name__ == "__main__":
    main()
