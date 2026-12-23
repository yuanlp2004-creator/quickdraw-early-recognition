"""Train the shared prefix classifier or its terminal-only supervision ablation."""
import argparse
import json
import platform
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from prepare_data import CAP, CLASSES, DATA, ROOT, json_file, sha256


RESULTS = ROOT / "results"
SEEDS = (101, 202, 303, 404, 505)


def block(cin, cout, pool=True):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False),
              nn.BatchNorm2d(cout), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class SketchCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            *block(1, 24), *block(24, 48), *block(48, 80),
            *block(80, 96, pool=False), nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(), nn.Linear(864, 128), nn.ReLU(),
            nn.Dropout(0.15), nn.Linear(128, len(CLASSES)),
        )


def load_split(split, device):
    with np.load(DATA / f"{split}.npz") as arrays:
        indexed = {k: torch.from_numpy(arrays[k]).to(device) for k in arrays.files}
    indexed["y"] = indexed["y"].long()
    indexed["length"] = indexed["length"].long()
    indexed["end"] = indexed["length"].clamp(max=CAP) - 1
    return indexed


def amp(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda")


@torch.inference_mode()
def logits_for(model, split, batch_size, device):
    model.eval()
    logits = []
    n, t, h, w = split["x"].shape
    for pixels in split["x"].view(-1, 1, h, w).split(batch_size):
        with amp(device):
            prediction = model(pixels.float().mul_(1 / 255))
        logits.append(prediction.float())
    return torch.cat(logits).view(n, t, len(CLASSES))


def validation_metrics(model, split, batch_size, device):
    logits = logits_for(model, split, batch_size, device)
    n, t, k = logits.shape
    keep = torch.arange(t, device=device)[None, :] <= split["end"][:, None]
    weight = keep / (split["end"][:, None] + 1)
    truth = split["y"][:, None].expand(n, t)
    loss = F.cross_entropy(logits.reshape(-1, k), truth.reshape(-1), reduction="none")
    acc = logits.argmax(dim=-1) == truth
    return (loss.reshape(n, t) * weight).sum(1).mean().item(), (acc * weight).sum(1).mean().item()


def epoch_views(end, mode):
    early = (torch.rand(len(end), 2, device=end.device) * end[:, None]).long()
    views = torch.cat((early, end[:, None]), dim=1)
    if mode == "terminal":
        views = end[:, None].expand_as(views)
    return views.reshape(-1)


def train_one(mode, seed, epochs, batch_size, data, device, data_fingerprint,
              architecture=SketchCNN, run_tag=None,
              prediction_splits=("model_val", "policy_val", "test"),
              warmup_epochs=0, lr=0.0015, lr_min=0.00008):
    run = RESULTS / f"{run_tag or mode}-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    completion = run / "run.json"
    config = {"mode": mode, "seed": seed, "epochs": epochs, "batch_size": batch_size,
              "lr": lr, "lr_min": lr_min, "weight_decay": 0.0003,
              "data_manifest_sha256": data_fingerprint,
              "model": f"{architecture.__name__}-v1",
              "precision": "bfloat16" if device.type == "cuda" else "float32"}
    if warmup_epochs:
        config["warmup_epochs"] = warmup_epochs
    if completion.exists() and all((run / name).exists() for name in ("best.pt", "predictions.npz")):
        if json.loads(completion.read_text(encoding="utf-8"))["config"] == config:
            print(f"{run.name}: saved run", flush=True)
            return
    torch.manual_seed(seed)
    model = architecture().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
                           fused=device.type == "cuda")
    source = data["train"]
    n = len(source["y"])
    batches_per_epoch = (n * 3 + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=(epochs - warmup_epochs) * batches_per_epoch, eta_min=config["lr_min"])
    if warmup_epochs:
        steps_to_peak = warmup_epochs * batches_per_epoch
        warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.02, total_iters=steps_to_peak)
        schedule = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, schedule], [steps_to_peak])
    seen_rows = torch.arange(n, device=device).repeat_interleave(3)
    best_loss, best_epoch = float("inf"), 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        times = epoch_views(source["end"], mode)
        steps = torch.randperm(len(times), device=device)
        running_loss = torch.zeros((), device=device)
        for indices in steps.split(batch_size):
            rows = seen_rows[indices]
            pixels = source["x"][rows, times[indices]][:, None].float().mul_(1 / 255)
            flip = torch.rand(len(rows), 1, 1, 1, device=device) < 0.5
            pixels = torch.where(flip, pixels.flip(dims=(3,)), pixels)
            opt.zero_grad(set_to_none=True)
            with amp(device):
                result = model(pixels)
                loss = F.cross_entropy(result, source["y"][rows])
            loss.backward()
            opt.step()
            schedule.step()
            running_loss += loss.detach() * len(rows)
        val_loss, val_acc = validation_metrics(model, data["model_val"], batch_size, device)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), run / "best.partial.pt")
            (run / "best.partial.pt").replace(run / "best.pt")
        train_loss = running_loss.item() / len(times)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"{run.name} epoch {epoch:2d}/{epochs}: loss={train_loss:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, best={best_epoch} "
              f"elapsed={time.perf_counter() - start:.0f}s", flush=True)

    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    predictions = {}
    for split in prediction_splits:
        predictions[f"{split}_logits"] = logits_for(model, data[split], batch_size, device).cpu().numpy()
        for name in ("y", "length", "key"):
            predictions[f"{split}_{name}"] = data[split][name].cpu().numpy()
    np.savez_compressed(run / "predictions.partial.npz", **predictions)
    (run / "predictions.partial.npz").replace(run / "predictions.npz")
    json_file(completion, {"config": config, "history": history, "best_epoch": best_epoch,
                           "parameters": sum(p.numel() for p in model.parameters()),
                           "seconds": time.perf_counter() - start,
                           "python": platform.python_version(), "torch": torch.__version__,
                           "cuda": torch.version.cuda, "device": str(device),
                           "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                           "predictions_sha256": sha256(run / "predictions.npz")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prefix", "terminal"), default="prefix")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.backends.cudnn.benchmark = False
    data = {split: load_split(split, device) for split in ("train", "model_val", "policy_val", "test")}
    data_fingerprint = sha256(DATA / "manifest.json")
    for seed in args.seeds:
        train_one(args.mode, seed, args.epochs, args.batch_size, data, device, data_fingerprint)


if __name__ == "__main__":
    main()
