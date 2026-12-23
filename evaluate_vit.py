"""Freeze each ViT policy on the original policy splits and evaluate two disjoint tests."""
import json
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from prepare_data import DATA, CAP, sha256, json_file
from train import load_split, logits_for, amp
from train_scaled import WideSketchCNN
from train_vit import MODELS
from evaluate import RESULTS, write_csv, stage_rows, split_scores
from waiting_value import fit_and_select, evaluate

SEEDS = {"vit_matched": (101, 202, 303), "vit_tiny": (101,)}
PRED = "vit_predictions"
POLICY = "vit_study"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def get_model(tag, seed, device):
    folder = RESULTS / f"{tag}-{seed}"
    if read(folder / "run.json")["config"]["data_manifest_sha256"] != sha256(DATA / "scale_manifest.json"):
        raise ValueError("Training manifest changed")
    cls = WideSketchCNN if tag == "scale_wide" else MODELS[tag]
    model = cls().to(device=device, memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location=device))
    return model


def score(tag, seed, device, names, stem):
    folder = RESULTS / f"{tag}-{seed}"
    archive = folder / (stem + ".npz")
    info = folder / (stem + ".json")
    signature = {"weights": sha256(folder / "best.pt"),
                 "splits": {name: sha256(DATA / (name + ".npz")) for name in names}}
    if archive.exists() and info.exists():
        prev = read(info)
        if prev["inputs"] == signature and prev["sha256"] == sha256(archive):
            return
    model = get_model(tag, seed, device)
    output = {}
    for name in names:
        data = load_split(name, device)
        logits = logits_for(model, data, 256, device).cpu().numpy()
        assert np.isfinite(logits).all()
        output[name + "_logits"] = logits
        for k in ("key", "length", "y"):
            output[name + "_" + k] = data[k].cpu().numpy()
        del data
    np.savez_compressed(archive, **output)
    json_file(info, dict(inputs=signature, sha256=sha256(archive)))


@torch.inference_mode()
def first_test_and_latency(device):
    first_hash = sha256(DATA / "first_test.npz")
    assert first_hash == read(DATA / "first_manifest.json")["raster_sha256"]
    with np.load(DATA / "first_test.npz") as data:
        x = torch.from_numpy(data["x"][:, None]).to(device)
        out = {k: data[k] for k in ("key", "y")}
    with np.load(DATA / "scale_model_val.npz") as data:
        sample = data["x"][np.random.default_rng(101).choice(len(data["y"]),100,replace=False),0]
    archs = {"scale_wide": (101, 202, 303), **SEEDS}
    weights = {}
    for tag, seeds in archs.items():
        for seed in seeds:
            model = get_model(tag, seed, device)
            name = f"{tag}-{seed}"
            weights[name] = sha256(RESULTS / name / "best.pt")
            with amp(device):
                out[name] = torch.cat([model(batch.float().mul_(1/255)).float()
                                       for batch in x.split(256)]).cpu().numpy()
    np.savez_compressed(RESULTS / "first_models.npz", **out)
    models = {tag: get_model(tag, 101, device) for tag in archs}
    times = {tag: [] for tag in models}
    for i, pixels in enumerate(sample):
        order = list(models)
        for tag in order[i%3:] + order[:i%3]:
            start = time.perf_counter()
            image = torch.from_numpy(pixels[None, None]).to(device).float().mul_(1/255)
            with amp(device):
                models[tag](image).float().cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 20:
                times[tag].append((time.perf_counter() - start) * 1000)
    timing = {k: dict(n=len(v), median_ms=float(np.median(v)), p90_ms=float(np.percentile(v,90)))
              for k,v in times.items()}
    json_file(RESULTS / "first_models.json", dict(weights=weights, first_sha256=first_hash,
              sha256=sha256(RESULTS / "first_models.npz"), latency=timing, device=str(device)))
    print(timing, flush=True)


def main():
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit_names = ("value_fit", "value_val")
    splits = (*fit_names, "final_test")
    manifests = {k:v for stem in ("scale", "value")
                 for k,v in read(DATA / f"{stem}_manifest.json")["raster_sha256"].items()}
    for name in splits:
        assert sha256(DATA / f"{name}.npz") == manifests[name]
    policies = {}
    for tag, seeds in SEEDS.items():
        policies[tag] = {}
        for seed in seeds:
            score(tag, seed, device, fit_names, PRED)
            policies[tag][seed] = fit_and_select(seed, tag, PRED, POLICY)
    json_file(RESULTS / "vit_frozen.json", policies)
    aggregates = ([], [], [])
    prefixes = []
    for tag, seeds in SEEDS.items():
        for seed in seeds:
            folder = RESULTS / f"{tag}-{seed}"
            score(tag, seed, device, ("final_test",), "vit_test")
            with np.load(folder / "vit_test.npz") as test, np.load(folder / f"{PRED}.npz") as fit:
                assert not any(np.intersect1d(test["final_test_key"], fit[k+"_key"]).size for k in fit_names)
                np.savez_compressed(folder / "vit_complete.npz", **fit, **test)
                prefixes.extend(stage_rows(split_scores(test, "final_test", CAP), tag, seed, CAP))
        for dest, rows in zip(aggregates, evaluate(seeds, policies[tag], tag, "vit_complete",
                                                 POLICY, test_split="final_test")):
            dest.extend(rows)
    for name, rows in zip(("policies","intervals","decisions","prefixes"),(*aggregates,prefixes)):
        write_csv(RESULTS / f"vit_{name}.csv", rows)
    first_test_and_latency(device)
    print("ViT evaluation complete", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        main()
