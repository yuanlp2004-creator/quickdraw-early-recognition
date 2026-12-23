"""Score independent sketch prefixes and compare Qwen3.5 and wide-CNN stopping policies."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from train_qwen import (CAP, CLASSES, DATA, DTYPE, RUN, SEED, atomic_json, classify_prompt,
                        encode_prefixes, forward, journal, load_model, restore_weights, sha256)
from evaluate import RESULTS, split_scores, stage_rows, write_csv
from waiting_value import evaluate, fit_and_select, read_arrays


FIT_SPLITS = ("value_fit", "value_val")
TEST_SPLIT = "final_test"
MODEL_VALIDATION = "scale_model_val"
PREDICTIONS = "qwen_predictions"
POLICY = "qwen_study"
MODEL_TAG = "qwen_2b"


def write_npz(path, **fields):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **fields)
    temporary.replace(path)


def logits_for(processor, prompt, backbone, head, images):
    encoded = encode_prefixes(processor, prompt, images, DTYPE)
    return forward(backbone, head, encoded).cpu().numpy()


@torch.inference_mode()
def pick_batch_size(run, processor, prompt, backbone, head, path):
    with np.load(path) as arrays:
        sample = arrays["x"][:192, 0]
    best = (0.0, 2)
    for size in (2, 4, 8, 12, 16, 24):
        try:
            logits_for(processor, prompt, backbone, head, sample[:size])
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for index in range(8):
                logits_for(processor, prompt, backbone, head, sample[index * size:(index + 1) * size])
            speed = 8 * size / (time.perf_counter() - start)
            free = torch.cuda.mem_get_info()[0] / 2**20
            journal(run, "score_probe", batch_size=size, samples_per_second=speed, free_mib=free,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
            if free >= 300 and speed > best[0]:
                best = speed, size
        except torch.cuda.OutOfMemoryError:
            journal(run, "score_probe_oom", batch_size=size)
            break
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        if free < 300:
            break
    return best[1]


@torch.inference_mode()
def score_split(run, split, processor, prompt, backbone, head, batch_size, signature):
    path = DATA / f"{split}.npz"
    if sha256(path) != signature["data"][split]:
        raise ValueError(f"Data hash differs from manifest for {split}")
    with np.load(path) as arrays:
        images, labels, lengths, keys = (arrays[k] for k in ("x", "y", "length", "key"))
    end = np.minimum(lengths, CAP)
    row, stage = np.nonzero(np.arange(CAP) < end[:, None])
    result = run / f"scores_{split}.npz"
    cursor = run / f"scoring_{split}.npz"
    fingerprint = json.dumps({"weights": signature["weights"], "data": signature["data"][split],
                              "model_code": signature["model_code"], "resolution": signature["resolution"],
                              "batch_size": batch_size}, sort_keys=True)
    if result.exists():
        with np.load(result) as previous:
            if previous["fingerprint"].item() != fingerprint:
                raise ValueError(f"Scored output uses other data or weights: {result}")
        return result
    logits = np.zeros((len(keys), CAP, len(CLASSES)), dtype=np.float32)
    offset = 0
    if cursor.exists():
        with np.load(cursor) as checkpoint:
            if checkpoint["fingerprint"].item() != fingerprint:
                raise ValueError(f"Scoring checkpoint uses other data or weights: {cursor}")
            logits, offset = checkpoint["logits"], checkpoint["offset"].item()
    previous = offset
    save_at = offset + 2048
    started = time.perf_counter()
    actual_batch = batch_size
    journal(run, "scoring", split=split, scored=offset, total=len(row), batch_size=actual_batch)
    while offset < len(row):
        end_batch = min(offset + actual_batch, len(row))
        chunk = slice(offset, end_batch)
        try:
            values = logits_for(processor, prompt, backbone, head, images[row[chunk], stage[chunk]])
        except torch.cuda.OutOfMemoryError:
            if actual_batch == 1:
                raise
            actual_batch = max(1, actual_batch // 2)
            journal(run, "score_batch_reduced", split=split, scored=offset, batch_size=actual_batch)
        else:
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite logits in {split}, offset={offset}")
            logits[row[chunk], stage[chunk]] = values
            offset = end_batch
            if offset >= save_at or offset == len(row):
                write_npz(cursor, offset=offset, logits=logits, fingerprint=fingerprint)
                rate = (offset - previous) / (time.perf_counter() - started)
                journal(run, "score_progress", split=split, scored=offset, total=len(row),
                        samples_per_second=rate, eta_seconds=(len(row) - offset) / rate)
                save_at = offset + 2048
            continue
        gc.collect()
        torch.cuda.empty_cache()
    tail_row, tail_stage = np.nonzero(np.arange(CAP) >= end[:, None])
    logits[tail_row, tail_stage] = logits[tail_row, end[tail_row] - 1]
    write_npz(result, logits=logits, y=labels, length=lengths, key=keys, fingerprint=fingerprint)
    cursor.unlink(missing_ok=True)
    return result


def combine(run, paths, name):
    arrays = {}
    for split, path in paths.items():
        with np.load(path) as source:
            arrays.update({f"{split}_{key}": source[key] for key in ("logits", "y", "length", "key")})
    output = run / f"{name}.npz"
    if not output.exists():
        write_npz(output, **arrays)
    return arrays


def comparison_intervals(run, qwen_rows):
    with (RESULTS / "scale_decisions.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = [row for row in csv.DictReader(stream)
                    if row["model"] in ("scale_wide", "ensemble_wide") and row["seed"] == str(SEED)]
    keys = [int(row["key_id"]) for row in qwen_rows]
    labels = np.asarray([row["class"] for row in qwen_rows])
    output = []
    for model in ("scale_wide", "ensemble_wide"):
        indexed = {int(row["key_id"]): row for row in baseline if row["model"] == model}
        if sorted(indexed) != sorted(keys):
            raise ValueError(f"Different test IDs in {model} and Qwen decisions")
        paired = [indexed[key] for key in keys]
        if not np.array_equal(labels, [row["class"] for row in paired]):
            raise ValueError(f"Different test labels in {model} and Qwen decisions")
        for policy in ("uniform", "waiting_value"):
            differences = np.array([[int(a[f"{policy}_wrong"]) - int(b[f"{policy}_wrong"]),
                                     int(a[f"{policy}_strokes"]) - int(b[f"{policy}_strokes"])]
                                    for a, b in zip(qwen_rows, paired)], dtype=np.float64)
            rng = np.random.default_rng(851)
            means = np.zeros((5000, 2))
            for label in CLASSES:
                group = differences[labels == label]
                for offset in range(0, len(means), 250):
                    draws = rng.integers(len(group), size=(250, len(group)))
                    means[offset:offset + 250] += group[draws].sum(axis=1) / len(keys)
            low, high = np.quantile(means, (0.025, 0.975), axis=0)
            error, strokes = differences.mean(axis=0)
            output.append({"cnn": model, "seed": SEED, "budget": 18, "policy": policy,
                           "n": len(keys), "qwen_minus_cnn_error": error, "error_ci_lo": low[0],
                           "error_ci_hi": high[0], "qwen_minus_cnn_strokes": strokes,
                           "strokes_ci_lo": low[1], "strokes_ci_hi": high[1]})
    write_csv(run / "comparison_intervals.csv", output)


@torch.inference_mode()
def inference_latency(processor, prompt, backbone, head):
    from train import amp
    from train_scaled import WideSketchCNN

    cuda = torch.device("cuda")
    cnn = WideSketchCNN().to(device=cuda, memory_format=torch.channels_last).eval()
    cnn.load_state_dict(torch.load(RESULTS / "scale_wide-101" / "best.pt", map_location="cpu",
                                   weights_only=True))
    with np.load(DATA / f"{MODEL_VALIDATION}.npz") as arrays:
        rows = np.random.default_rng(SEED).choice(len(arrays["y"]), 100, replace=False)
        images = arrays["x"][rows, 0]
    times = {"qwen_2b": [], "scale_wide": []}
    for index, image in enumerate(images):
        for name in (tuple(times) if index % 2 == 0 else tuple(reversed(times))):
            start = time.perf_counter()
            if name == "qwen_2b":
                logits_for(processor, prompt, backbone, head, image[None])
            else:
                pixels = torch.from_numpy(image[None, None]).to(cuda).float().mul_(1 / 255)
                with amp(cuda):
                    cnn(pixels).float().cpu()
            torch.cuda.synchronize()
            if index >= 20:
                times[name].append((time.perf_counter() - start) * 1000)
    return {name: {"n": len(values), "median_ms": float(np.median(values)),
                   "p90_ms": float(np.quantile(values, 0.9))} for name, values in times.items()}


def study(batch_override):
    run = RUN
    training = json.loads((run / "run.json").read_text(encoding="utf-8"))
    weight_path = run / "adapter_head.pt"
    if training["samples"] != 80000 or sha256(weight_path) != training["weights_sha256"]:
        raise ValueError("A verified, completed 80,000-drawing training run is required")
    payload = torch.load(weight_path, weights_only=True, map_location="cpu")
    if payload["config"] != training["config"]:
        raise ValueError("Weights and training metadata disagree")
    torch.set_num_threads(6)
    processor, adapter, backbone, head = load_model(training=False)
    restore_weights(adapter, head, payload)
    del payload
    prompt = classify_prompt(processor)
    data_hashes = {**training["config"]["data_sha256"], **json.loads(
        (DATA / "value_manifest.json").read_text(encoding="utf-8"))["raster_sha256"]}
    plan = run / "scoring_protocol.json"
    if plan.exists():
        batch_size = json.loads(plan.read_text(encoding="utf-8"))["batch_size"]
        if batch_override is not None and batch_override != batch_size:
            raise ValueError("Batch size differs from the existing scoring protocol")
    else:
        batch_size = batch_override or pick_batch_size(run, processor, prompt, backbone, head,
                                                       DATA / f"{MODEL_VALIDATION}.npz")
    signature = {"weights": training["weights_sha256"], "data": data_hashes, "model_code": 1,
                 "resolution": training["config"]["input_side"], "batch_size": batch_size}
    if plan.exists() and signature != json.loads(plan.read_text(encoding="utf-8")):
        raise ValueError("Scoring settings differ from the existing protocol")
    atomic_json(plan, signature)
    scored = {}
    for split in (*FIT_SPLITS, MODEL_VALIDATION, TEST_SPLIT):
        if split == TEST_SPLIT:
            combine(run, {name: scored[name] for name in FIT_SPLITS}, PREDICTIONS)
            with threadpool_limits(limits=6):
                policy = fit_and_select(SEED, MODEL_TAG, PREDICTIONS, POLICY)
            journal(run, "policies_frozen", selections=policy["selections"])
        scored[split] = score_split(run, split, processor, prompt, backbone, head, batch_size, signature)
        if split == MODEL_VALIDATION:
            validation = combine(run, {split: scored[split]}, "model_validation")
            val_rows = stage_rows(split_scores(validation, split, CAP), MODEL_TAG, SEED, CAP)
            write_csv(run / "validation_prefix_metrics.csv", val_rows)
    full = PREDICTIONS + "_complete"
    arrays = combine(run, {name: scored[name] for name in (*FIT_SPLITS, TEST_SPLIT)}, full)
    with threadpool_limits(limits=6):
        rows, intervals, decisions = evaluate((SEED,), {SEED: policy}, MODEL_TAG, full, POLICY,
                                              test_split=TEST_SPLIT)
    test = split_scores(arrays, TEST_SPLIT, CAP)
    prefix_rows = stage_rows(test, MODEL_TAG, SEED, CAP)
    write_csv(run / "prefix_metrics.csv", prefix_rows)
    write_csv(run / "policies.csv", rows)
    write_csv(run / "policy_intervals.csv", intervals)
    write_csv(run / "decisions.csv", decisions)
    comparison_intervals(run, decisions)
    baseline = read_arrays(RESULTS / "scale_wide-101", "scale_predictions", (TEST_SPLIT,))
    wide = split_scores(baseline, TEST_SPLIT, CAP)
    if not np.array_equal(test["key"], wide["key"]) or not np.array_equal(test["truth"], wide["truth"]):
        raise ValueError("Qwen and wide-CNN prefix metrics do not use the same final test")
    write_csv(run / "prefix_comparison.csv", prefix_rows + stage_rows(wide, "scale_wide", SEED, CAP))
    timing = inference_latency(processor, prompt, backbone, head)
    atomic_json(run / "evaluation.json", {"final_test_drawings": len(test["key"]), "policy": policy,
                "single_prefix_latency": timing, "predictions_sha256": sha256(run / f"{full}.npz"),
                "results_sha256": {name: sha256(run / name) for name in (
                    "prefix_metrics.csv", "policies.csv", "policy_intervals.csv", "decisions.csv",
                    "comparison_intervals.csv", "prefix_comparison.csv")}})
    journal(run, "evaluation_complete", final_test_drawings=len(test["key"]), latency=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    study(args.batch_size)


if __name__ == "__main__":
    main()
