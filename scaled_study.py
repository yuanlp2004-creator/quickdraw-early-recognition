"""Compare data scale, network scale, and stopping policies on a new final test."""
from collections import defaultdict
import json
import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from evaluate import RESULTS, split_scores, stage_rows, write_csv
from followup import score_views
from prepare_data import CAP, CLASSES, DATA, json_file, sha256
from train import SketchCNN
from train_scaled import ARCHITECTURES, SCALE_SEEDS
from waiting_value import (evaluate, fit_and_select, learned_costs, next_baseline_stop, read_arrays,
                           training_arrays)


RUNS = {"prefix": SketchCNN, **ARCHITECTURES}
SPLITS = ("value_fit", "value_val", "final_test")
PREDICTION_STEM = "scale_predictions"
POLICY_STEM = "scale_study"
ENSEMBLE = "ensemble_wide"


def paired_summary(decisions):
    indexed = defaultdict(list)
    for row in decisions:
        indexed[row["model"], row["seed"]].append(row)
    comparisons = (
        ("prefix", "uniform", "scale_cnn", "uniform"),
        ("scale_cnn", "uniform", "scale_wide", "uniform"),
        ("prefix", "uniform", "scale_wide", "waiting_value"),
        ("prefix", "uniform", "prefix", "waiting_value"),
        ("scale_cnn", "uniform", "scale_cnn", "waiting_value"),
        ("scale_wide", "uniform", "scale_wide", "waiting_value"),
        ("scale_wide", "current_risk", "scale_wide", "waiting_value"),
        ("scale_wide", "adaptive", "scale_wide", "waiting_value"),
        ("prefix", "uniform", ENSEMBLE, "waiting_value"),
        (ENSEMBLE, "uniform", ENSEMBLE, "waiting_value"),
    )
    out = []
    for prior_model, prior_method, new_model, new_method in comparisons:
        by_seed = []
        seeds = (101,) if prior_model == new_model == ENSEMBLE else SCALE_SEEDS
        for seed in seeds:
            prior = indexed[prior_model, 101 if prior_model == ENSEMBLE else seed]
            new = indexed[new_model, 101 if new_model == ENSEMBLE else seed]
            keys = [r["key_id"] for r in prior]
            if [r["key_id"] for r in new] != keys:
                raise ValueError("Unpaired test sample order")
            error_and_delay = [[b[f"{new_method}_wrong"] - a[f"{prior_method}_wrong"],
                                b[f"{new_method}_strokes"] - a[f"{prior_method}_strokes"]]
                               for a, b in zip(prior, new)]
            by_seed.append(np.array(error_and_delay, dtype=np.float64))
        center = np.mean(by_seed, axis=0)
        category = np.array([row["class"] for row in prior])
        replicates = 5000
        rng = np.random.default_rng(851)
        replicates_mean = np.zeros((replicates, 2))
        for label in CLASSES:
            group = center[category == label]
            # Draw batches so 10,000 test examples do not inflate temporary memory.
            for offset in range(0, replicates, 250):
                count = min(250, replicates - offset)
                choice = rng.integers(len(group), size=(count, len(group)))
                replicates_mean[offset:offset + count] += group[choice].sum(axis=1) / len(center)
        lo, hi = np.percentile(replicates_mean, [2.5, 97.5], axis=0)
        delta = center.mean(axis=0)
        out.append({"prior_model": prior_model, "prior_method": prior_method,
                    "new_model": new_model, "new_method": new_method,
                    "error_delta": delta[0], "error_ci_lo": lo[0], "error_ci_hi": hi[0],
                    "stroke_delta": delta[1], "stroke_ci_lo": lo[1], "stroke_ci_hi": hi[1]})
    return out


def waiting_diagnostics(fitted):
    run = RESULTS / "scale_wide-101"
    arrays = read_arrays(run, PREDICTION_STEM, ("value_val", "final_test"))
    models = joblib.load(run / f"{POLICY_STEM}_models.joblib")
    gamma = fitted["scale_wide"][101]["selections"]["18"]["uniform"]
    val, x_val, allowed_val = training_arrays(arrays, "value_val")
    test, x_test, allowed_test = training_arrays(arrays, "final_test")
    val_gain = learned_costs(*models["18"], x_val)
    test_gain = learned_costs(*models["18"], x_test)
    future = next_baseline_stop(test, gamma)
    next_wrong = test["wrong"][np.arange(len(future))[:, None], future]
    rows = []
    for t in (1, 2):
        val_mask = allowed_val[:, t] & (val["scores"][:, t] >= .65) & (val["scores"][:, t] < .85)
        test_mask = (allowed_test[:, t] & (test["scores"][:, t] >= .65)
                     & (test["scores"][:, t] < .85))
        lower, upper = np.quantile(val_gain[val_mask, t], [.25, .75])
        groups = (("low", test_mask & (test_gain[:, t] <= lower)),
                  ("high", test_mask & (test_gain[:, t] >= upper)))
        confidence_bin = np.minimum((test["scores"][:, t] * 40).astype(int), 39)
        strata = test["pred"][:, t] * 40 + confidence_bin
        counts = [np.bincount(strata[mask], minlength=len(CLASSES) * 40) for _, mask in groups]
        overlap = np.minimum(*counts)
        for mode in ("interval", "matched"):
            for (label, mask), count in zip(groups, counts):
                if mode == "matched":
                    weights = overlap[strata[mask]] / count[strata[mask]]
                else:
                    weights = np.ones(int(mask.sum()))
                support = weights > 0
                ids = np.flatnonzero(mask)[support]
                weights = weights[support]
                if not len(ids):
                    continue
                error_before = np.average(test["wrong"][ids, t], weights=weights)
                error_after = np.average(next_wrong[ids, t], weights=weights)
                delay = np.average(future[ids, t] - t, weights=weights)
                rows.append({"stroke": t + 1, "comparison": mode, "group": label, "n": len(ids),
                             "total_weight": int(round(weights.sum())),
                             "mean_confidence": np.average(test["scores"][ids, t], weights=weights),
                             "predicted_gain_per_stroke": np.average(test_gain[ids, t], weights=weights),
                             "current_error": error_before, "continuation_error": error_after,
                             "mean_additional_strokes": delay,
                             "observed_gain_per_stroke": (error_before - error_after) / delay})
    return rows


def weighted_costs(rows, fitted):
    pairs = defaultdict(dict)
    for row in rows:
        if row["split"] == "final_test" and row["method"] in ("uniform", "waiting_value"):
            pairs[row["model"], row["seed"], row["budget"]][row["method"]] = row
    output = []
    for (model, seed, budget), pair in pairs.items():
        params = fitted[model][seed]["selections"][str(budget)]["waiting_value"]
        if params is None:
            cost = 0.0
        else:
            cost = params["cost"]
        base, new = pair["uniform"], pair["waiting_value"]
        delta = new["error"] - base["error"] + cost * (new["strokes"] - base["strokes"])
        output.append({"model": model, "seed": seed, "budget": budget, "cost": cost,
                       "used_reference": params is None, "scalar_loss_delta": delta})
    return output


def ensemble_predictions():
    """Average the three wide CNN class distributions at each observed prefix."""
    runs = [RESULTS / f"scale_wide-{seed}" for seed in SCALE_SEEDS]
    output = RESULTS / f"{ENSEMBLE}-101"
    output.mkdir(exist_ok=True)
    archive_path = output / f"{PREDICTION_STEM}.npz"
    signature_path = output / "members.json"
    signatures = {run.name: sha256(run / f"{PREDICTION_STEM}.npz") for run in runs}
    if archive_path.exists() and signature_path.exists():
        prior = json.loads(signature_path.read_text(encoding="utf-8"))
        if prior["source_sha256"] == signatures and prior["ensemble_sha256"] == sha256(archive_path):
            return
    members = [read_arrays(run, PREDICTION_STEM, SPLITS) for run in runs]
    fused = {}
    for split in SPLITS:
        for key in ("y", "length", "key"):
            name = f"{split}_{key}"
            if not all(np.array_equal(m[name], members[0][name]) for m in members[1:]):
                raise ValueError(f"Unaligned ensemble arrays for {name}")
            fused[name] = members[0][name]
        name = f"{split}_logits"
        probability = np.mean([softmax(m[name].astype(np.float64), axis=-1) for m in members], axis=0)
        fused[name] = np.log(probability).astype(np.float32)
    np.savez_compressed(archive_path, **fused)
    json_file(signature_path, {"source_sha256": signatures, "ensemble_sha256": sha256(archive_path)})


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with threadpool_limits(limits=6):
        fitted = {}
        for tag, architecture in RUNS.items():
            score_views(device, SPLITS, "scale_manifest.json", PREDICTION_STEM,
                        seeds=SCALE_SEEDS, run_tag=tag, architecture=architecture)
            fitted[tag] = {seed: fit_and_select(seed, tag, PREDICTION_STEM, POLICY_STEM)
                           for seed in SCALE_SEEDS}
        ensemble_predictions()
        fitted[ENSEMBLE] = {101: fit_and_select(101, ENSEMBLE, PREDICTION_STEM, POLICY_STEM)}
        json_file(RESULTS / "scale_study_protocol.json", {
            "data_manifest_sha256": sha256(DATA / "scale_manifest.json"),
            "seeds": SCALE_SEEDS, "splits": SPLITS,
            "policies_selected_before_evaluation": fitted,
        })
        rows, intervals, decisions, prefixes = [], [], [], []
        for tag, settings in fitted.items():
            scored = evaluate(tuple(settings), settings, tag, PREDICTION_STEM,
                              POLICY_STEM, test_split=SPLITS[-1])
            for aggregate, items in zip((rows, intervals, decisions), scored):
                aggregate.extend(items)
            for seed in settings:
                run = RESULTS / f"{tag}-{seed}"
                arrays = read_arrays(run, PREDICTION_STEM, (SPLITS[-1],))
                scores = split_scores(arrays, SPLITS[-1], CAP)
                prefixes.extend(stage_rows(scores, tag, seed, CAP))
    write_csv(RESULTS / "scale_policies.csv", rows)
    write_csv(RESULTS / "scale_paired_intervals.csv", intervals)
    write_csv(RESULTS / "scale_decisions.csv", decisions)
    write_csv(RESULTS / "scale_prefix_metrics.csv", prefixes)
    write_csv(RESULTS / "scale_paired_seed_means.csv", paired_summary(decisions))
    write_csv(RESULTS / "scale_wait_diagnostics.csv", waiting_diagnostics(fitted))
    write_csv(RESULTS / "scale_cost.csv", weighted_costs(rows, fitted))


if __name__ == "__main__":
    main()
