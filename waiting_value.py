"""Learn the value of waiting under a uniform-threshold continuation policy."""
import argparse
import json
import platform

import joblib
import numpy as np
from scipy.special import softmax
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torch

from evaluate import (PRIMARY_SEED, RESULTS, ThresholdSearch, bootstrap,
                      groups_for, split_scores, summary, threshold_stop, write_csv)
from followup import score_features, score_views
from prepare_data import CAP, CLASSES, DATA, json_file, sha256
from prepare_value_data import COUNTS
from train import SEEDS


BUDGETS = (15, 18, 21)
PRIMARY_BUDGET = 18
GROUPS = groups_for(CAP)
MODES = ("uniform", "adaptive", "current_risk", "waiting_value")
COSTS = np.r_[np.arange(0, 0.301, 0.0025), 0.35, 0.4, 0.5, 1.0]
BANDS = (0.0, 0.0125, 0.025, 0.05)
MODEL_PARAMS = {"max_iter": 125, "max_leaf_nodes": 19, "min_samples_leaf": 95,
                "learning_rate": 0.055, "l2_regularization": 5.0, "early_stopping": False,
                "random_state": 7801}
METHOD_VERSION = "waiting-v1"


def features(arrays, split):
    probabilities = softmax(arrays[f"{split}_logits"].astype(np.float64), axis=-1)
    previous = np.zeros_like(probabilities)
    previous[:, 1:] = probabilities[:, :-1]
    best = probabilities.argmax(axis=-1)
    age = np.arange(1, CAP + 1, dtype=np.float64)
    history_mean = probabilities.cumsum(axis=1) / age[None, :, None]
    support = np.take_along_axis(history_mean, best[..., None], axis=-1)
    entropy = -np.sum(probabilities * np.log(probabilities.clip(min=1e-12)), axis=-1)
    design = np.concatenate((score_features(arrays, split), probabilities, previous, support,
                             entropy[..., None]), axis=-1)
    return design.astype(np.float32)


def next_baseline_stop(raw, threshold):
    """For each prefix t, replay the reference policy from the next observed stroke."""
    n, horizon = raw["scores"].shape
    start = raw["end"].copy()
    following = np.empty((n, horizon), dtype=np.int8)
    for t in reversed(range(horizon)):
        following[:, t] = start
        can_stop = (t < raw["end"]) & (raw["scores"][:, t] >= threshold)
        start = np.where(can_stop, t, start)
    return following


def train_regressor(x, y):
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    return model.fit(x, y)


def training_arrays(arrays, split):
    raw = split_scores(arrays, split, CAP)
    design = features(arrays, split)
    active = np.arange(CAP) < raw["end"][:, None]
    return raw, design, active


def learned_costs(delta_model, delay_model, x):
    n, t, k = x.shape
    flat = x.reshape(n * t, k)
    gain = delta_model.predict(flat).reshape(n, t)
    delay = delay_model.predict(flat).reshape(n, t).clip(1, CAP - 1)
    return gain / delay


def advantage_stop(raw, benefit, uniform, cost, band):
    baseline_waits = raw["scores"][:, :-1] < uniform
    adjusted_cost = cost + np.where(baseline_waits, -band, band)
    stop = benefit[:, :-1] <= adjusted_cost
    t = np.where(stop, np.arange(CAP - 1), CAP - 1).min(axis=1)
    return np.minimum(t, raw["end"])


def stats(raw, stop):
    return int(raw["wrong"][np.arange(len(stop)), stop].sum()), int((stop + 1).sum())


def select_advantage(raw, benefit, uniform, limit):
    # The reference policy is an admissible fallback when validation offers no improvement.
    baseline = threshold_stop(raw, GROUPS, [uniform] * 4)
    e, d = stats(raw, baseline)
    best = ((d, e), None)
    for band in BANDS:
        for cost in COSTS:
            e, d = stats(raw, advantage_stop(raw, benefit, uniform, cost, band))
            if e <= limit and (d, e) < best[0]:
                best = ((d, e), {"cost": float(cost), "band": float(band)})
    return best[1]


def read_arrays(run, prediction_stem, splits):
    with np.load(run / f"{prediction_stem}.npz") as source:
        keys = [f"{split}_{field}" for split in splits for field in ("logits", "y", "length", "key")]
        return {key: source[key] for key in keys}


def fit_and_select(seed, run_tag="prefix", prediction_stem="value_predictions", output_stem="value"):
    base = RESULTS / f"{run_tag}-{seed}"
    arrays = read_arrays(base, prediction_stem, ("value_fit", "value_val"))
    fit, x_fit, active = training_arrays(arrays, "value_fit")
    val, x_val, _ = training_arrays(arrays, "value_val")
    model_path = base / f"{output_stem}_models.joblib"
    metadata_path = base / f"{output_stem}_policy.json"
    fingerprint = {"method": METHOD_VERSION, "predictions": sha256(base / f"{prediction_stem}.npz"),
                   "sklearn": sklearn_version, "python": platform.python_version(),
                   "regressor": MODEL_PARAMS, "budgets": list(BUDGETS)}
    if model_path.exists() and metadata_path.exists():
        info = json.loads(metadata_path.read_text(encoding="utf-8"))
        if info["config"] == fingerprint and info["model_sha256"] == sha256(model_path):
            return info
    fit_x, fit_error = x_fit[active], fit["wrong"].astype(float)
    risk_model = train_regressor(fit_x, fit_error[active])
    val_confidence = (1 - risk_model.predict(x_val.reshape(-1, x_val.shape[-1]))).reshape(
        val["scores"].shape).clip(0, 1)
    val_risk = {**val, "scores": val_confidence}
    models = {"risk": risk_model}
    selections = {}
    idx = np.arange(len(fit["end"]))[:, None]
    steps = np.arange(CAP)
    raw_search = ThresholdSearch(val, GROUPS)
    risk_search = ThresholdSearch(val_risk, GROUPS)
    for budget, comparison, base_rules in raw_search.select(BUDGETS):
        if comparison != "budget":
            continue
        gamma = base_rules["uniform"][0]
        base_stop = threshold_stop(val, GROUPS, base_rules["uniform"])
        limit = stats(val, base_stop)[0]
        risk_rule = next(risk_search.select((budget,), max_error_count=limit))[2]["adaptive"]
        adaptive = next(raw_search.select((budget,), max_error_count=limit))[2]["adaptive"]
        cal_stop = threshold_stop(val_risk, GROUPS, risk_rule)
        # A calibrated rule using the same training data controls for a stronger stop-score model.
        calibrated = risk_rule if stats(val, cal_stop)[0] <= limit else None
        next_stop = next_baseline_stop(fit, gamma)
        gain_target = (fit_error - fit_error[idx, next_stop])[active]
        delay_target = (next_stop - steps)[active]
        assert (delay_target >= 1).all()
        gain_model = train_regressor(fit_x, gain_target)
        delay_model = train_regressor(fit_x, delay_target)
        val_benefit = learned_costs(gain_model, delay_model, x_val)
        chosen = select_advantage(val, val_benefit, gamma, limit)
        selections[str(budget)] = {"uniform": gamma, "validation_limit": limit / len(base_stop),
                                   "feasible_at_budget": limit * 100 <= len(base_stop) * budget,
                                   "adaptive": adaptive, "current_risk": calibrated,
                                   "waiting_value": chosen}
        models[str(budget)] = (gain_model, delay_model)
        print(f"{run_tag} seed={seed} budget={budget} validated error <= {limit}/{len(base_stop)}; "
              f"waiting selection={chosen}", flush=True)
    joblib.dump(models, model_path, compress=3)
    info = {"config": fingerprint, "selections": selections, "model_sha256": sha256(model_path)}
    json_file(metadata_path, info)
    return info


def evaluate(seeds, fitted, run_tag="prefix", prediction_stem="value_predictions",
             output_stem="value", test_split="value_test"):
    rows, intervals, differences = [], [], []
    phases = ("value_val", test_split)
    for seed in seeds:
        run = RESULTS / f"{run_tag}-{seed}"
        arrays = read_arrays(run, prediction_stem, phases)
        models = joblib.load(run / f"{output_stem}_models.joblib")
        for split in phases:
            raw, design, _ = training_arrays(arrays, split)
            confidence = (1 - models["risk"].predict(design.reshape(-1, design.shape[-1]))).reshape(
                raw["scores"].shape).clip(0, 1)
            risk = {**raw, "scores": confidence}
            for budget in BUDGETS:
                config = fitted[seed]["selections"][str(budget)]
                gamma = config["uniform"]
                stops = {"uniform": threshold_stop(raw, GROUPS, [gamma] * 4),
                         "adaptive": threshold_stop(raw, GROUPS, config["adaptive"])}
                stops["current_risk"] = (threshold_stop(risk, GROUPS, config["current_risk"])
                                         if config["current_risk"] is not None else stops["uniform"])
                params = config["waiting_value"]
                if params is None:
                    stops["waiting_value"] = stops["uniform"]
                else:
                    benefit = learned_costs(*models[str(budget)], design)
                    stops["waiting_value"] = advantage_stop(raw, benefit, gamma, **params)
                for method, stop in stops.items():
                    result = summary(raw, stop)
                    if split == "value_val":
                        assert result["error"] <= config["validation_limit"]
                    rows.append({"model": run_tag, "seed": seed, "split": split, "budget": budget,
                                 "method": method, "validation_limit": config["validation_limit"],
                                 "feasible_at_budget": config["feasible_at_budget"], **result})
                if split == test_split:
                    if seed == PRIMARY_SEED:
                        for base in ("uniform", "current_risk", "adaptive"):
                            intervals.append({"model": run_tag, "seed": seed, "budget": budget,
                                              "baseline": base,
                                              **bootstrap(raw, stops["waiting_value"], stops[base])})
                    for base in ("uniform", "current_risk", "adaptive"):
                        assert (stops[base] <= raw["end"]).all()
                    if budget == PRIMARY_BUDGET:
                        for i, key in enumerate(raw["key"]):
                            differences.append({
                                "model": run_tag, "seed": seed, "key_id": int(key),
                                "class": CLASSES[raw["truth"][i]],
                                **{f"{m}_strokes": int(stop[i] + 1) for m, stop in stops.items()},
                                **{f"{m}_wrong": int(raw["wrong"][i, stop[i]]) for m, stop in stops.items()},
                            })
    return rows, intervals, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    score_views(device, tuple(COUNTS), "value_manifest.json", "value_predictions")
    with threadpool_limits(limits=6):
        fitted = {seed: fit_and_select(seed) for seed in args.seeds}
        rows, intervals, differences = evaluate(args.seeds, fitted)
    write_csv(RESULTS / "waiting_value.csv", rows)
    if intervals:
        write_csv(RESULTS / "waiting_value_intervals.csv", intervals)
        write_csv(RESULTS / "waiting_value_decisions.csv", differences)


if __name__ == "__main__":
    main()
