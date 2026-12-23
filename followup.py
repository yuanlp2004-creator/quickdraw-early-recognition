"""Learn prefix reliability and evaluate unchanged and calibrated stopping rules."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
import torch

from evaluate import (RESULTS, PRIMARY_BUDGET, PRIMARY_SEED, ThresholdSearch, bootstrap,
                      groups_for, split_scores, summary, threshold_stop, write_csv)
from prepare_data import CAP, CLASSES, DATA, json_file, sha256
from train import SEEDS, SketchCNN, load_split, logits_for


GROUPS = groups_for(CAP)
FEATURES = ["logit_max", "top_two_gap", "prev_prob_of_current_top", "same_top_as_prev",
            "log2_stage", *[f"current_top_{word}" for word in CLASSES]]
METHODS = ("raw_uniform", "raw_adaptive", "cal_uniform", "cal_adaptive")


def score_features(arrays, split):
    probs = softmax(arrays[f"{split}_logits"].astype(np.float64), axis=-1)
    best_two = np.sort(probs, axis=-1)[..., -2:]
    best = probs.argmax(axis=-1)
    earlier = np.zeros_like(best_two[..., 1])
    earlier[:, 1:] = np.take_along_axis(
        probs[:, :-1], best[:, 1:, None], axis=-1).squeeze(-1)
    stayed = np.zeros_like(earlier)
    stayed[:, 1:] = best[:, :-1] == best[:, 1:]
    age = np.broadcast_to(np.log2(np.arange(1, CAP + 1)), best.shape)
    main = np.stack((logit(np.clip(best_two[..., 1], 1e-6, 1 - 1e-6)),
                     best_two[..., 1] - best_two[..., 0], earlier, stayed, age), axis=-1)
    return np.concatenate((main, np.eye(len(CLASSES))[best]), axis=-1)


def weighted_prefixes(scores):
    end = scores["end"][:, None] + 1
    return (np.arange(1, CAP + 1) <= end) / end


def fit_reliability(arrays):
    score = split_scores(arrays, "score_val", CAP)
    w = weighted_prefixes(score)
    design = score_features(arrays, "score_val")
    valid = w > 0
    x, y, w = design[valid], (~score["wrong"])[valid], w[valid]
    w /= w.sum()
    center = np.sum(x * w[:, None], axis=0)
    scale = np.sqrt(np.sum((x - center) ** 2 * w[:, None], axis=0)).clip(1e-6)
    x = (x - center) / scale
    reg = 0.01

    def objective(beta):
        logits = beta[0] + x @ beta[1:]
        loss = w @ (np.logaddexp(0, logits) - y * logits) + reg * (beta[1:] @ beta[1:]) / 2
        weighted_error = w * (expit(logits) - y)
        gradient = np.r_[weighted_error.sum(), x.T @ weighted_error + reg * beta[1:]]
        return loss, gradient

    fitted = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": 200, "gtol": 1e-9, "ftol": 1e-12})
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return {"features": FEATURES, "center": center.tolist(), "scale": scale.tolist(),
            "coefficients": fitted.x.tolist(), "l2": reg}


def calibrated(arrays, split, fit):
    x = (score_features(arrays, split) - fit["center"]) / fit["scale"]
    beta = np.asarray(fit["coefficients"])
    raw = split_scores(arrays, split, CAP)
    return {**raw, "scores": expit(beta[0] + x @ beta[1:])}


def score_quality(scores):
    w = weighted_prefixes(scores)
    confidence, correct = scores["scores"], ~scores["wrong"]
    residual = confidence - correct
    b = np.minimum((10 * confidence).astype(int), 9)
    bin_residual = np.bincount(b.ravel(), weights=(w * residual).ravel(), minlength=10)
    return {"brier": float((w * residual ** 2).sum() / w.sum()),
            "ece": float(np.abs(bin_residual).sum() / w.sum())}


def score_views(device, names=("score_val", "confirm"),
                dataset_manifest="confirmation_manifest.json", output_stem="followup_predictions",
                seeds=SEEDS, run_tag="prefix", architecture=SketchCNN):
    added = {name: load_split(name, device) for name in names}
    for seed in seeds:
        run = RESULTS / f"{run_tag}-{seed}"
        archive = run / f"{output_stem}.npz"
        manifest = run / f"{output_stem}.json"
        signatures = {"weights": sha256(run / "best.pt"),
                      "data": sha256(DATA / dataset_manifest)}
        if archive.exists() and manifest.exists():
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            if signatures == metadata["inputs"] and sha256(archive) == metadata["sha256"]:
                continue
        model = architecture().to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
        predictions = {}
        for split, data in added.items():
            predictions[f"{split}_logits"] = logits_for(model, data, 256, device).cpu().numpy()
            for k in ("y", "length", "key"):
                predictions[f"{split}_{k}"] = data[k].cpu().numpy()
        np.savez_compressed(archive, **predictions)
        json_file(manifest, {"inputs": signatures, "sha256": sha256(archive)})


def select_rules(seed):
    with np.load(RESULTS / f"prefix-{seed}" / "predictions.npz") as file:
        arrays = dict(file)
    with np.load(RESULTS / f"prefix-{seed}" / "followup_predictions.npz") as file:
        arrays.update(dict(file))
    fit = fit_reliability(arrays)
    raw = split_scores(arrays, "policy_val", CAP)
    cal = calibrated(arrays, "policy_val", fit)
    raw_policies = list(ThresholdSearch(raw, GROUPS).select((PRIMARY_BUDGET,)))[-1][2]
    baseline_stop = threshold_stop(raw, GROUPS, raw_policies["uniform"])
    limit = int(raw["wrong"][np.arange(len(baseline_stop)), baseline_stop].sum())
    _, _, cal_policies = next(ThresholdSearch(cal, GROUPS).select(
        (PRIMARY_BUDGET,), max_error_count=limit))
    settings = {f"{kind}_{family}": rules[family]
                for kind, rules in (("raw", raw_policies), ("cal", cal_policies))
                for family in ("uniform", "adaptive")}
    return arrays, fit, limit / len(baseline_stop), settings


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    score_views(device)
    frozen = {seed: select_rules(seed) for seed in SEEDS}
    json_file(RESULTS / "followup_rules.json", {
        str(seed): {"fit": fit, "validation_error_limit": limit, "thresholds": settings}
        for seed, (_, fit, limit, settings) in frozen.items()
    })

    rows, reliability, intervals, individual = [], [], [], []
    for seed, (arrays, fit, limit, settings) in frozen.items():
        for split in ("policy_val", "test", "confirm"):
            raw = split_scores(arrays, split, CAP)
            cal = calibrated(arrays, split, fit)
            reliability.append({"seed": seed, "split": split,
                                **{f"{kind}_{k}": v for kind, score in (("raw", raw), ("cal", cal))
                                   for k, v in score_quality(score).items()}})
            stops = {}
            for method in METHODS:
                score = cal if method.startswith("cal_") else raw
                stops[method] = threshold_stop(score, GROUPS, settings[method])
                rows.append({"seed": seed, "split": split, "method": method,
                             "validation_error_limit": limit, **summary(score, stops[method])})
            if seed == PRIMARY_SEED and split in ("test", "confirm"):
                for contender, reference in (("cal_uniform", "raw_uniform"),
                                              ("cal_adaptive", "raw_uniform"),
                                              ("cal_adaptive", "raw_adaptive")):
                    intervals.append({"seed": seed, "split": split, "method": contender,
                                      "reference": reference, **bootstrap(raw, stops[contender], stops[reference])})
                if split == "confirm":
                    for i, key in enumerate(raw["key"]):
                        individual.append({"key_id": int(key), "class": CLASSES[raw["truth"][i]],
                                           **{f"{f}_stroke": int(t[i] + 1) for f, t in stops.items()},
                                           **{f"{f}_prediction": CLASSES[raw["pred"][i, t[i]]]
                                              for f, t in stops.items()}})
        print(f"Calculated calibrated rules for prefix-{seed}", flush=True)
    write_csv(RESULTS / "followup.csv", rows)
    write_csv(RESULTS / "followup_reliability.csv", reliability)
    write_csv(RESULTS / "followup_intervals.csv", intervals)
    write_csv(RESULTS / "followup_decisions.csv", individual)


if __name__ == "__main__":
    main()
