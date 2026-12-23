"""Select stopping rules on policy_val and evaluate frozen rules on test drawings."""
import csv
from functools import lru_cache
import json

import numpy as np
from scipy.special import softmax

from prepare_data import CAP, CLASSES, ROOT, json_file


RESULTS = ROOT / "results"
GRID = np.r_[np.arange(10, 101, 2) / 100, 1.01]
BUDGETS = (12, 15, 18, 21, 24, 27)
PRIMARY_BUDGET, PRIMARY_SEED = 18, 101
FAMILIES = ("fixed", "uniform", "adaptive")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def groups_for(cap):
    return np.array(([0, 1, 2, 2, 3, 3, 3])[:cap - 1], dtype=np.int8)


def split_scores(arrays, split, cap):
    probs = softmax(arrays[f"{split}_logits"][:, :cap].astype(np.float64), axis=-1)
    truth = arrays[f"{split}_y"]
    length = arrays[f"{split}_length"]
    pred = probs.argmax(axis=-1)
    return {"scores": probs.max(axis=-1), "pred": pred, "truth": truth,
            "wrong": pred != truth[:, None], "length": length,
            "end": np.minimum(length, cap) - 1, "key": arrays[f"{split}_key"]}


def summary(scores, stop):
    rows = np.arange(len(stop))
    return {"error": float(scores["wrong"][rows, stop].mean()),
            "strokes": float((stop + 1).mean()),
            "coverage": 1.0,
            "early": float((stop < scores["end"]).mean())}


def threshold_stop(scores, groups, thresholds):
    t = np.arange(len(groups))
    trigger = (scores["scores"][:, :-1] >= np.asarray(thresholds)[groups])
    first_hit = np.where(trigger, t, len(t)).min(axis=1)
    return np.minimum(first_hit, scores["end"])


class ThresholdSearch:
    def __init__(self, validation, groups):
        self.validation = validation
        self.groups = groups
        self.group_count = int(groups.max()) + 1
        n = len(validation["end"])
        self.rows = np.arange(n)
        self.block_hits = np.empty((self.group_count, len(GRID), n), dtype=np.int8)
        for g in range(self.group_count):
            steps = np.flatnonzero(groups == g)
            block = validation["scores"][:, steps]
            above = block[None, :, :] >= GRID[:, None, None]
            self.block_hits[g] = np.where(above, steps, len(groups)).min(axis=2)
        self.score = lru_cache(maxsize=12000)(self._score)

    def _score(self, indices):
        stop = self.validation["end"].copy()
        for hits, idx in zip(self.block_hits, indices):
            np.minimum(stop, hits[idx], out=stop)
        return self.totals(stop)

    def totals(self, stop):
        wrong = self.validation["wrong"][self.rows, stop].sum(axis=-1)
        delays = (stop + 1).sum(axis=-1)
        return wrong, delays

    def sweep(self, start, order, ranker):
        current = list(start)
        for _ in range(6):
            prev = tuple(current)
            for g in order:
                other = self.validation["end"].copy()
                for j, idx in enumerate(current):
                    if j != g:
                        np.minimum(other, self.block_hits[j, idx], out=other)
                errors, delays = self.totals(np.minimum(other, self.block_hits[g]))
                ranks = ranker(errors, delays)
                best = np.lexsort(ranks[::-1])
                current[g] = int(best[0])
            if tuple(current) == prev:
                break
        return tuple(current)

    def select(self, budgets, max_error_count=None):
        grid_choices = [(i,) * self.group_count for i in range(len(GRID))]
        forward = range(self.group_count)
        backward = range(self.group_count - 1, -1, -1)
        pool = set(grid_choices)
        for penalty in (0, 3, 6, 10, 16, 25, 40, 70):
            def lagrange(e, d):
                return d + penalty * e, e, d
            base = min(grid_choices, key=lambda c: lagrange(*self.score(c)))
            for order in (forward, backward):
                pool.add(self.sweep(base, order, lagrange))
        def select_at(limit, uniform=None):
            def constrained(e, d):
                return np.maximum(e - limit, 0), d, e

            if uniform is None:
                uniform = min(grid_choices, key=lambda c: (constrained(*self.score(c)), c))
            starts = sorted(pool, key=lambda c: (constrained(*self.score(c)), c))[:4]
            refined = [self.sweep(base, order, constrained)
                       for base in {*starts, uniform} for order in (forward, backward)]
            adaptive = min([*starts, uniform, *refined],
                           key=lambda c: (constrained(*self.score(c)), c))
            fixed = min(range(len(self.groups) + 1),
                        key=lambda t: (*constrained(*self.totals(
                            np.minimum(self.validation["end"], t))), t))
            assert constrained(*self.score(adaptive)) <= constrained(*self.score(uniform))
            return fixed, uniform, adaptive

        n = len(self.rows)
        for budget in budgets:
            limit = budget * n // 100 if max_error_count is None else max_error_count
            fixed, uniform, adaptive = select_at(limit)
            yield budget, "budget", {"fixed": [fixed + 1],
                                     "uniform": GRID[list(uniform)].tolist(),
                                     "adaptive": GRID[list(adaptive)].tolist()}
            if budget == PRIMARY_BUDGET and max_error_count is None:
                _, _, matched = select_at(self.score(uniform)[0], uniform=uniform)
                yield budget, "matched", {"uniform": GRID[list(uniform)].tolist(),
                                          "adaptive": GRID[list(matched)].tolist()}


def decisions(scores, family, groups, params):
    if family == "fixed":
        return np.minimum(scores["end"], int(params[0]) - 1)
    return threshold_stop(scores, groups, params)


def bootstrap(scores, adaptive, uniform, seed=809, replicates=5000):
    rows = np.arange(len(adaptive))
    error = (scores["wrong"][rows, adaptive].astype(float)
             - scores["wrong"][rows, uniform].astype(float))
    pairs = np.c_[adaptive - uniform, error]
    rng = np.random.default_rng(seed)
    means = np.zeros((replicates, 2))
    for c in range(len(CLASSES)):
        in_class = pairs[scores["truth"] == c]
        indices = rng.integers(len(in_class), size=(replicates, len(in_class)))
        means += in_class[indices].sum(axis=1) / len(pairs)
    bounds = np.percentile(means, [2.5, 97.5], axis=0)
    return {"stroke_delta": float(pairs[:, 0].mean()),
            "stroke_ci_lo": float(bounds[0, 0]), "stroke_ci_hi": float(bounds[1, 0]),
            "error_delta": float(pairs[:, 1].mean()),
            "error_ci_lo": float(bounds[0, 1]), "error_ci_hi": float(bounds[1, 1])}


def stage_rows(scores, mode, seed, cap):
    out = []
    for stage in range(cap):
        active = scores["length"] >= stage + 1
        observed = scores["wrong"][:, stage]
        fixed_stop = np.minimum(scores["end"], stage)
        acc = ~observed[active]
        confidence = scores["scores"][active, stage]
        bin_ids = np.minimum((confidence * 10).astype(int), 9)
        discrepancy = np.bincount(bin_ids, weights=confidence - acc, minlength=10)
        out.append({"mode": mode, "seed": seed, "stage": stage + 1,
                    "eligible": int(active.sum()), "eligible_accuracy": float(acc.mean()),
                    "mean_confidence": float(confidence.mean()),
                    "eligible_ece": float(np.abs(discrepancy).sum() / active.sum()),
                    "fixed_error": summary(scores, fixed_stop)["error"],
                    "fixed_strokes": float((fixed_stop + 1).mean())})
    return out


def main():
    rows, intervals, stages, main_decisions = [], [], [], []
    for prediction_path in sorted(RESULTS.glob("*/predictions.npz")):
        mode, seed = prediction_path.parent.name.split("-")
        if mode not in ("prefix", "terminal"):
            continue
        if not prediction_path.with_name("run.json").exists():
            continue
        seed = int(seed)
        with np.load(prediction_path) as archive:
            arrays = dict(archive)
        test = split_scores(arrays, "test", CAP)
        stages.extend(stage_rows(test, mode, seed, CAP))
        if mode != "prefix":
            continue
        for cap in (CAP, 5):
            groups = groups_for(cap)
            valid = split_scores(arrays, "policy_val", cap)
            test = split_scores(arrays, "test", cap)
            search = ThresholdSearch(valid, groups)
            for budget, comparison, policies in search.select(BUDGETS):
                stops = {}
                for family, params in policies.items():
                    check = decisions(valid, family, groups, params)
                    stop = decisions(test, family, groups, params)
                    assert np.all(stop <= test["end"]) and np.all(stop >= 0)
                    valid_stats, test_stats = summary(valid, check), summary(test, stop)
                    rows.append({"seed": seed, "cap": cap, "budget_pct": budget,
                                 "comparison": comparison,
                                 "family": family, "parameters": json.dumps(params),
                                 "val_feasible": valid_stats["error"] <= budget / 100,
                                 **{f"val_{key}": val for key, val in valid_stats.items()},
                                 **{f"test_{key}": val for key, val in test_stats.items()}})
                    stops[family] = stop
                if seed == PRIMARY_SEED:
                    intervals.append({"seed": seed, "cap": cap, "budget_pct": budget,
                                      "comparison": comparison,
                                      **bootstrap(test, stops["adaptive"], stops["uniform"])})
                    if comparison == "budget" and budget == PRIMARY_BUDGET and cap == CAP:
                        for i, key in enumerate(test["key"]):
                            row = {"key_id": int(key), "class": CLASSES[test["truth"][i]],
                                   "length": int(test["length"][i])}
                            for family, stop in stops.items():
                                t = stop[i]
                                row[f"{family}_stroke"] = int(t + 1)
                                row[f"{family}_prediction"] = CLASSES[test["pred"][i, t]]
                                row[f"{family}_confidence"] = float(test["scores"][i, t])
                            main_decisions.append(row)
        print(f"Evaluated {mode}-{seed}", flush=True)

    if not main_decisions:
        raise RuntimeError("Train the primary prefix model before evaluation.")
    write_csv(RESULTS / "policies.csv", rows)
    write_csv(RESULTS / "paired_intervals.csv", intervals)
    write_csv(RESULTS / "prefix_metrics.csv", stages)
    write_csv(RESULTS / "primary_decisions.csv", main_decisions)
    json_file(RESULTS / "protocol.json", {
        "primary_seed": PRIMARY_SEED, "primary_budget_pct": PRIMARY_BUDGET,
        "budgets_pct": BUDGETS, "caps": [8, 5], "threshold_grid": GRID.tolist(),
        "bootstrap": {"seed": 809, "replicates": 5000, "stratified_by": "class",
                      "paired_by": "key_id"},
    })


if __name__ == "__main__":
    main()
