"""Paired, class-stratified comparisons on the two independent drawing sets."""
import csv
import json
import numpy as np
from evaluate import RESULTS as R, write_csv
from prepare_data import sha256, DATA

MODELS = ("scale_wide", "vit_matched", "vit_tiny", "qwen_2b")
THREE = (101,202,303)
QWEN = R / "qwen_2b-101"
FIRST = R / "first_qwen-101"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(folder, hashes):
    for name, expected in hashes.items():
        # Public results contain the predictions. Check local training weights when present.
        if name.endswith(".pt") and not (folder / name).exists():
            continue
        if sha256(folder / name) != expected:
            raise ValueError(f"Changed input: {folder/name}")


def interval(diff, labels):
    # Draw paired differences by their empirical multiplicities within each class.
    # This is equivalent to resampling individual drawing IDs within class.
    rng = np.random.default_rng(851)
    acc = np.zeros(5000)
    for label in np.unique(labels):
        vals, counts = np.unique(diff[labels == label], return_counts=True)
        draws = rng.multinomial(counts.sum(), counts/counts.sum(), size=len(acc))
        acc += (draws*vals).sum(axis=1)
    return np.quantile(acc / len(labels), [.025, .975])


def compare(dataset, metric, name, reference, y, a, b, seeds):
    assert a.shape == b.shape == y.shape and np.isfinite(a+b).all()
    lo, hi = interval(a-b, y)
    return dict(dataset=dataset, metric=metric, model=name, reference=reference, seeds=seeds,
                n=len(y), score=float(a.mean()), base=float(b.mean()), delta=float((a-b).mean()),
                lower=float(lo), upper=float(hi))


def load_scores(name, seed):
    folder = R / f"{name}-{seed}"
    if name == "qwen_2b":
        file = "qwen_predictions_complete.npz"
        info = read_json(folder / "evaluation.json")
        check(folder, {file: info["predictions_sha256"], **info["results_sha256"]})
    else:
        file = "scale_predictions.npz" if name == "scale_wide" else "vit_test.npz"
        info = read_json(folder / file.replace("npz","json"))
        check(folder, {file: info["sha256"],"best.pt": info["inputs"]["weights"]})
    with np.load(folder / file) as data:
        k,y,l,z = [data[f"final_test_{field}"] for field in ("key","y","length","logits")]
    assert z.shape == (10000,8,10) and np.isfinite(z).all() and len(set(k)) == 10000
    return (k,y,l), (z.argmax(2) == y[:,None]).astype(float)


def group_metrics(name, pred, y, l):
    end = np.minimum(l,8).astype(int)-1
    rows = np.arange(len(y))
    outcome = {"first":pred[:,0],"deadline":pred[rows,end]}
    outcome["gain"] = outcome["deadline"] - outcome["first"]
    for i in range(8):
        outcome[f"stage_{i+1}"] = pred[l>i,i]
        outcome[f"fixed_{i+1}"] = pred[rows,np.minimum(end,i)]
    return outcome


def full_test(names=MODELS):
    (keys,y,l), cnn = load_scores("scale_wide",101)
    checks = []
    for tag in names:
        for seeds in ([THREE,(101,)] if tag in ("scale_wide","vit_matched") else [(101,)]):
            vectors = []
            for name in [tag,"scale_wide"]:
                vals = []
                for seed in seeds:
                    test, logits = load_scores(name,seed)
                    assert all(np.array_equal(a,b) for a,b in zip((keys,y,l),test))
                    vals.append(logits)
                vectors.append(group_metrics(name, np.mean(vals,axis=0),y,l))
            a,b = vectors
            for metric in a:
                truth = y[l>=int(metric.split("_")[-1])] if metric.startswith("stage_") else y
                checks.append(compare("final_test",metric,tag,"scale_wide",truth,
                                      a[metric],b[metric],len(seeds)))
    return checks, keys


def replication(keys):
    info = read_json(R / "first_models.json")
    check(R, {"first_models.npz":info["sha256"]})
    for name, value in info["weights"].items():
        check(R/name,{"best.pt":value})
    check(FIRST, read_json(FIRST / "evaluation.json")["sha256"])
    assert read_json(FIRST / "protocol.json")["first_sha256"] == info["first_sha256"]
    assert info["first_sha256"] == read_json(DATA/"first_manifest.json")["raster_sha256"]
    with np.load(R/"first_models.npz") as a, np.load(FIRST/"first_predictions.npz") as b:
        key,y = a["key"],a["y"]
        assert np.array_equal(key,b["key"]) and np.array_equal(y,b["y"])
        assert len(set(key)) == 6000 and not np.intersect1d(key,keys).size
        assert np.bincount(y).tolist()==[600]*10
        assert len(set(b["train_key"])) == 4000 and not np.intersect1d(key,b["train_key"]).size
        arms = {n: (a[n].argmax(1)==y).astype(float) for n in info["weights"]}
        for n in ["original","head","joint"]:
            arms[n] = (b[n].argmax(1)==y).astype(float)
    comparisons = []
    for tag in ("scale_wide","vit_matched"):
        arms[tag] = np.mean([arms[f"{tag}-{s}"] for s in THREE],axis=0)
    for tag, base in (("vit_matched","scale_wide"),("vit_matched-101","scale_wide-101"),
                      ("vit_tiny-101","scale_wide-101"),("original","scale_wide-101"),
                      ("head","scale_wide-101"),("joint","scale_wide-101"),
                      ("head","original"),("joint","head"),("joint","original")):
        comparisons.append(compare("first_test","first",tag,base,y,arms[tag],arms[base],
                                   3 if tag=="vit_matched" else 1))
    return comparisons


def policy_intervals(y, contrasts, seed):
    # Match the original within-model (809) and between-model (851) resampling draws.
    diffs = np.stack(contrasts,axis=1)
    rng = np.random.default_rng(seed)
    replicates = np.zeros((5000, diffs.shape[1]))
    for c in np.unique(y):
        group = diffs[y==c]
        for start in range(0,5000,250):
            draws = rng.integers(len(group), size=(250,len(group)))
            counts = np.bincount((draws+len(group)*np.arange(250)[:,None]).ravel(),
                                 minlength=250*len(group)).reshape(250,len(group))
            replicates[start:start+250] += np.einsum("ij,jk->ik",counts,group) / len(y)
    return np.quantile(replicates,[.025,.975],axis=0).T


def policy_pairs():
    decisions = {}
    for path in (R/"scale_decisions.csv", R/"vit_decisions.csv", QWEN/"decisions.csv"):
        for r in csv_rows(path):
            if r["model"] in MODELS:
                decisions.setdefault((r["model"],int(r["seed"])),[]).append(r)
    anchor = decisions["scale_wide",101]
    keys = [int(row["key_id"]) for row in anchor]
    y = np.array([row["class"] for row in anchor])
    assert len(set(keys)) == 10000
    def values(name, seeds, method, field):
        by_seed = []
        for seed in seeds:
            group = decisions[name,seed]
            assert keys == [int(row["key_id"]) for row in group]
            assert np.array_equal(y,[row["class"] for row in group])
            by_seed.append([int(row[method+"_"+field]) for row in group])
        return np.mean(by_seed,axis=0)
    pairs=[]
    contrasts={809:[],851:[]}
    for name in MODELS:
        for seeds in ([THREE,(101,)] if name in MODELS[:2] else [(101,) ]):
            for field in ("wrong","strokes"):
                a = values(name,seeds,"waiting_value",field)
                for other, method in [(name,"uniform"),("scale_wide","waiting_value")]:
                    b = values(other,seeds,method,field)
                    pairs.append(compare("final_test","policy_"+field,name,other+"_"+method,
                                         y,a,b,len(seeds)))
                    contrasts[809 if method=="uniform" else 851].append((pairs[-1],a-b))
    for seed,items in contrasts.items():
        for (row,_),(lo,hi) in zip(items,policy_intervals(y,[item[1] for item in items],seed)):
            row.update(lower=float(lo),upper=float(hi))
    return pairs


if __name__ == "__main__":
    full, ids = full_test()
    write_csv(R/"paired_recognition.csv", full+replication(ids))
    write_csv(R/"paired_stopping.csv", policy_pairs())
