"""Check file integrity and reconstruct all primary model results using NumPy, without a GPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
R = BASE / "results"
Q = R / "qwen_2b-101"
F = R / "first_qwen-101"
SEEDS = (101,202,303)
ARCH = {"scale_wide":SEEDS, "vit_matched":SEEDS,"vit_tiny":(101,),"qwen_2b":(101,)}
WORDS = "bear bird butterfly cat crab dog elephant fish panda rabbit".split()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=0,atol=1e-10)


def check_main():
    anchor = None
    for name, seeds in ARCH.items():
        stem = ("scale" if name=="scale_wide" else "vit") if name!="qwen_2b" else None
        pol = R/f"{stem}_policies.csv" if stem else Q/"policies.csv"
        dec = R/f"{stem}_decisions.csv" if stem else Q/"decisions.csv"
        pre = R/("vit_prefixes.csv" if stem=="vit" else "scale_prefix_metrics.csv") if stem else Q/"prefix_metrics.csv"
        for seed in seeds:
            folder = R/f"{name}-{seed}"
            file = {"vit":"vit_complete.npz","scale":"scale_predictions.npz",None:"qwen_predictions_complete.npz"}[stem]
            with np.load(folder/file) as arrays:
                key,y,l,z=(arrays["final_test_"+k] for k in ("key","y","length","logits"))
                for s in ("value_fit","value_val"):
                    assert not np.intersect1d(key,arrays[s+"_key"]).size
            if anchor is None:
                anchor=key,y,l
            assert all(np.array_equal(x,b) for x,b in zip(anchor,(key,y,l)))
            assert len(set(key))==10000 and np.isfinite(z).all()
            pred=z.argmax(-1)
            end=np.minimum(l.astype(int),8)
            def select(path,field="model"):
                return [r for r in records(path) if r[field]==name and int(r["seed"])==seed]
            scores=select(pre,"mode")
            assert len(scores)==8
            for r in scores:
                t=int(r["stage"])
                eligible=l>=t
                close(r["eligible"],eligible.sum())
                close(r["eligible_accuracy"],(pred[eligible,t-1]==y[eligible]).mean())
                close(r["fixed_error"],(pred[np.arange(len(y)),np.minimum(end,t)-1]!=y).mean())
            rows=select(dec)
            assert [int(r["key_id"]) for r in rows]==key.tolist()
            assert [r["class"] for r in rows]==[WORDS[k] for k in y]
            chosen={r["method"]:r for r in select(pol) if r["split"]=="final_test" and r["budget"]=="18"}
            assert len(chosen)==4
            for method,summary in chosen.items():
                times=np.array([int(r[method+"_strokes"]) for r in rows])
                assert np.all((times>=1)&(times<=end))
                wrong=pred[np.arange(len(y)),times-1]!=y
                assert np.array_equal(wrong,[int(r[method+"_wrong"]) for r in rows])
                close(wrong.mean(),summary["error"])
                close(times.mean(),summary["strokes"])
            print(f"{name}-{seed}: verified {len(rows)} drawings, 8 stages, 4 policies")
    return anchor[0]


def raw_ids(anchor):
    prior=set()
    fresh=set()
    for word in WORDS:
        for stem in ("","followup-","waiting-","scale-","first-"):
            path=BASE/"data"/f"{stem}{word}.ndjson"
            assert digest(path)==read(path.with_suffix(".json"))["sha256"]
            for line in path.read_text(encoding="utf-8").splitlines():
                record=json.loads(line)
                assert record["word"]==word
                (fresh if stem=="first-" else prior).add(int(record["key_id"]))
    assert len(prior)==121000 and len(fresh)==6000 and not prior & fresh
    assert set(anchor)<=prior
    return prior, fresh


def check_fresh(anchor, check_raw=False):
    info=read(F/"evaluation.json")
    with np.load(R/"first_models.npz") as m,np.load(F/"first_predictions.npz") as q:
        fresh=set(m["key"])
        assert len(fresh)==6000 and np.array_equal(m["key"],q["key"])
        assert not fresh.intersection(anchor) and not fresh.intersection(q["train_key"])
        assert np.array_equal(m["y"],q["y"]) and np.bincount(m["y"]).tolist()==[600]*10
        assert len(set(q["train_key"]))==4000
        assert not set(q["train_key"])&set(anchor)
        if check_raw:
            prior, raw_fresh = raw_ids(anchor)
            assert fresh==raw_fresh and set(q["train_key"])<=prior
            print("Raw drawing files verified: 6,000 fresh IDs disjoint from 121,000 prior IDs.")
        scores={}
        for src in (m,q):
            for name in src:
                if name in ("key","y","train_key"):
                    continue
                assert src[name].shape==(6000,10) and np.isfinite(src[name]).all()
                scores[name]=(src[name].argmax(1)==m["y"]).mean()
        for name in ("scale_wide","vit_matched"):
            scores[name]=np.mean([scores[f"{name}-{seed}"] for seed in SEEDS])
        for name,value in info["accuracy"].items():
            close(value,scores[name])
        rows=[r for r in records(R/"paired_recognition.csv") if r["dataset"]=="first_test"]
        assert len(rows)==9
        for row in rows:
            close(scores[row["model"]],row["score"])
            close(scores[row["reference"]],row["base"])
            close(scores[row["model"]]-scores[row["reference"]],row["delta"])
            assert float(row["lower"])<=float(row["delta"])<=float(row["upper"])
    print("Verified the 6,000 first-stroke predictions and comparisons.")
    print("No ID overlap between the 6,000 fresh, 10,000 final test and 4,000 adaptation examples.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-raw", action="store_true",
                        help="Also check the 50 local Quick, Draw! NDJSON files after sampling.")
    parser.add_argument("--new-run", action="store_true",
                        help="Validate a new experiment instead of comparing it to archived file hashes.")
    args = parser.parse_args()
    if not args.new_run:
        expected=read(BASE/"SHA256.json")
        for name,value in expected.items():
            if digest(BASE/name)!=value:
                raise ValueError("File has changed: "+name)
        print("Verified release files:",len(expected))
    check_fresh(check_main(), args.check_raw)
    if not args.check_raw:
        print("Raw drawing files not checked. Use --check-raw after preparing the data.")
    print("OK")
