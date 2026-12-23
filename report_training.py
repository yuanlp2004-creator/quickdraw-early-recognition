"""Rebuild the training-cost comparison from recorded runs. No model execution."""
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TABLES = ROOT / "paper" / "tables"
SEEDS = (101, 202, 303)
DEVICE = "NVIDIA GeForce RTX 5060"
LABELS = {"scale_cnn":"小 CNN", "scale_wide":"宽 CNN", "vit_matched":"等规模 ViT",
          "vit_tiny":"ViT-Tiny 改型", "qwen_2b":"Qwen+LoRA",
          "head":"仅调分类头", "joint":"联合微调"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def events(folder):
    return [json.loads(line) for line in (folder/"progress.jsonl").read_text(encoding="utf-8").splitlines()]


def collect():
    manifest = ROOT / "data" / "scale_manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    data = read(manifest)
    train_hash = data["raster_sha256"]["scale_train"]
    rows = []
    for name in ("scale_cnn", "scale_wide", "vit_matched", "vit_tiny"):
        for seed in ((101,) if name=="vit_tiny" else SEEDS):
            path = RESULTS/f"{name}-{seed}"/"run.json"
            run = read(path)
            cfg = run["config"]
            assert cfg["seed"] == seed and cfg["data_manifest_sha256"] == digest
            assert cfg["epochs"] == len(run["history"]) == 24 and cfg["mode"] == "prefix"
            assert run["hardware"] == DEVICE
            steps = ceil(80000*3 / cfg["batch_size"]) * cfg["epochs"]
            rows.append(dict(model=name, seed=seed, drawings=80000, epochs=cfg["epochs"],
                             batch=cfg["batch_size"], updates=steps, trainable=run["parameters"],
                             seconds=run["seconds"], peak_allocated_mib="", scope="train_with_validation_and_export",
                             source=path.relative_to(ROOT).as_posix()))
    q = RESULTS/"qwen_2b-101"
    run = read(q/"run.json")
    logs = events(q)
    ready = [e for e in logs if e["event"]=="ready"][-1]
    done = [e for e in logs if e["event"]=="training_complete"][-1]
    assert run["config"]["data_sha256"]["scale_train"] == train_hash
    assert run["samples"] == ready["total_samples"] == 80000
    assert run["steps"] == done["steps"] == ready["total_steps"]
    assert run["train_seconds"] == done["train_seconds"] and ready["device"] == DEVICE
    rows.append(dict(model="qwen_2b",seed=run["config"]["seed"],drawings=run["samples"],epochs=1,
                     batch=run["config"]["batch_size"],updates=run["steps"],trainable=ready["trainable_parameters"],
                     seconds=run["train_seconds"],peak_allocated_mib=max(e["peak_allocated_mib"] for e in logs if e["event"]=="train"),
                     scope="adaptation_excluding_validation_and_pauses",source="results/qwen_2b-101/run.json"))
    folder = RESULTS/"first_qwen-101"
    plan = read(folder/"protocol.json")
    assert plan["original_sha256"] == run["weights_sha256"] and plan["train_sha256"] == train_hash
    logs = events(folder)
    for arm in ("head", "joint"):
        part = [e for e in logs if e.get("arm")==arm]
        start = [e for e in part if e["event"]=="start"][-1]
        last = [e for e in part if e["event"]=="train"][-1]
        assert last["step"] == start["total_steps"] == plan["steps"]
        assert plan["batch"]*last["step"] == plan["per_class"]*10 == 4000
        rows.append(dict(model=arm,seed=plan["seed"],drawings=4000,epochs=1,batch=plan["batch"],
                         updates=last["step"],trainable=start["trainable"],seconds=last["seconds"],
                         peak_allocated_mib=last["peak_mib"],scope="additional_first_stroke_training",
                         source="results/first_qwen-101/progress.jsonl"))
    return rows


def fmt(n):
    return f"{n:,}".replace(",",r"\,")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = collect()
    with (RESULTS/"training_cost.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    single = {r["model"]:r for r in rows if r["seed"]==101}
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}",r"\toprule",
             r"方案 & 可训练参数 & 轮次 & 批量 & 更新步数 & 耗时（秒）\\",r"\midrule"]
    for name, label in LABELS.items():
        if name=="head":
            lines.append(r"\midrule")
        row = single[name]
        values = [label]+[fmt(row[k]) for k in ("trainable","epochs","batch","updates")]
        values.append(f"{row['seconds']:,.1f}".replace(",",r"\,"))
        lines.append(" & ".join(values)+r"\\")
    lines.extend([r"\bottomrule",r"\end{tabular}"])
    (TABLES/"training-cost.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    for name in ("scale_cnn","scale_wide","vit_matched"):
        values = [r["seconds"] for r in rows if r["model"]==name]
        print(name, "mean and sample SD (s)", mean(values), stdev(values))
    for a,b in (("qwen_2b","scale_wide"),("joint","head")):
        print(a,b,"time ratio",single[a]["seconds"]/single[b]["seconds"])
    for name in ("qwen_2b","head","joint"):
        print(name, "allocated peak (GiB)",single[name]["peak_allocated_mib"]/1024)


if __name__ == "__main__":
    main()
