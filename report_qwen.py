"""Build the paper's Qwen comparison from evaluated, hash-verified experiment outputs."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prepare_data import ROOT, sha256
from report import save, style


RUN = ROOT / "results" / "qwen_2b-101"
TABLES = ROOT / "paper" / "tables"
MODELS = {"scale_wide": "宽 CNN（种子 101）", "ensemble_wide": "宽 CNN 集成",
          "qwen_2b": "Qwen+LoRA"}
POLICIES = {"uniform": "统一阈值", "adaptive": "分阶段阈值", "current_risk": "当前风险",
            "waiting_value": "等待价值"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def policy_table(rows):
    lines = [r"\begin{tabularx}{\linewidth}{lXrrr}", r"\toprule",
             r"分类器 & 停止策略 & 验证误答 & 测试误答 & 平均笔数 \\", r"\midrule"]
    for tag, model in MODELS.items():
        methods = tuple(POLICIES) if tag == "qwen_2b" else ("uniform", "waiting_value")
        for i, method in enumerate(methods):
            val, test = [rows[tag, split, method] for split in ("value_val", "final_test")]
            error, valid_error, strokes = (float(test["error"]), float(val["error"]),
                                           float(test["strokes"]))
            printed = Decimal(test["strokes"]).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            lines.append(f"{model if not i else ''} & {POLICIES[method]} & {100 * valid_error:.2f}\\% & "
                         f"{100 * error:.2f}\\% & {printed} " + r"\\")
        if tag != "qwen_2b":
            lines.append(r"\midrule")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabularx}", ""])


def plot_prefixes(prefixes):
    style()
    fig,(left,right) = plt.subplots(1,2,figsize=(7.15,2.94))
    stages = range(1,9)
    for tag,c,marker,dx in (("scale_wide", "#126593", "o", -.19), ("qwen_2b", "#C45125", "s", .19)):
        data = [prefixes[tag,t] for t in stages]
        accuracy = [100*float(r["eligible_accuracy"]) for r in data]
        bias = [100*(float(r["mean_confidence"])-float(r["eligible_accuracy"])) for r in data]
        left.plot(stages,accuracy,marker=marker,color=c,linewidth=1.9,markersize=4.5,
                  label=MODELS[tag],markeredgecolor="white",markeredgewidth=.4)
        right.bar([i+dx for i in stages],bias,width=.35,color=c)
        right.text(2+dx-(.20 if dx<0 else 0),bias[1]+.35,f"{bias[1]:.2f}",ha="center",va="bottom",
                   color=c,size=8.7,fontweight="bold")
    left.set(ylabel="可达样本准确率（%）",ylim=(47,86))
    right.set(ylabel="平均置信度偏差（百分点）",ylim=(0,15),yticks=range(0,16,3))
    for ax in (left,right):
        ax.set(xticks=list(stages),xlabel="已观察笔数")
        ax.grid(axis="y")
        ax.tick_params(axis="both",length=0,pad=4)
    left.legend(frameon=False,loc="lower right")
    fig.subplots_adjust(left=.09,right=.99,bottom=.20,top=.96,wspace=.33)
    save(fig, "qwen-prefix")


def point(row):
    return f"{float(row['strokes']):.3f} 笔、{100 * float(row['error']):.2f}\\% 误答率"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    info = json.loads((RUN / "evaluation.json").read_text(encoding="utf-8"))
    training = json.loads((RUN / "run.json").read_text(encoding="utf-8"))
    if info["final_test_drawings"] != 10000 or training["samples"] != 80000:
        raise ValueError("Report requires the completed training and independent test")
    for name, sha in info["results_sha256"].items():
        if sha256(RUN / name) != sha:
            raise ValueError(f"Report source hash differs for {name}")
    rows = {(r["model"], r["split"], r["method"]): r for r in
            (*read_csv(RUN / "policies.csv"), *read_csv(RUN.parent / "scale_policies.csv"))
            if r["budget"] == "18" and r["seed"] == "101" and r["model"] in MODELS}
    prefixes = {(r["mode"], int(r["stage"])): r for r in read_csv(RUN / "prefix_comparison.csv")}
    intervals = {(r["cnn"], r["policy"]): r for r in read_csv(RUN / "comparison_intervals.csv")}
    qwen_wait, cnn_wait = [rows[tag, "final_test", "waiting_value"] for tag in ("qwen_2b", "scale_wide")]
    interval = intervals["scale_wide", "waiting_value"]
    times = info["single_prefix_latency"]
    qwen_ms, cnn_ms = (times[tag]["median_ms"] for tag in ("qwen_2b", "scale_wide"))
    differences = []
    for stage in (1, 2, 3):
        qwen, cnn = [prefixes[tag, stage] for tag in ("qwen_2b", "scale_wide")]
        if qwen["eligible"] != cnn["eligible"]:
            raise ValueError("Different eligibility counts in the prefix comparison")
        differences.append(100 * (float(qwen["eligible_accuracy"]) - float(cnn["eligible_accuracy"])))
    analysis = (
        f"图~\\ref{{fig:qwen-prefix}}中，相对于同种子的宽 CNN，Qwen+LoRA 在第 1、2、3 笔的准确率差值"
        f"依次为 {differences[0]:+.2f}、{differences[1]:+.2f}、{differences[2]:+.2f} 个百分点。\n\n"
        f"\\noindent 表~\\ref{{tab:qwen-policies}}中，采用等待价值策略时，Qwen+LoRA 为 {point(qwen_wait)}，"
        f"宽 CNN 为 {point(cnn_wait)}。Qwen+LoRA 减宽 CNN 的笔数差配对区间为 "
        f"$[{float(interval['strokes_ci_lo']):+.3f}, {float(interval['strokes_ci_hi']):+.3f}]$ 笔，"
        f"误答率差配对区间为 $[{100 * float(interval['error_ci_lo']):+.2f}, "
        f"{100 * float(interval['error_ci_hi']):+.2f}]$ 个百分点。\n\n"
        f"单前缀的推理耗时中位数分别为 Qwen+LoRA 的 {qwen_ms:.2f} 毫秒和宽 CNN 的 {cnn_ms:.2f} 毫秒。"
        f"两者第 90 百分位耗时分别为 {times['qwen_2b']['p90_ms']:.2f} 毫秒和 "
        f"{times['scale_wide']['p90_ms']:.2f} 毫秒，均取预热后 {times['qwen_2b']['n']} 次前缀推理。\n"
    )
    qwen_val = rows["qwen_2b", "value_val", "waiting_value"]
    if qwen_val["feasible_at_budget"] == "False":
        analysis += "\n该次 Qwen+LoRA 运行的统一阈值未达到名义验证预算，表中 Qwen+LoRA 策略沿用其经验误答上限。\n"
    plot_prefixes(prefixes)
    (TABLES / "qwen-analysis.tex").write_text(analysis, encoding="utf-8")
    (TABLES / "qwen-policies.tex").write_text(policy_table(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
