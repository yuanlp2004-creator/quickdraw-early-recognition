"""Build the paper's LaTeX tables and vector figures from saved experiment results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

from evaluate import BUDGETS, FAMILIES, PRIMARY_BUDGET, PRIMARY_SEED, RESULTS, split_scores, write_csv
from prepare_data import CAP, CLASSES, CN_CLASSES, DATA, ROOT


PAPER = ROOT / "paper"
FIGURES, TABLES = PAPER / "figures", PAPER / "tables"
PALETTE = {"fixed": "#626d80", "uniform": "#126593", "adaptive": "#C45125"}
LABELS = {"fixed": "固定笔数", "uniform": "统一阈值", "adaptive": "分阶段阈值"}
MARKERS = {"fixed": "^", "uniform": "o", "adaptive": "s"}
CLASS_ZH = dict(zip(CLASSES, CN_CLASSES))


def csv_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(rows, **filters):
    return [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]


def metrics(rows, key):
    return np.array([float(row[key]) for row in rows])


def percent(number):
    return f"{100 * float(number):.2f}" + r"\%"


def signed(number, multiplier=1):
    return f"{float(number) * multiplier:+.2f}"


def mean_std(values, multiplier=1):
    return f"{values.mean() * multiplier:.2f} $\\pm$ {values.std(ddof=1) * multiplier:.2f}"


def latex_table(name, header, rows, align):
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = [r"\begin{tabular}{@{}" + align + r"@{}}", r"\toprule",
             " & ".join(header) + r"\\", r"\midrule"]
    # Thin separators mark changes of model, budget scheme, or reference group.
    group_breaks = {"scale": (4,8,12), "scale_intervals": (3,6,8), "scale_classes": (10,),
                    "seeds": (6,), "caps": (3,), "followup_primary": (3,),
                    "model-policies": (2,), "model-fixed": (2,), "first-replication": (3,),
                    "waiting_diagnostics": (2,)}
    for i, row in enumerate(rows):
        if i in group_breaks.get(name, ()):
            lines.append(r"\midrule[.28pt]")
        lines.append(" & ".join(map(str, row)) + r"\\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def style():
    for candidate in (Path("C:/Windows/Fonts/msyh.ttc"),
                      Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if candidate.exists():
            font_manager.fontManager.addfont(str(candidate))
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=candidate).get_name(),
                                               "DejaVu Sans"]
            break
    plt.rcParams.update({"font.size": 9.6, "legend.fontsize": 8.5, "axes.titleweight": "bold", "axes.spines.right": False, "axes.spines.top": False,
                         "axes.labelcolor": "#263343", "xtick.color": "#263343",
                         "ytick.color": "#263343", "axes.edgecolor": "#97a1ae",
                         "grid.color": "#e4e9ee", "grid.linewidth": .65, "axes.axisbelow": True,
                         "pdf.fonttype": 42, "axes.unicode_minus": False})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=.055, dpi=240)
    plt.close(fig)


def primary_tables(policies, intervals):
    cap8 = select(policies, cap=8, comparison="budget")
    primary = select(cap8, seed=PRIMARY_SEED, budget_pct=PRIMARY_BUDGET)
    rows = []
    for r in primary:
        params = json.loads(r["parameters"])
        label = r["family"]
        if label == "fixed":
            setting = f"{params[0]} 笔"
        elif label == "uniform":
            setting = f"{params[0]:.2f}"
        else:
            setting = " / ".join(f"{p:.2f}" for p in params)
        rows.append((LABELS[label], setting, percent(r["val_error"]), f'{float(r["val_strokes"]):.3f}',
                     percent(r["test_error"]), f'{float(r["test_strokes"]):.3f}'))
    latex_table("primary", ("策略", "笔数或阈值", "验证误答", "验证笔数", "测试误答", "测试笔数"),
                rows, "llrrrr")

    rows = []
    for b in BUDGETS:
        r = select(cap8, seed=PRIMARY_SEED, budget_pct=b)
        cells = []
        for f in FAMILIES:
            item, = select(r, family=f)
            flag = r"$^\dagger$" if item["val_feasible"] == "False" else ""
            cells.append(f'{percent(item["test_error"])} / {float(item["test_strokes"]):.3f}{flag}')
        ci, = select(intervals, cap=8, comparison="budget", budget_pct=b)
        rows.append((str(b) + r"\%", *cells,
                     signed(ci["error_delta"], 100), signed(ci["stroke_delta"])))
    latex_table("budgets", ("验证预算", "固定笔数", "统一阈值", "分阶段阈值", r"$\Delta R$", r"$\Delta D$"),
                rows, "lrrrrr")

    rows = []
    for comparison in ("budget", "matched"):
        items = select(policies, cap=8, comparison=comparison, budget_pct=PRIMARY_BUDGET)
        u_rows, a_rows = (sorted(select(items, family=f), key=lambda x: int(x["seed"]))
                          for f in ("uniform", "adaptive"))
        assert [r["seed"] for r in u_rows] == [r["seed"] for r in a_rows]
        e_deltas = metrics(a_rows, "test_error") - metrics(u_rows, "test_error")
        s_deltas = metrics(a_rows, "test_strokes") - metrics(u_rows, "test_strokes")
        for u, a, de, ds in zip(u_rows, a_rows, e_deltas, s_deltas):
            rows.append(("同预算" if comparison == "budget" else "匹配误答",
                         u["seed"], percent(u["val_error"]), percent(a["val_error"]),
                         percent(u["test_error"]), percent(a["test_error"]), signed(de, 100),
                         f'{float(u["test_strokes"]):.3f}', f'{float(a["test_strokes"]):.3f}', signed(ds)))
        if len(u_rows) >= 2:
            rows.append(("平均", "--", "--", "--",
                         percent(metrics(u_rows, "test_error").mean()),
                         percent(metrics(a_rows, "test_error").mean()), signed(e_deltas.mean(), 100),
                         f'{metrics(u_rows, "test_strokes").mean():.3f}',
                         f'{metrics(a_rows, "test_strokes").mean():.3f}', signed(s_deltas.mean())))
    latex_table("seeds", ("设置", "种子", "验证统一", "验证分段", "测试统一", "测试分段",
                          r"$\Delta R$", "统一笔数", "分段笔数", r"$\Delta D$"),
                rows, "llrrrrrrrr")

    rows = []
    for h in (8, 5):
        for b in (15, 18, 21):
            r = select(policies, cap=h, seed=PRIMARY_SEED, budget_pct=b, comparison="budget")
            ci, = select(intervals, cap=h, budget_pct=b, comparison="budget")
            feasible = sum(x["val_feasible"] == "True" for x in r)
            row = [h, str(b) + r"\%", f"{feasible}/3"]
            for f in FAMILIES:
                item, = select(r, family=f)
                row.append(f'{percent(item["test_error"])} / {float(item["test_strokes"]):.3f}')
            row.append(signed(ci["stroke_delta"]))
            rows.append(row)
    latex_table("caps", ("上限", "预算", "验证达标", "固定笔数", "统一阈值", "分阶段阈值", r"$\Delta D$"),
                rows, "lrrrrrr")

    rows = []
    for b, comparison in ((15, "budget"), (18, "budget"), (18, "matched")):
        ci, = select(intervals, cap=8, budget_pct=b, comparison=comparison)
        rows.append(("匹配误答" if comparison == "matched" else "同预算", str(b) + r"\%",
                     signed(ci["stroke_delta"]), f'[{signed(ci["stroke_ci_lo"])}, {signed(ci["stroke_ci_hi"])}]',
                     signed(ci["error_delta"], 100),
                     f'[{signed(ci["error_ci_lo"], 100)}, {signed(ci["error_ci_hi"], 100)}]'))
    latex_table("intervals", ("设置", "起始预算", r"$\Delta D$（笔）", "95\\% 区间",
                             r"$\Delta R$（百分点）", "95\\% 区间"), rows, "lrrrrr")


def length_figure(scores):
    length, y = scores["length"], scores["truth"]
    count = np.bincount(np.minimum(length, 13), minlength=14)[1:]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.5), layout="constrained",
                               gridspec_kw={"width_ratios": [1.15, 1]})
    a.bar(range(1, 14), count / len(length) * 100,
          color=["#236F98"] * 8 + ["#CB6537"] * 5, width=.78)
    a.set(xlabel="原始笔数", ylabel="测试样本占比（%）",
          xticks=[1, 3, 5, 7, 9, 11, 13], xticklabels=["1", "3", "5", "7", "9", "11", "≥13"])
    a.grid(axis="y")
    categories = np.arange(len(CLASSES))
    lengths = [length[y == k].mean() for k in categories]
    b.barh(categories, lengths, color="#236F98", height=.64)
    b.set(yticks=categories, yticklabels=CN_CLASSES, xlabel="各类别的原始平均笔数")
    b.invert_yaxis()
    b.grid(axis="x")
    save(fig, "length")


def classifier_figures(stages):
    cap = np.arange(1, 9)
    prefix = select(stages, mode="prefix", seed=PRIMARY_SEED)
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.45), layout="constrained")
    acc = metrics(prefix, "eligible_accuracy") * 100
    all_acc = 100 - metrics(prefix, "fixed_error") * 100
    ax[0].plot(cap, acc, "o-", label="到达该笔的样本", color=PALETTE["uniform"])
    ax[0].plot(cap, all_acc, "s--", label="全样本，短图于末笔作答", color=PALETTE["adaptive"])
    ax[0].set(ylabel="识别准确率（%）", xlabel="笔数", xticks=cap, ylim=(45, 90))
    ax[0].legend(frameon=False, loc="lower right", fontsize=7.8)

    ax[1].plot(cap, metrics(prefix, "mean_confidence") * 100, "s-",
               label="平均最大 Softmax", color=PALETTE["adaptive"])
    ax[1].plot(cap, acc, "o-", label="实际准确率", color=PALETTE["uniform"])
    ax[1].set(ylabel="分数或准确率（%）", xlabel="笔数", xticks=cap, ylim=(45, 90))
    ax[1].legend(frameon=False, loc="lower right", fontsize=7.8)
    for a in ax:
        a.grid(axis="y")
    save(fig, "classifier")

    shared = sorted({int(r["seed"]) for r in select(stages, mode="terminal")})
    if len(shared) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.05), layout="constrained")
    matrix = {}
    for mode, label, color, marker in (("prefix", "多前缀训练", PALETTE["uniform"], "o"),
                                       ("terminal", "仅截止视图训练", PALETTE["adaptive"], "^")):
        matrix[mode] = np.array([metrics(select(stages, seed=s, mode=mode), "eligible_accuracy") * 100
                                 for s in shared])
        m = matrix[mode]
        ax.plot(cap, m.mean(axis=0), color=color, marker=marker, label=label)
        ax.fill_between(cap, m.mean(axis=0) - m.std(axis=0, ddof=1),
                        m.mean(axis=0) + m.std(axis=0, ddof=1), color=color, alpha=.15)
    ax.set(ylabel="到达该笔的样本准确率（%）", xlabel="笔数", xticks=cap)
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "ablation")
    rows = [(t, mean_std(matrix["prefix"][:, t - 1]), mean_std(matrix["terminal"][:, t - 1]),
             signed((matrix["prefix"][:, t - 1] - matrix["terminal"][:, t - 1]).mean()))
            for t in (1, 2, 3, 5, 8)]
    latex_table("ablation", ("笔数", "多前缀训练（\\%）", "仅截止视图训练（\\%）", "差值（百分点）"),
                rows, "lrrr")


def trade_figure(policies, stages):
    rows = select(policies, cap=8, comparison="budget", seed=PRIMARY_SEED)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.95, 2.7), layout="constrained")
    fixed = select(stages, seed=PRIMARY_SEED, mode="prefix")
    for f in FAMILIES:
        r = select(rows, family=f)
        a.plot(BUDGETS, metrics(r, "test_strokes"), color=PALETTE[f], marker=MARKERS[f],
               markersize=4, label=LABELS[f])
        if f == "fixed":
            b.plot(metrics(fixed, "fixed_strokes"), metrics(fixed, "fixed_error") * 100,
                   color=PALETTE[f], marker=MARKERS[f], markersize=4, label=LABELS[f])
        else:
            b.plot(metrics(r, "test_strokes"), metrics(r, "test_error") * 100,
                   color=PALETTE[f], marker=MARKERS[f], markersize=4, label=LABELS[f])
        for index, item in enumerate(r):
            if item["val_feasible"] == "False":
                a.scatter(BUDGETS[index], float(item["test_strokes"]), s=29, marker=MARKERS[f],
                          facecolors="white", edgecolors=PALETTE[f], zorder=5)
    a.set(xlabel="验证误答预算（%）", ylabel="测试平均作答笔数", xticks=BUDGETS)
    b.set(xlabel="测试平均作答笔数", ylabel="测试误答率（%）")
    b.legend(frameon=False, fontsize=7.7, loc="upper right")
    a.grid(axis="y")
    b.grid()
    save(fig, "trade")


def stop_and_classes(decision_rows):
    y = np.array([CLASSES.index(r["class"]) for r in decision_rows])
    length = np.array([int(r["length"]) for r in decision_rows])
    t = {f: metrics(decision_rows, f"{f}_stroke").astype(int) for f in FAMILIES}
    p = {f: np.array([CLASSES.index(r[f"{f}_prediction"]) for r in decision_rows]) for f in FAMILIES}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.95, 2.55), layout="constrained")
    steps = np.arange(1, CAP + 1)
    for f in FAMILIES:
        by_step = np.bincount(t[f], minlength=CAP + 1)[1:]
        a.plot(steps, np.cumsum(by_step) * 100 / len(y), color=PALETTE[f], marker=MARKERS[f],
               markersize=3.6, label=LABELS[f])
        b.plot(steps, by_step * 100 / len(y), color=PALETTE[f], marker=MARKERS[f],
               markersize=3.6, label=LABELS[f])
    a.set(xlabel="笔数", ylabel="累计作答比例（%）", xticks=steps)
    b.set(xlabel="作答笔数", ylabel="在该笔作答的比例（%）", xticks=steps)
    a.legend(frameon=False, fontsize=7.5, loc="lower right")
    a.grid(axis="y")
    b.grid(axis="y")
    save(fig, "stops")

    rows = []
    for i, label in enumerate(CN_CLASSES):
        mask = y == i
        u, a_stops = (t[f][mask] for f in ("uniform", "adaptive"))
        errors = [np.mean(p[f][mask] != i) for f in ("uniform", "adaptive")]
        rows.append((label, f"{length[mask].mean():.2f}", percent(errors[0]), percent(errors[1]),
                     signed(errors[1] - errors[0], 100), f"{u.mean():.2f}", f"{a_stops.mean():.2f}",
                     signed(a_stops.mean() - u.mean())))
    latex_table("classes", ("类别", "原始均长", "统一误答", "原分段误答", r"$\Delta R$",
                            "统一笔数", "原分段笔数", r"$\Delta D$"), rows, "lrrrrrrr")

    fig, axs = plt.subplots(1, 2, figsize=(7.12, 3.3), layout="constrained")
    for a, f in zip(axs, ("uniform", "adaptive")):
        mat = np.zeros((10, 10), dtype=float)
        np.add.at(mat, (y, p[f]), 1)
        mat = 100 * mat / mat.sum(axis=1, keepdims=True)
        plotted = mat.copy()
        np.fill_diagonal(plotted, 0)
        image = a.imshow(plotted, cmap="Blues", vmin=0, vmax=14)
        for i, j in np.argwhere(plotted >= 1.5):
            a.text(j, i, f"{plotted[i, j]:.1f}", ha="center", va="center",
                   color="white" if plotted[i, j] > 8 else "#193247", fontsize=6.4)
        a.set(xticks=np.arange(10), yticks=np.arange(10), xticklabels=CN_CLASSES, yticklabels=CN_CLASSES,
              title=LABELS[f], xlabel="预测类别")
        a.tick_params(axis="x", labelrotation=55)
        a.tick_params(length=0)
    axs[0].set_ylabel("真实类别")
    fig.colorbar(image, ax=axs, shrink=.77, label="占本类别的比例（%）", extend="max")
    save(fig, "confusion")


def examples(decision_rows, scores, raster):
    by_key = {int(r["key_id"]): r for r in decision_rows}
    rows = [by_key[int(k)] for k in scores["key"]]
    best = []
    for label, cond in (
        ("均正确，分段更早", lambda u, a, y, ut, at: u == y and a == y and at < ut),
        ("分段正确，统一误答", lambda u, a, y, ut, at: u != y and a == y),
        ("统一正确，分段误答", lambda u, a, y, ut, at: u == y and a != y),
    ):
        possible = []
        for i, row in enumerate(rows):
            u, a = row["uniform_prediction"], row["adaptive_prediction"]
            y, ut, at = row["class"], int(row["uniform_stroke"]), int(row["adaptive_stroke"])
            if cond(u, a, y, ut, at):
                possible.append((i, abs(ut-at), min(float(row["uniform_confidence"]),
                                                      float(row["adaptive_confidence"]))))
        if possible:
            i, _, _ = max(possible, key=lambda x: (x[1], x[2], -x[0]))
            best.append((label, i))
    fig, axs = plt.subplots(len(best), CAP, figsize=(7.4, 1.2 * len(best)),
                            squeeze=False, layout="constrained")
    output = []
    for row_axes, (label, i) in zip(axs, best):
        r = rows[i]
        end = min(int(r["length"]), CAP)
        for t, a in enumerate(row_axes, start=1):
            a.set_axis_off()
            if t > end:
                continue
            a.imshow(255 - raster[i, t - 1], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            for pad, f in ((1, "uniform"), (3, "adaptive")):
                if int(r[f"{f}_stroke"]) == t:
                    a.add_patch(Rectangle((pad, pad), 47 - 2 * pad, 47 - 2 * pad, fill=False,
                                          color=PALETTE[f], linewidth=1.35))
            name = CN_CLASSES[scores["pred"][i, t - 1]]
            a.set_title(f"{t} 笔", fontsize=7, pad=1)
            a.text(.5, -.04, f'{name} {scores["scores"][i, t-1]:.2f}',
                   transform=a.transAxes, va="top", ha="center", fontsize=7)
        output.append({"category": label, **r})
    write_csv(RESULTS / "paper_examples.csv", output)
    save(fig, "examples")
    latex_table("examples", ("情形", "真值", "统一阈值作答", "分阶段阈值作答"), [
        (r["category"], CLASS_ZH[r["class"]],
         f'{r["uniform_stroke"]} 笔，{CLASS_ZH[r["uniform_prediction"]]}',
         f'{r["adaptive_stroke"]} 笔，{CLASS_ZH[r["adaptive_prediction"]]}') for r in output], "llrr")


def followup_report():
    policies = csv_rows("followup.csv")
    labels = {"raw_uniform": "原始统一", "raw_adaptive": "原始分段",
              "cal_uniform": "校准统一", "cal_adaptive": "校准分段"}
    rows = []
    for method, label in labels.items():
        cells = [label]
        for split in ("policy_val", "test", "confirm"):
            r = select(policies, split=split, method=method)
            cells += [percent(metrics(r, "error").mean()), f'{metrics(r, "strokes").mean():.3f}']
        rows.append(cells)
    latex_table("followup", ("策略", "验证误答", "验证笔数", "原测试误答", "原测试笔数",
                             "确认误答", "确认笔数"), rows, "lrrrrrr")

    rows = []
    for split in ("test", "confirm"):
        for method in ("raw_uniform", "raw_adaptive", "cal_adaptive"):
            item, = select(policies, seed=PRIMARY_SEED, split=split, method=method)
            rows.append(("原测试集" if split == "test" else "独立确认集", labels[method],
                         percent(item["error"]), f'{float(item["strokes"]):.3f}'))
    latex_table("followup_primary", ("数据", "策略", "误答率", "作答笔数"), rows, "llrr")

    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.65), layout="constrained", sharey=True)
    colors = [PALETTE["uniform"], PALETTE["adaptive"], "#008579", "#745597"]
    for ax, (split, title) in zip(axes, (("test", "原测试集"), ("confirm", "独立确认集"))):
        for (method, label), color, marker in zip(labels.items(), colors, "o^Ds"):
            r = select(policies, split=split, method=method)
            delay, error = metrics(r, "strokes"), metrics(r, "error") * 100
            ax.scatter(delay, error, s=14, marker=marker, alpha=.22, color=color)
            ax.scatter(delay.mean(), error.mean(), s=39, marker=marker, color=color, label=label)
        ax.set(title=title, xlabel="作答笔数", xlim=(2.65, 3.14), ylim=(16.3, 19.55))
        ax.grid()
    axes[0].set_ylabel("误答率（%）")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left", ncol=2)
    save(fig, "followup")


WAIT_LABELS = {"uniform": "统一阈值", "adaptive": "原始分段",
               "current_risk": "当前风险", "waiting_value": "等待价值"}
SCALE_LABELS = {"prefix": "小 CNN / 2.4 万",
                "scale_cnn": "小 CNN / 8 万", "scale_wide": "宽 CNN / 8 万",
                "ensemble_wide": "三个宽 CNN 集成"}


def averaged_outcome(rows):
    return f'{percent(metrics(rows, "error").mean())} / {metrics(rows, "strokes").mean():.3f}'


def scaled_class_table():
    decisions = select(csv_rows("scale_decisions.csv"), model="scale_wide")
    methods = ("uniform", "adaptive", "waiting_value")
    table, numeric = [], []
    for word, label in (*zip(CLASSES, CN_CLASSES), ("all", "总体")):
        cases = decisions if word == "all" else select(decisions, **{"class": word})
        errors = {method: metrics(cases, f"{method}_wrong").mean() for method in methods}
        delays = {method: metrics(cases, f"{method}_strokes").mean() for method in methods}
        delta_uniform = errors["waiting_value"] - errors["uniform"]
        delta_adaptive = errors["waiting_value"] - errors["adaptive"]
        table.append((label, *(f'{percent(errors[m])} / {delays[m]:.3f}' for m in methods),
                      signed(delta_uniform, 100), signed(delta_adaptive, 100)))
        numeric.append({"class": word, "unique_test_drawings": len({r["key_id"] for r in cases}),
                        "model_decisions": len(cases),
                        **{f"{m}_error": value for m, value in errors.items()},
                        **{f"{m}_strokes": value for m, value in delays.items()},
                        "delta_vs_uniform": delta_uniform, "delta_vs_adaptive": delta_adaptive})
    write_csv(RESULTS / "scale_class_metrics.csv", numeric)
    latex_table("scale_classes", ("类别", "统一阈值", "原始分段", "等待价值",
                                  r"$\Delta R_{\text{统一}}$", r"$\Delta R_{\text{分段}}$"),
                table, "lrrrrr")


def waiting_value_report():
    pilot = select(csv_rows("waiting_value.csv"), split="value_test")
    methods = tuple(WAIT_LABELS)
    rows = [(str(b) + r"\%", *[averaged_outcome(select(pilot, method=m, budget=b)) for m in methods])
            for b in (15, 18, 21)]
    latex_table("waiting_pilot", ("起始预算", *WAIT_LABELS.values()), rows, "lrrrr")
    if not (RESULTS / "scale_policies.csv").exists():
        return
    scaled_class_table()

    scale = csv_rows("scale_policies.csv")
    rows = []
    for model, label in SCALE_LABELS.items():
        for m, name in WAIT_LABELS.items():
            test = select(scale, model=model, split="final_test", budget=18, method=m)
            valid = select(scale, model=model, split="value_val", budget=18, method=m)
            rows.append((label, name, percent(metrics(valid, "error").mean()),
                         f'{metrics(valid, "strokes").mean():.3f}',
                         percent(metrics(test, "error").mean()),
                         f'{metrics(test, "strokes").mean():.3f}'))
    latex_table("scale", ("分类器及训练样本量", "作答策略", "验证误答", "验证笔数", "测试误答", "测试笔数"),
                rows, "llrrrr")

    rows = []
    seed_means = csv_rows("scale_paired_seed_means.csv")
    for label, row in zip(("只增训练数据", "同数据扩大 CNN", "数据、CNN 和策略联合",
                           "小 CNN / 2.4 万换策略", "小 CNN / 8 万换策略", "宽 CNN / 8 万换策略",
                           "宽 CNN 的等待价值与当前风险", "宽 CNN 的等待价值与原分段",
                           "原小 CNN 到集成等待价值",
                           "同一集成内更换策略"), seed_means):
        rows.append((label, signed(row["stroke_delta"]),
                     f'[{signed(row["stroke_ci_lo"])}, {signed(row["stroke_ci_hi"])}]',
                     signed(row["error_delta"], 100),
                     f'[{signed(row["error_ci_lo"], 100)}, {signed(row["error_ci_hi"], 100)}]'))
    latex_table("scale_intervals", ("改动", r"$\Delta D$", "95\\% 区间", r"$\Delta R$", "95\\% 区间"),
                rows, "lrrrr")

    wide = select(scale, model="scale_wide", split="final_test")
    rows = [(str(b) + r"\%", *[averaged_outcome(select(wide, method=m, budget=b)) for m in methods])
            for b in (15, 18, 21)]
    latex_table("scale_budgets", ("起始预算", *WAIT_LABELS.values()), rows, "lrrrr")

    rows = []
    for d in select(csv_rows("scale_wait_diagnostics.csv"), comparison="matched"):
        rows.append((d["stroke"], "较低" if d["group"] == "low" else "较高", d["total_weight"],
                     percent(d["mean_confidence"]), percent(d["current_error"]),
                     percent(d["continuation_error"]), f'{float(d["mean_additional_strokes"]):.2f}',
                     signed(d["observed_gain_per_stroke"], 100)))
    latex_table("waiting_diagnostics", ("笔数", "预测收益", "样本权重", "平均置信",
                                         "当前误答", "继续后误答", "额外笔数", "每笔收益"),
                rows, "lrrrrrrr")

    curves = csv_rows("scale_prefix_metrics.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.75), layout="constrained")
    colors = ("#7A8793", "#A47019", "#126593", "#008579")
    for (model, label), color, marker in zip(SCALE_LABELS.items(), colors, "o^sD"):
        xs = range(1, 9)
        acc = [100 * (1 - metrics(select(curves, mode=model, stage=t), "fixed_error").mean()) for t in xs]
        a.plot(xs, acc, color=color, marker=marker, markersize=4, label=label)
    a.set(xlabel="固定观察笔数", ylabel="全样本准确率（%）", xticks=range(1, 9))
    a.legend(frameon=False, fontsize=7.1, loc="lower right")
    colors = ("#126593", "#C45125", "#008579", "#745597")
    for (method, label), color, marker in zip(WAIT_LABELS.items(), colors, "o^Ds"):
        by_budget = [select(wide, method=method, budget=x) for x in (15, 18, 21)]
        d = [metrics(items, "strokes").mean() for items in by_budget]
        e = [metrics(items, "error").mean() * 100 for items in by_budget]
        b.plot(d, e, color=color, marker=marker, markersize=3.8, label=label)
    b.set(xlabel="平均作答笔数", ylabel="测试误答率（%）")
    b.legend(frameon=False, fontsize=7.0)
    for ax in (a, b):
        ax.grid(axis="y")
    save(fig, "scale_comparison")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    style()
    policies, intervals, stages = (csv_rows(name) for name in
                                  ("policies.csv", "paired_intervals.csv", "prefix_metrics.csv"))
    decision_rows = csv_rows("primary_decisions.csv")
    with np.load(RESULTS / f"prefix-{PRIMARY_SEED}" / "predictions.npz") as archive:
        scores = split_scores(archive, "test", CAP)
    with np.load(DATA / "test.npz") as archive:
        raster = archive["x"]
        assert np.array_equal(archive["key"], scores["key"])
    primary_tables(policies, intervals)
    length_figure(scores)
    classifier_figures(stages)
    trade_figure(policies, stages)
    stop_and_classes(decision_rows)
    examples(decision_rows, scores, raster)
    if (RESULTS / "followup.csv").exists():
        followup_report()
    if (RESULTS / "waiting_value.csv").exists():
        waiting_value_report()


if __name__ == "__main__":
    main()
