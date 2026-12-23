"""Build paper tables and plots for the architecture controls and the first-stroke replication."""
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_statistics import (R, FIRST, QWEN, csv_rows, read_json, THREE, full_test, replication,
                              policy_pairs, write_csv)
from report import save, style, latex_table, percent

GROUPS = (("scale_wide",3,"宽 CNN"),("vit_matched",3,"等规模 ViT"),
          ("scale_wide",1,"宽 CNN"),("vit_tiny",1,"ViT-Tiny 改型"),("qwen_2b",1,"Qwen+LoRA"))
COLORS = ("#126593","#745597","#A47019","#C45125")


def plot_full(index):
    style()
    fig, ax = plt.subplots(1,2,figsize=(7.1,3.0), gridspec_kw={"width_ratios":[1,1.08]})
    x = np.arange(1,9)
    legend = []
    for i, (name,count,label) in enumerate((GROUPS[2],GROUPS[1],GROUPS[3],GROUPS[4])):
        # Single seed throughout this figure to keep all four architectures paired.
        points = [index[name,1,"fixed_"+str(t)] for t in x]
        y = np.array([float(row["score"]) for row in points]) * 100
        line, = ax[0].plot(x,y,marker=("o","^","D","s")[i],ms=3.9,lw=1.55,
                           color=COLORS[i],label=label)
        legend.append(line)
        if name != "scale_wide":
            d,lo,hi = [100*np.array([float(row[k]) for row in points])
                       for k in ("delta","lower","upper")]
            ax[1].plot(x,d,color=COLORS[i],marker=("o","^","D","s")[i],ms=3.9,lw=1.55)
            ax[1].fill_between(x,lo,hi,color=COLORS[i],alpha=.15,lw=0)
    for a in ax:
        a.set(xticks=x,xlabel="最多观察笔数")
        a.grid(axis="y")
    ax[1].axhline(0,color=COLORS[0],ls="--",lw=1)
    ax[0].set_ylabel("全体草图准确率（%）")
    ax[1].set_ylabel("相对宽 CNN 的差值（百分点）")
    fig.legend(handles=legend,ncol=4,frameon=False,loc="upper center",
               bbox_to_anchor=(.51,1.05),columnspacing=1.15,handlelength=1.8)
    fig.subplots_adjust(top=.86,bottom=.2,wspace=.36)
    save(fig,"model-curves")


def table_full(index):
    data=[]
    for tag,count,label in GROUPS:
        run=read_json(R/f"{tag}-101"/"run.json")
        param=f"{run['parameters']/1e4:.1f} 万" if tag!="qwen_2b" else "约 20 亿"
        stages = [index[tag,count,"fixed_"+str(t)] for t in (1,2,3,8)]
        data.append([label,param,str(count)]+[percent(r["score"]) for r in stages])
    latex_table("model-fixed",["模型","总参数量","种子数","1 笔","2 笔","3 笔","截止"],data,"llrrrrr")


def table_rules():
    data = []
    rows = [r for path in [R/"scale_policies.csv", R/"vit_policies.csv", QWEN/"policies.csv"]
            for r in csv_rows(path) if r["method"]=="waiting_value"]
    for tag,count,label in GROUPS:
        values = []
        for budget in ("18","21"):
            subset = [r for r in rows if r["model"]==tag and r["budget"]==budget
                      and int(r["seed"]) in THREE[:count]]
            val,test = [[r for r in subset if r["split"]==s] for s in ("value_val","final_test")]
            assert len(val)==len(test)==count
            def avg(items,k):
                return np.mean([float(i[k]) for i in items])
            n = sum(float(r["error"]) <= int(budget)/100 for r in val)
            values += [f"{n}/{count}", percent(avg(test,"error")),str(Decimal(str(avg(test,'strokes'))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))]
        data.append([label+("（3）" if count==3 else "（1）"),*values])
    two_rows = [r"\multicolumn{1}{l}{模型（种子数）} & \multicolumn{3}{c}{18\% 验证预算} & \multicolumn{3}{c}{21\% 验证预算}\\",
                r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",r" & 达标 & 误答率 & 笔数 & 达标 & 误答率 & 笔数"]
    latex_table("model-policies",["\n".join(two_rows)],data,"lrrrrrr")


def interval_str(row):
    return "$[" + f"{100*row['lower']:+.2f}, {100*row['upper']:+.2f}" + "]$"


def table_replication(first):
    rows = []
    pairs = { (r["model"],r["reference"]):r for r in first}
    for tag,ref,name,base in [
        ("vit_matched","scale_wide","等规模 ViT","宽 CNN"),
        ("vit_tiny-101","scale_wide-101","ViT-Tiny 改型","宽 CNN"),
        ("original","scale_wide-101","Qwen+LoRA","宽 CNN"),
        ("head","original","仅调分类头","Qwen+LoRA"),
        ("joint","head","联合微调","仅调分类头"),
        ("joint","scale_wide-101","联合微调","宽 CNN")]:
        r = pairs[tag,ref]
        rows.append([name,base,percent(r["score"]),percent(r["base"]),f"{100*r['delta']:+.2f}",interval_str(r)])
    latex_table("first-replication",["方案","参照","准确率","参照准确率","差值","95\\% 区间"],
                rows,"llrrrr")


def main():
    full, keys = full_test()
    first = replication(keys)
    rules = policy_pairs()
    write_csv(R/"paired_recognition.csv",full+first)
    write_csv(R/"paired_stopping.csv",rules)
    idx = {(r["model"],r["seeds"],r["metric"]):r for r in full}
    table_full(idx)
    plot_full(idx)
    table_rules()
    table_replication(first)
    for row in full+first+rules:
        if row["metric"] in ("first","deadline","gain","policy_wrong","policy_strokes"):
            print(row)


if __name__ == "__main__":
    main()
