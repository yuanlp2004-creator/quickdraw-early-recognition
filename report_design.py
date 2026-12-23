"""Rebuild the analytical figures directly from archived test predictions and logs.

No model loading, raster cache, network access or inference is needed.
All coordinates in the drawing helpers are typographic points.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, colors
from matplotlib.patches import Rectangle, PathPatch, FancyArrowPatch
from matplotlib.path import Path as MPath

from prepare_data import CLASSES, CN_CLASSES, raster

ROOT = Path(__file__).resolve().parent
R, OUT = ROOT / "results", ROOT / "paper" / "figures"
INK, SUB, LINE, PALE = "#152F46", "#465F75", "#D8E3EB", "#F1F6F9"
BLUE, RED, JADE, GOLD, VIOLET = "#126593", "#C45125", "#008579", "#A47019", "#745597"
WHITE = "#FFFFFF"
# Selected to show successes in both directions. Neither example defines a subgroup.
CASES = (5885911252336640, 5093354113073152)
for font in ("C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
        break
plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False,
                     "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def rows(file):
    with (R / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(file):
    return json.loads((R / file).read_text(encoding="utf-8-sig"))


def canvas(height, width=480):
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    ax.figure.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(ax.figure)


def txt(ax, x, y, value, fs=10.5, color=INK, align="center", bold=False, **kw):
    ax.text(x, y, value, fontsize=fs, color=color, va="center", ha=align,
            fontweight="bold" if bold else "normal", zorder=5, **kw)


def box(ax, x, y, w, h, c=PALE, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=c, lw=0, **kw))


def line(ax, x, y, u, v, c=LINE, lw=.7, **kw):
    ax.plot([x, u], [y, v], lw=lw, color=c, **kw)


def header(ax, x, y, letter, title, c=BLUE):
    box(ax, x, y-8, 16, 16, c)
    txt(ax, x+8, y, letter, 10.5, WHITE, bold=True)
    txt(ax, x+23, y, title, 11.5, INK, "left", True)


def points(ax, x, y, color, size=5, shape="o", edge=WHITE, ew=.9):
    ax.plot(x, y, marker=shape, markersize=size, color=color, mew=ew, mec=edge,
            zorder=4, ls="none")


def sketch(ax, strokes, x, y, w, h, t, highlight=True):
    # Normalize solely on the visible part, just like the model input.
    paths = [np.array(s[:2], dtype=float).T for s in strokes[:t]]
    pts = np.concatenate(paths)
    mid = (pts.min(0)+pts.max(0))*.5
    factor = min(w,h) / max(1, np.ptp(pts, axis=0).max())
    for i, path in enumerate(paths):
        xx, yy = ((path-mid)*factor+(x, y)).T
        color = JADE if highlight and i == t-1 else INK
        if len(xx) < 2:
            points(ax, xx, yy, color, 2, edge=color)
        else:
            ax.plot(xx, yy, lw=1.85 if min(w,h) > 35 else 1.25, color=color)


def paired():
    archives = [np.load(R / name) for name in (
        "scale_wide-101/scale_predictions.npz", "qwen_2b-101/qwen_predictions_complete.npz")]
    keys, labels, lengths = [archives[0]["final_test_"+s] for s in ("key", "y", "length")]
    assert len(np.unique(keys)) == len(labels) == 10000 and np.all(np.bincount(labels)==1000)
    for col, vals in zip(("key", "y", "length"), (keys, labels, lengths)):
        np.testing.assert_array_equal(archives[1]["final_test_"+col], vals)
    probs, stops, hits = [], [], []
    k = np.minimum(np.arange(8)[None,:], lengths[:,None]-1)
    for data, filename, model in zip(archives, ("scale_decisions.csv", "qwen_2b-101/decisions.csv"),
                                     ("scale_wide", "qwen_2b")):
        logits = data["final_test_logits"].astype(float)[np.arange(len(keys))[:,None], k]
        p = np.exp(logits - logits.max(2, keepdims=True))
        probs.append(p/p.sum(2, keepdims=True))
        hits.append(p.argmax(2)==labels[:,None])
        records = [d for d in rows(filename) if d["model"]==model and d["seed"]=="101"]
        np.testing.assert_array_equal(keys, [int(r["key_id"]) for r in records])
        stop = np.array([int(r["waiting_value_strokes"]) for r in records])
        assert np.all((stop>=1) & (stop<=np.minimum(lengths,8)))
        np.testing.assert_array_equal(~hits[-1][np.arange(len(keys)),stop-1],
                                      [int(r["waiting_value_wrong"]) for r in records])
        stops.append(stop)
    examples = []
    for case in CASES:
        idx, = np.flatnonzero(keys==case)
        with (ROOT / "data" / f"scale-{CLASSES[labels[idx]]}.ndjson").open(encoding="utf-8") as f:
            record = next(d for d in map(json.loads, f) if int(d["key_id"])==case)
        assert record["word"] == CLASSES[labels[idx]] and len(record["drawing"])==lengths[idx]==6
        examples.append((record["drawing"], CN_CLASSES[labels[idx]], np.array(probs)[:,idx],
                         np.array(stops)[:,idx]))
    return labels, hits, examples


def trajectories(examples):
    ax = canvas(274)
    for n,(strokes, label, prob, stop) in enumerate(examples):
        y = 12 + n*140
        header(ax, 2, y, "AB"[n], "真值  "+label, INK)
        if n: line(ax, 2, y-19, 478, y-19)
        for j in range(6):
            x = 106 + 67.5*j
            txt(ax, x, y, f"第 {j+1} 笔", 10, SUB)
            box(ax, x-32, y+13, 64, 51, "#F4F7FA")
            sketch(ax, strokes, x, y+38, 54, 42, j+1)
            for m, color in enumerate((BLUE,RED)):
                v = y+80+m*28
                if j==0:
                    line(ax, 4, v-8, 4, v+8, color, 2.6)
                    txt(ax, 9, v, ("宽 CNN","Qwen+LoRA")[m], 9.4 if m else 10.6, color, "left", True)
                p = prob[m,j]
                live = j+1 <= stop[m]
                done = j+1 == stop[m]
                if done:
                    box(ax, x-32, v-12, 64, 24, color)
                caption = f"{CN_CLASSES[p.argmax()]} {p.max()*100:.0f}%"
                txt(ax, x, v, caption, 10.3, WHITE if done else INK if live else "#718699", bold=done)
    save(ax,"traces")


def pipeline(example):
    strokes, label, prob, stop = example
    assert label=="猫" and stop[0]==3
    ax = canvas(161)
    for j, (x, s) in enumerate(((2,"接收笔画"),(115,"前缀栅格化"),(231,"宽 CNN 打分"),(376,"停止决策"))):
        header(ax,x,11,str(j+1),s)
    for x in (97,209,352):
        ax.add_patch(FancyArrowPatch((x,55),(x+17,55),arrowstyle="-|>",mutation_scale=10,lw=1.3,color=SUB))
    sketch(ax, strokes, 48, 56, 58, 49, 2)
    grid = raster(strokes[:2])
    # Retain the original 48x48 cells as vector rectangles, with no interpolation.
    ax.pcolormesh(np.linspace(134,188,49),np.linspace(29,83,49),grid,
                  shading="flat",cmap="gray",vmin=0,vmax=255,antialiased=False)
    p = prob[0,1]
    for j,i in enumerate(p.argsort()[::-1][:3]):
        y=39+18*j
        txt(ax,234,y,CN_CLASSES[i],10,INK,"left")
        box(ax,260,y-3.5,49,7,"#E3ECF1")
        box(ax,260,y-3.5,49*p[i],7,BLUE if j==0 else "#72A7C4")
        txt(ax,348,y,f"{p[i]*100:.1f}%",10,INK,"right")
    box(ax,377,29,100,23,"#DDF3EE")
    txt(ax,427,40,"等待下一笔",10.6,JADE,bold=True)
    box(ax,377,58,100,23,"#E4EEF6")
    txt(ax,427,69,"提交类别",10.6,BLUE,bold=True)
    for x, s in ((48,"可见前 2 笔"),(161,"48 × 48 像素"),(290,"得分最高的三类"),(427,"截止时必须作答")):
        txt(ax,x,97,s,10,SUB)
    ax.plot([477,479,479,48,48],[40,40,113,113,106],color=JADE,lw=1.1)
    points(ax,48,106,JADE,5.2,"^",JADE,.1)
    box(ax,188,107,133,12,WHITE,zorder=3)
    txt(ax,254,113,"等待时更新可见前缀",9.5,JADE)
    box(ax,2,129,476,29,PALE)
    for x, s, v in ((15,"训练","学习分类器"),(161,"验证","选择作答规则"),(319,"测试","逐图回放并计分")):
        txt(ax,x,143,s,10.7,BLUE,"left",True)
        txt(ax,x+32,143,v,10.5,INK,"left")
    save(ax,"pipeline")


def transitions(hits):
    # State order is both correct, CNN only, Qwen only, both incorrect.
    state = 2*(~hits[0]) + (~hits[1])
    stages = (0,1,3,7)
    palette = [JADE,BLUE,RED,"#667B92"]
    ax = canvas(312)
    for x, s, c in zip([5,96,217,389], ["均答对", "仅宽 CNN 答对", "仅 Qwen+LoRA 答对", "均答错"], palette):
        box(ax,x,5,10,10,c)
        txt(ax,x+16,10,s,10.5,INK,"left",True)
    xs = [29,169.5,310.5,451]
    scale = .023
    w = 25
    counts = np.array([np.bincount(state[:,t],minlength=4) for t in stages])
    top = 47 + (counts.cumsum(1)-counts)*scale + np.arange(4)[None,:]*10
    for i,x in enumerate(xs):
        txt(ax,x,33,["首笔","第 2 笔","第 4 笔","截止"][i],11.5,INK,bold=True)
        for j, n in enumerate(counts[i]):
            y=top[i,j]
            box(ax,x-w,y,w*2,n*scale,palette[j],zorder=3)
            txt(ax,x,y+n*scale/2,f"{n:,}",10.3,WHITE,bold=True)
        if i==len(stages)-1:
            break
        joint = np.bincount(4*state[:,stages[i]]+state[:,stages[i+1]],minlength=16).reshape(4,4)
        np.testing.assert_array_equal(joint.sum(1),counts[i])
        np.testing.assert_array_equal(joint.sum(0),counts[i+1])
        x0,x1=x+w,xs[i+1]-w
        mid=(x0+x1)/2
        for src,dst in sorted(np.ndindex(4,4),key=lambda ij:-joint[ij]):
            a=top[i,src]+scale*joint[src,:dst].sum()
            b=top[i+1,dst]+scale*joint[:src,dst].sum()
            h=joint[src,dst]*scale
            verts=[(x0,a),(mid,a),(mid,b),(x1,b),(x1,b+h),(mid,b+h),(mid,a+h),(x0,a+h),(x0,a)]
            path=MPath(verts,[1,4,4,4,2,4,4,4,79])
            ax.add_patch(PathPatch(path,fc=palette[src],alpha=.38 if src==dst else .61,ec="none",lw=0))
    print("Paired states",counts.tolist())
    save(ax,"flows")


def classes(labels, hits):
    difference = hits[1].astype(float)-hits[0].astype(float)
    delta = 100*np.array([difference[labels==i].mean(0) for i in range(len(CLASSES))])
    np.testing.assert_allclose(delta.mean(0),100*difference.mean(0),atol=1e-12)
    order = np.argsort(delta[:,0])
    cmap = colors.LinearSegmentedColormap.from_list(
        "paired", [BLUE,"#83B9D5","#F5F8FA","#F6AD81",RED],N=513)
    def paint(d):
        return cmap(.5+d/80)
    ax=canvas(288)
    txt(ax,3,11,"宽 CNN 占优",10.4,BLUE,"left",True)
    txt(ax,477,11,"Qwen+LoRA 占优",10.4,RED,"right",True)
    for i in range(200):
        box(ax,112+i*1.28,4,1.85,11,paint(-40+i*80/199))
    for i,val in enumerate(["−40","−20","0","+20","+40"]):
        txt(ax,112+i*64,24,val,9.1,SUB)
    txt(ax,4,45,"真实类别",10,SUB,"left",True)
    for col in range(8):
        txt(ax,88+52*col,45, f"{col+1} 笔" if col<7 else "截止",10.4,SUB,bold=True)
    for row,i in enumerate([*order,-1]):
        total = i==-1
        y=65+20.5*row+5*total
        if total:
            line(ax,3,y-13,478,y-13,INK,.75)
        txt(ax,4,y,"总体" if total else CN_CLASSES[i],10.5,INK,"left",total)
        for col,d in enumerate(delta.mean(0) if total else delta[i]):
            x=88+52*col
            box(ax,x-25.3,y-9.6,50.6,19.2,paint(d))
            v=f"{d:+.2f}" if total else f"{d:+.1f}" if d else "0.0"
            txt(ax,x,y,v.replace("-","−"),10.4,WHITE if abs(d)>30 else INK,bold=total)
    print("Class differences, percentage points",delta[:,[0,7]].round(1).tolist())
    save(ax,"by-class")


def savings():
    ax=canvas(212)
    header(ax,2,11,"A","逐项调整后的平均作答笔数")
    header(ax,257,11,"B","匹配后每多等一笔的误答降幅",JADE)
    line(ax,246,4,246,208,LINE,.85)
    policies = [r for r in rows("scale_policies.csv") if r["split"]=="final_test" and r["budget"]=="18"]
    configs = [("prefix","uniform"),("scale_cnn","uniform"),("scale_wide","uniform"),("scale_wide","waiting_value")]
    def strokes(model,method):
        selected = [r for r in policies if r["model"]==model and r["method"]==method]
        assert len(selected)==3
        return np.mean([float(r["strokes"]) for r in selected])
    values = np.array([strokes(*config) for config in configs])
    nums = [r for r in rows("scale_paired_seed_means.csv")]
    for i in range(3):
        row, = [r for r in nums if (r["prior_model"],r["prior_method"])==configs[i] and
                (r["new_model"],r["new_method"])==configs[i+1]]
        assert abs(values[i+1]-values[i]-float(row["stroke_delta"]))<1e-9
    for v in np.arange(2.2,2.81,.2):
        y=160-(v-2.2)*181
        line(ax,25,y,234,y,zorder=0)
        txt(ax,20,y,f"{v:.1f}",9.1,SUB,"right")
    for i,v in enumerate(values):
        x=47+55*i
        y=160-(v-2.2)*181
        c=[INK,BLUE,VIOLET,JADE][i]
        if i:
            prior=160-(values[i-1]-2.2)*181
            line(ax,x-55,prior,x-13,prior,SUB,.85,ls=(0,(2,2)))
            box(ax,x-13,prior,26,y-prior,c)
        line(ax,x-14,y,x+14,y,c,2)
        box(ax,x-17,y+4,34,14,WHITE,zorder=3)
        txt(ax,x,y+11,f"{v:.3f}",10.5,c,bold=True)
        txt(ax,x,180,["基线","增数据","换网络","换策略"][i],10.2,INK)
        txt(ax,x,198,"变化量" if i==0 else f"−{values[i-1]-v:.3f}",10,c,bold=i!=0)
    diag = [r for r in rows("scale_wait_diagnostics.csv") if r["comparison"]=="matched"]
    for k,(group,name,color) in enumerate([("low","低预测收益","#7893A9"),("high","高预测收益",JADE)]):
        box(ax,277+102*k,31,10,10,color)
        txt(ax,293+102*k,36,name,10,INK,"left")
    txt(ax,257,56,"百分点 / 笔",9.5,SUB,"left")
    for tick in [0,3,6,9,12]:
        x=308+tick*13.5
        line(ax,x,67,x,172,zorder=0)
        txt(ax,x,186,str(tick),9.5,SUB)
    for j,t in enumerate([2,3]):
        y=90+54*j
        txt(ax,258,y,f"第 {t} 笔",10,INK,"left",True)
        for k,(g,color) in enumerate([("low","#7893A9"),("high",JADE)]):
            r,=[row for row in diag if row["stroke"]==str(t) and row["group"]==g]
            v=100*float(r["observed_gain_per_stroke"])
            a=y-10+20*k
            box(ax,308,a-7.7,v*13.5,15.4,color)
            txt(ax,308+v*13.5-4,a,f"{v:.2f}",10.3,WHITE,"right",True)
    save(ax,"wait-benefit")


def replication():
    data = np.load(R / "first_qwen-101/first_predictions.npz")
    assert len(np.unique(data["key"]))==len(data["y"])==6000
    hit={s: data[s].argmax(1)==data["y"] for s in ("original","head","joint")}
    stats=[r for r in rows("paired_recognition.csv") if r["dataset"]=="first_test" and r["metric"]=="first"]
    ax=canvas(179)
    header(ax,2,12,"A","Qwen+LoRA 续训前后的对错变化")
    header(ax,277,12,"B","准确率差与 95% 配对区间",JADE)
    for x, s, c in [(112,"由对变错",RED),(217,"由错变对",BLUE)]:
        box(ax,x-18,32,9,9,c)
        txt(ax,x-4,36,s,10,c,"left",True)
    txt(ax,4,36,"方案 / 参照",10,SUB,"left")
    txt(ax,476,36,"百分点",9.5,SUB,"right")
    line(ax,269,30,269,174)
    for i in range(-1,4):
        x=322+38*i
        line(ax,x,48,x,150,INK if i==0 else LINE,.9,ls="--" if i==0 else "-")
        txt(ax,x,164,str(i).replace("-","−"),9.8,SUB)
    line(ax,178,48,178,150,INK,.65)
    for j,(a,b,title) in enumerate([("head","original","分类头 / 初调"),
                                    ("joint","original","联合 / 初调"),
                                    ("joint","head","联合 / 分类头")]):
        r,=[row for row in stats if row["model"]==a and row["reference"]==b]
        win,lose=int((hit[a]&~hit[b]).sum()),int((~hit[a]&hit[b]).sum())
        print(title,win,lose)
        delta,lo,hi=[float(r[k])*100 for k in ("delta","lower","upper")]
        assert abs(delta-(win-lose)/60)<1e-8
        y=65+34*j
        txt(ax,3,y,title,10.2,INK,"left",j==2)
        for n,dir_,clr in [(lose,-1,RED),(win,1,BLUE)]:
            w=n*.163
            box(ax,178+min(dir_*w,0),y-8,w,16,clr)
            txt(ax,178+dir_*(w+4),y,str(n),10.2,clr,"left" if dir_>0 else "right",True)
        for t in (lo,hi):
            line(ax,322+t*38,y-3,322+t*38,y+3,JADE,1.3)
        line(ax,322+lo*38,y,322+hi*38,y,JADE,1.7)
        points(ax,322+delta*38,y,JADE,7,"D")
        txt(ax,476,y,f"{delta:+.2f}",10.4,INK,"right",True)
    txt(ax,178,164,"草图数（张）",9.5,SUB)
    save(ax,"adaptation")



def adaptation_map():
    data = read("first_qwen-101/protocol.json")
    assert data["blocks"]==[20,21,22,23] and data["projections"]==["qkv","proj"]
    params = {r["model"]:int(r["trainable"]) for r in rows("training_cost.csv") if r["seed"]=="101"}
    ax=canvas(293)
    header(ax,2,11,"A","单个投影层的低秩适配")
    txt(ax,478,11,f"秩  r = {data['rank']}     缩放  α / r = {data['alpha']/data['rank']:.0f}",10.2,SUB,"right")
    def arrow(x,y,x2,y2,c=SUB):
        ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle="-|>",mutation_scale=10,
                                     shrinkA=0,shrinkB=0,lw=1.2,color=c))
    def block(x,y,w,title,c,fg):
        box(ax,x,y-13,w,26,c)
        txt(ax,x+w/2,y,title,10.9,fg,bold=True)
    txt(ax,4,64,"输入 x",11,INK,"left",True)
    line(ax,44,64,75,64,INK,1.3)
    points(ax,75,64,INK,5.4,edge=INK)
    for y,c,end in [(42,SUB,175),(87,JADE,114)]:
        line(ax,75,64,75,y,c,1.2)
        arrow(75,y,end-4,y,c)
    block(175,42,113,"原投影（冻结）","#DFE8F0",INK)
    block(114,87,72,"降维  A",JADE,WHITE)
    block(211,87,72,"升维  B",JADE,WHITE)
    block(310,87,54,"α / r","#D9F1ED",JADE)
    arrow(186,87,207,87,JADE)
    arrow(283,87,306,87,JADE)
    for x,y,c,offset in [(288,42,SUB,-10),(364,87,JADE,10)]:
        line(ax,x,y,396,y,c,1.2)
        arrow(396,y,396,64+offset,c)
    points(ax,396,64,WHITE,17,"o",INK,1.2)
    txt(ax,396,63.8,"+",14,INK,bold=True)
    arrow(405,64,436,64)
    txt(ax,478,64,"输出 z",11,INK,"right",True)
    line(ax,2,116,478,116)
    header(ax,2,135,"B","联合微调中的视觉适配位置",JADE)
    txt(ax,478,135,"注意力的 QKV 投影与输出投影",10,SUB,"right")
    for i in range(24):
        x=3+i*19.85
        box(ax,x,153,17.8,18,JADE if i in data["blocks"] else "#DFE8F0")
        txt(ax,x+8.9,162,str(i),9.3,WHITE if i>=20 else SUB,bold=i>=20)
    for x,t in zip((4,133,233,322,435),("Qwen3.5-2B","语言 LoRA","视觉 LoRA","分类头","更新参数量")):
        txt(ax,x,194,t,10.2,SUB,"left" if x==4 else "center",True)
    for j,(mode,what,vals) in enumerate([("qwen_2b","初次微调",(1,-1,1)),("head","仅调分类头",(0,-1,1)),
                                         ("joint","联合微调",(0,1,1))]):
        y=219+j*27
        txt(ax,4,y,what,10.7,INK,"left",j==2)
        for x,v in zip([133,233,322],vals):
            box(ax,x-40,y-11,80,22,{1:BLUE,0:"#DFE8F0",-1:PALE}[v])
            txt(ax,x,y,{1:"更新",0:"冻结",-1:"未加入"}[v],10.5,WHITE if v==1 else SUB,bold=v==1)
        txt(ax,475,y,f"{params[mode]:,}",10.6,INK,"right",j==2)
    save(ax,"lora-map")

def cost():
    train = {r["model"]:float(r["seconds"]) for r in rows("training_cost.csv")
             if r["seed"]=="101" and r["drawings"]=="80000"}
    bench = [read("first_models.json")["latency"], read("qwen_2b-101/evaluation.json")["single_prefix_latency"]]
    ax=canvas(245)
    header(ax,2,11,"A","训练记录（秒）")
    header(ax,248,11,"B","单前缀推理中位数（毫秒）",JADE)
    line(ax,239,4,239,242)
    names = {"scale_cnn":"小 CNN","scale_wide":"宽 CNN","vit_matched":"等规模 ViT",
             "vit_tiny":"ViT-Tiny","qwen_2b":"Qwen+LoRA"}
    colors_ = dict(zip(names,[SUB,BLUE,VIOLET,GOLD,RED]))
    modes = dict(zip(names,["o","o","D","^","s"]))
    for j in range(2):
        offset = j*246
        xs = [100,300,1000,3000,10000] if not j else [1,3,10,30,100]
        def x(v):
            return offset+70+np.log10(v/xs[0])*52
        for t in xs:
            line(ax,x(t),43,x(t),177)
            txt(ax,x(t),189,str(t) if t<1000 else str(t//1000)+"k",9.2,SUB)
        txt(ax,offset+231,33,"实测值",9.2,SUB,"right")
        txt(ax,offset+3,33,"模型",9.2,SUB,"left")
        line(ax,offset+3,43,offset+231,43)
        ylist=[58,83,108,133,163] if not j else [58,83,108,138,163]
        subset = list(names) if not j else ["scale_wide","vit_matched","vit_tiny","scale_wide","qwen_2b"]
        for k,(s,y) in enumerate(zip(subset,ylist)):
            c=colors_[s]
            v=train[s] if not j else bench[int(k>=3)][s]["median_ms"]
            txt(ax,offset+3,y,names[s],9.4 if s=="qwen_2b" else 10,c,"left",s in ("scale_wide","qwen_2b"))
            line(ax,x(xs[0]),y,x(v),y,c,1.7)
            points(ax,x(v),y,c,8,modes[s])
            txt(ax,offset+231,y,f"{v:,.1f}" if not j else f"{v:.2f}",10,c,"right",True)
        ysplit=148 if not j else 123
        line(ax,offset+3,ysplit,offset+231,ysplit,"#94ABBA",.85,ls=(0,(3,3)))
        box(ax,offset+2,207,229,32,PALE)
        ratio = (train["qwen_2b"]/train["scale_wide"] if not j else
                 bench[1]["qwen_2b"]["median_ms"]/bench[1]["scale_wide"]["median_ms"])
        txt(ax,offset+12,223,"Qwen+LoRA / 宽 CNN" if not j else "同轮 Qwen+LoRA / 宽 CNN",10.5,INK,"left")
        txt(ax,offset+223,223,f"{ratio:.1f} 倍",14.5,RED,"right",True)
    save(ax,"cost-profile")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    labels, hits, cases = paired()
    trajectories(cases)
    pipeline(cases[0])
    transitions(hits)
    classes(labels,hits)
    savings()
    replication()
    adaptation_map()
    cost()

