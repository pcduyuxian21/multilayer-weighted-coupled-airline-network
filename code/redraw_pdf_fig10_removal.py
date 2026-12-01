# -*- coding: utf-8 -*-
"""重绘论文图 10（按排名顺序移除 Top-35% 节点的网络鲁棒性衰减）· 英文 PDF，2 面板拆分。

数据：results_real/removal_curves.csv（method, frac, lcc, eff；
由 run_experiments_real.py 的 removal_robustness 在聚合网络上算出，frac≤0.35）。
  (a) 最大连通子图规模 LCC/N；(b) 全局效率 E/E0。

产出：figures/pdf/fig10a_removal_lcc.pdf / fig10b_removal_efficiency.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig10_removal.py
"""
import json
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import (use_fontsize, configure, ticks, C_METHOD,
                             method_label)
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（7）：纵轴 −0.05–1.05（刻度从 0 起、间隔 0.2）；
#   每个方法的颜色与图 8 完全一致；图例固定在主图内部右上角。
for _f in ["fig10a_removal_lcc.pdf", "fig10b_removal_efficiency.pdf"]:
    configure(_f, ylim=(-0.05, 1.05), yticks=ticks(0.0, 1.0, 0.2),
              legend=dict(loc="upper right", ncols=2, frameon=True,
                          framealpha=0.93))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)


rc = pd.read_csv(os.path.join(RES, "removal_curves.csv"))
cfg = json.load(open(os.path.join(RES, "unified_baseline_config.json"),
                     encoding="utf-8"))
METHODS = ["OURS"] + [m for m in cfg["all_baselines"] if m in set(rc.method)]


def lbl(m):
    return method_label(m)


PANELS = [
    ("lcc", "(a) Size of the largest connected component", "LCC / $N$",
     "fig10a_removal_lcc.pdf"),
    ("eff", "(b) Global efficiency decay", "$E / E_0$",
     "fig10b_removal_efficiency.pdf"),
]

for colu, title, ylab, fn in PANELS:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for m in METHODS:
        d = rc[rc.method == m].sort_values("frac")
        ax.plot(d["frac"], d[colu], lw=2.4 if m == "OURS" else 1.0,
                label=lbl(m), color=C_METHOD.get(m),
                alpha=1 if m == "OURS" else 0.75,
                zorder=10 if m == "OURS" else 1)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Fraction of nodes removed (in ranking order)")
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fn), bbox_inches="tight")
    plt.close(fig)
    print("[ok]", fn)

print("DONE fig10")
