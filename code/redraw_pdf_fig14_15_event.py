# -*- coding: utf-8 -*-
"""重绘论文图 14（真实事件节点移除后的网络效率与连通性变化，3 面板）与
图 15（真实事件移除后各业务层的失效副本数）· 英文 PDF。

数据：results_real/event_removal.csv（run_experiments_real.py 的真实事件移除实验：
深圳 ZGSZ / 海口 ZJHK / 浙江五机场三组）。

产出：figures/pdf/fig14a_event_lcc.pdf / fig14b_event_eff.pdf /
      fig14c_event_supra_eff.pdf / fig15_event_layers.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig14_15_event.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import use_fontsize, configure, ticks, C_GRP3
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（10）：图 14 三组柱状图原先用默认宽度（0.8）显得过粗，
#   收窄到 0.45；(11) 图 15 纵轴 0–5.5、间隔 1（最大失效副本数为 5）。
BAR_W = 0.45
configure("fig15_event_layers.pdf", ylim=(0, 5.5), yticks=ticks(0, 5, 1))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

ev = pd.read_csv(os.path.join(RES, "event_removal.csv"), encoding="utf-8-sig")

# 中文组名 → 英文（含 ICAO 码）
GROUP_EN = {
    "深圳机场(ZGSZ)": "Shenzhen\n(ZGSZ)",
    "海口机场(ZJHK)": "Haikou\n(ZJHK)",
    "浙江五机场": "Five Zhejiang\nairports",
}
groups = list(ev["group"])
for g in groups:
    assert g in GROUP_EN, "未知事件组: %s" % g
xlabels = [GROUP_EN[g] for g in groups]
# ★ 作者 2026-10-14 指令：改用《Nature》系配色（ggsci::npg；深蓝 / 青绿 / 朱红），
#   取代原先对比过强的 红-蓝-紫 组合，并与其它实验图的用色风格一致。
COLORS = C_GRP3

# ---------------- 图 14：三项指标各一件 ----------------
PANELS = [
    ("agg_lcc_ratio", "LCC / $N$ of the aggregated network",
     "fig14a_event_lcc.pdf"),
    ("agg_eff_ratio", "$E / E_0$ of the aggregated network",
     "fig14b_event_eff.pdf"),
    ("sup_eff_ratio", "$E / E_0$ of the supra-network",
     "fig14c_event_supra_eff.pdf"),
]
LETTER = {"agg_lcc_ratio": "a", "agg_eff_ratio": "b", "sup_eff_ratio": "c"}

for colu, ylab, fn in PANELS:
    vals = [ev[ev.group == g][colu].values[0] for g in groups]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.bar(range(len(groups)), vals, BAR_W, color=COLORS, edgecolor="white")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel(ylab)
    ax.set_title("(%s) %s after real-event node removal"
                 % (LETTER[colu], ylab), fontsize=10.5)
    ax.grid(alpha=0.3, axis="y")
    ymin = min(vals)
    ax.set_ylim(max(0.0, ymin - 0.06), 1.01)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, "%.3f" % v, ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fn), bbox_inches="tight")
    plt.close(fig)
    print("[ok]", fn)

# ---------------- 图 15：各层失效副本数 ----------------
LAYERS = ["dom", "int", "cargo"]
LAYER_EN = {"dom": "Domestic passenger", "int": "International passenger",
            "cargo": "Cargo"}
x = np.arange(len(groups))
w = 0.25
fig, ax = plt.subplots(figsize=(6.8, 4.8))
for i, l in enumerate(LAYERS):
    vals = [ev[ev.group == g]["failed_%s" % l].values[0] for g in groups]
    ax.bar(x + (i - 1) * w, vals, w, label=LAYER_EN[l],
           color=C_GRP3[i], edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(xlabels, fontsize=9)
ax.set_ylabel("Number of failed layer copies")
ax.set_title("Failed layer copies after real-event node removal", fontsize=10.5)
ax.legend()
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig15_event_layers.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig15_event_layers.pdf")
print("DONE fig14/15")
