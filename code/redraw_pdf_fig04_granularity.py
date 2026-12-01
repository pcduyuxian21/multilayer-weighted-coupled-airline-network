# -*- coding: utf-8 -*-
"""重绘论文图 4（排序细粒度诊断）· 英文 PDF，3 面板拆分。

数据与口径同 plot_fig3_rankfreq.py 的 figF3_granularity（只读
finegrained_metrics.csv 与 rankfreq_by_scope.csv）：
  (a) 可区分名次数（按切面的分组柱状图）
  (b) 最大并列规模（对数轴柱状图）
  (c) 名次覆盖率（阶梯累积曲线 vs 对角线）

产出：figures/pdf/fig04a_distinct_ranks.pdf / fig04b_max_tie.pdf / fig04c_rank_coverage.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig04_granularity.py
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

# ★ 作者 2026-10-14 第三轮指令（2）：(a) 纵轴 0–400、间隔 50；图例固定在主图内部上方居中；
#   三组切面的配色改用《Nature》系 npg 色板（与图 14/15、图 11 同源，全文风格统一）。
SCOPE_COLORS = C_GRP3
configure("fig04a_distinct_ranks.pdf", ylim=(0, 400), yticks=ticks(0, 400, 50),
          legend=dict(loc="upper center", ncols=3))
DAT = os.path.join(BASE, "data", "results_fig3_fig9")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

C_OURS = "#C0392B"
CMAP = {
    "OURS": C_OURS, "DC": "#1F6F3F", "BC": "#E67E22", "CC": "#8E44AD",
    "EC": "#16A085", "PR": "#2980B9", "WKS": "#B7950B", "EDCC": "#5D4037",
    "FTOPSIS": "#7F8C8D", "PC": "#9B59B6", "DCC": "#D35400",
}

mt = pd.read_csv(os.path.join(DAT, "finegrained_metrics.csv"))
rf = pd.read_csv(os.path.join(DAT, "rankfreq_by_scope.csv"))
METHODS = [m for m in CMAP if m in set(mt.method)]
x = np.arange(len(METHODS))
m267 = mt[mt.scope == "CN267"].set_index("method")

SCOPE_ORDER = ["CN267", "CN_INT", "CN_CARGO"]
SCOPE_LAB = {"CN267": "All Chinese airports",
             "CN_INT": "International passenger layer",
             "CN_CARGO": "Cargo layer"}


def lbl(m):
    return "Proposed" if m == "OURS" else m


# ---------------- (a) 可区分名次数 ----------------
fig, a1 = plt.subplots(figsize=(7.6, 5.2))
w = 0.26
for i, sc in enumerate(SCOPE_ORDER):
    d = mt[mt.scope == sc].set_index("method").reindex(METHODS)
    a1.bar(x + (i - 1) * w, d["n_distinct"].values, w * 0.92,
           color=SCOPE_COLORS[i], label=SCOPE_LAB[sc],
           edgecolor="white", linewidth=0.4)
for xi, m in zip(x, METHODS):
    v = int(m267.loc[m, "n_distinct"])
    a1.text(xi, v + 7, str(v), ha="center", fontsize=7, color="#333333")
a1.axhline(267, color=C_OURS, lw=1.0, ls="--")
# 纵轴上限改为 400 后，说明文字的位置随之调整：压住柱顶的“267”数值标签、
# 或顶到上方居中的图例都要避开，0.77 是两处的空档（单位：axes 坐标）
a1.text(0.02, 0.77, "267 = every Chinese airport uniquely ranked",
        transform=a1.transAxes, ha="left", fontsize=8.5, color=C_OURS)
a1.set_xticks(x)
a1.set_xticklabels([lbl(m) for m in METHODS], rotation=45, ha="right", fontsize=8.5)
# ★ 作者 2026-10-14 第四轮指令（1）：纵轴标题改为 "Number of distinguish able ranks"
a1.set_ylabel("Number of distinguish able ranks")
a1.set_ylim(0, 372)
a1.set_title("(a) Ranking granularity: distinguishable ranks (larger is finer)",
             fontsize=10.5)
a1.legend(fontsize=7.5, loc="upper center", ncol=3, framealpha=1.0)
a1.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig04a_distinct_ranks.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig04a_distinct_ranks.pdf")

# ---------------- (b) 最大并列规模 ----------------
fig, a2 = plt.subplots(figsize=(7.6, 5.2))
mx = m267.reindex(METHODS)["max_mult"].values
a2.bar(x, mx, 0.62, color=[CMAP[m] for m in METHODS],
       edgecolor="white", linewidth=0.4)
for xi, v in zip(x, mx):
    a2.text(xi, v * 1.25, str(int(v)), ha="center", fontsize=7.5, color="#333333")
a2.set_yscale("log"); a2.set_ylim(0.85, 400)
a2.axhline(1, color="#888888", lw=1.0, ls="--")
a2.set_xticks(x)
a2.set_xticklabels([lbl(m) for m in METHODS], rotation=45, ha="right", fontsize=8.5)
# ★ 作者 2026-10-14 第四轮指令（2）：纵轴标题改为 "Maximum tie size"
a2.set_ylabel("Maximum tie size")
a2.set_title("(b) Worst-case ties (smaller is better; 1 = no ties)", fontsize=10.5)
a2.grid(alpha=0.3, axis="y", which="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig04b_max_tie.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig04b_max_tie.pdf")

# ---------------- (c) 名次覆盖率 ----------------
TIED = [m for m in METHODS if m != "OURS" and int(m267.loc[m, "max_mult"]) > 1]
fig, a3 = plt.subplots(figsize=(7.2, 5.6))
for m in TIED + ["OURS"]:
    d = rf[(rf.scope == "CN267") & (rf.method == m)].sort_values("rank")
    cum = np.cumsum(d["count"].values)
    a3.step(np.concatenate([[0], cum]), np.concatenate([[0], d["rank"].values]),
            where="post", color=CMAP[m], lw=3.0 if m == "OURS" else 1.8,
            alpha=1.0 if m == "OURS" else 0.9, label=lbl(m),
            zorder=10 if m == "OURS" else 1)
n = 267
a3.plot([0, n], [0, n], color="#CCCCCC", lw=1.1, ls=":", zorder=0)
a3.text(n * 0.58, n * 0.70, "fully distinguishable baseline y = x",
        fontsize=9, color="#777777", rotation=28)
a3.set_xlabel("Cumulative number of airports ranked")
a3.set_ylabel("Cumulative number of ranks consumed")
a3.set_xlim(0, n); a3.set_ylim(0, n)
a3.set_title("(c) Rank coverage: closer to the diagonal means a finer ranking",
             fontsize=10.5)
a3.legend(fontsize=8.5, loc="upper left")
a3.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig04c_rank_coverage.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig04c_rank_coverage.pdf")
print("DONE fig04")
