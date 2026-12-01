# -*- coding: utf-8 -*-
"""重绘论文图 3（各方法名次—频率分布，复刻文献 [50] 图 3 形式）· 英文 PDF，4 面板拆分。

数据与口径同 plot_fig3_paperstyle.py（只读 rankfreq_by_scope.csv，不做新计算）：
  (a)(b)(c) 三个切面双对数散点；(d) CN267 切面并列结构放大（线性名次轴 + 对数频次轴）。

产出：figures/pdf/fig03a_rankfreq_cn267.pdf / fig03b_rankfreq_cn_int.pdf /
      fig03c_rankfreq_cn_cargo.pdf / fig03d_tie_zoom.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig03_rankfreq.py
"""
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import use_fontsize, configure, ticks
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（1）：纵轴 0–300（对数，下界取到 1 以下以便画出 y=1 基准线）、
#   图例固定在主图内部右上角。四个面板口径一致。
Y_TICKS = [1, 10, 100, 300]
Y_TICKLAB = ["1", "10", "100", "300"]
LEG_UPPER_RIGHT = dict(loc="upper right", ncols=2, framealpha=0.9)
for _f in ["fig03a_rankfreq_cn267.pdf", "fig03b_rankfreq_cn_int.pdf",
           "fig03c_rankfreq_cn_cargo.pdf", "fig03d_tie_zoom.pdf"]:
    configure(_f, ylim=(0.7, 300), yticks=Y_TICKS, yticklabels=Y_TICKLAB,
              legend=LEG_UPPER_RIGHT)
DAT = os.path.join(BASE, "data", "results_fig3_fig9")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

C_OURS = "#C0392B"
STYLE = {
    "OURS":    (C_OURS,    "*"),
    "DC":      ("#1F6F3F", "s"),
    "BC":      ("#E67E22", "o"),
    "CC":      ("#8E44AD", "^"),
    "EC":      ("#16A085", "v"),
    "PR":      ("#2980B9", "D"),
    "WKS":     ("#F1C40F", "P"),
    "EDCC":    ("#5D4037", "X"),
    "FTOPSIS": ("#7F8C8D", "<"),
    "PC":      ("#9B59B6", "p"),
    "DCC":     ("#D35400", "h"),
}

rf = pd.read_csv(os.path.join(DAT, "rankfreq_by_scope.csv"))
METHODS = [m for m in STYLE if m in set(rf.method)]

LB = {"CN267": "All Chinese airports",
      "CN_INT": "Chinese airports in the international passenger layer",
      "CN_CARGO": "Chinese airports in the cargo layer"}
FN = {"CN267": "fig03a_rankfreq_cn267.pdf",
      "CN_INT": "fig03b_rankfreq_cn_int.pdf",
      "CN_CARGO": "fig03c_rankfreq_cn_cargo.pdf"}
LETTER = {"CN267": "a", "CN_INT": "b", "CN_CARGO": "c"}


def lbl(m):
    return "Proposed" if m == "OURS" else m


# ---------------- (a)(b)(c) 三个切面：双对数名次的频率散点 ----------------
for sc in ["CN267", "CN_INT", "CN_CARGO"]:
    d = rf[rf.scope == sc]
    n = int(d["rank"].max())
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for m in METHODS:
        dd = d[d.method == m]
        if not len(dd):
            continue
        c, mk = STYLE[m]
        ax.scatter(dd["rank"], dd["count"], s=58 if m == "OURS" else 16,
                   marker=mk, c=c,
                   edgecolors="white" if m == "OURS" else "none",
                   linewidths=0.5 if m == "OURS" else 0.0,
                   alpha=1.0 if m == "OURS" else 0.72,
                   label=lbl(m), zorder=10 if m == "OURS" else 2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Rank (dense rank, log–log axes)")
    ax.set_ylabel("Frequency (number of airports at the rank)")
    ax.axhline(1, color="#444444", lw=0.8, ls="--", zorder=1)
    ax.grid(alpha=0.25, which="both")
    ax.set_xlim(0.8, max(n, 2) * 1.3)
    ax.set_ylim(0.7, 300)
    ax.legend(ncol=2, fontsize=7.6, loc="upper right", framealpha=0.9,
              borderpad=0.4, labelspacing=0.3, columnspacing=0.9,
              markerscale=1.5)
    mx = int(d["count"].max())
    nz = int((d["count"] > 1).sum())
    ax.set_title("(%s) %s (n = %d); max frequency %d, %d tied ranks"
                 % (LETTER[sc], LB[sc], n, mx, nz), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, FN[sc]), bbox_inches="tight")
    plt.close(fig)
    print("[ok]", FN[sc])

# ---------------- (d) 并列结构放大（CN267，线性名次轴） ----------------
d = rf[rf.scope == "CN267"]
n = int(d["rank"].max())
TIE = [m for m in METHODS
       if int(d[d.method == m]["count"].max()) > 1 and m != "OURS"]
fig, ax = plt.subplots(figsize=(7.2, 5.4))
for m in ["OURS"] + TIE:
    dd = d[d.method == m].sort_values("rank")
    c, mk = STYLE[m]
    ax.plot(dd["rank"], dd["count"], ls="none", marker=mk,
            ms=9.0 if m == "OURS" else 6.5,
            c=c, markeredgecolor="white", markeredgewidth=0.5,
            alpha=1.0 if m == "OURS" else 0.85,
            label=("Proposed (frequency = 1 throughout)" if m == "OURS"
                   else "%s (max %d)" % (m, int(dd["count"].max()))))
ax.set_yscale("log")
ax.set_xlabel("Rank (linear axis, spanning 1–%d)" % n)
ax.set_ylabel("Frequency (log axis)")
ax.axhline(1, color="#444444", lw=0.8, ls="--")
ax.grid(alpha=0.25, which="both")
ax.set_xlim(0, n + 2)
ax.set_ylim(0.7, 300)
ax.legend(ncol=2, fontsize=7.8, loc="upper center", framealpha=0.9)
ax.set_title("(d) Zoom-in: the proposed method shows no ties; "
             "all ties occur in the baselines", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig03d_tie_zoom.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig03d_tie_zoom.pdf")
print("DONE fig03")
