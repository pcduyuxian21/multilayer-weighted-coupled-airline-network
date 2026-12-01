# -*- coding: utf-8 -*-
"""
补充对比实验 A —— 严格按 topsis.pdf 图 3 形式出图
=====================================================================
原文 Fig.3 形式（已从 PDF 第 7 页核实）：
    2 x 2 面板；**双对数坐标**；横轴 = Rank，纵轴 = Frequency（该名次上的
    节点数）；**散点图**（每个方法一套标记）；图例置于左上角；
    y = 1 的那条水平带表示"该名次只对应 1 个机场"，即完全可区分。

口径（与 run_fig3_rankfreq.py 完全一致，不改任何参数）：
    名次用**密集名次 dense rank**：第 r 名 = 第 r 大的**不同取值**，
    该名次上的节点数 = 该取值的重数。依据是原文表 3 中 rank1=109、
    rank2=313 且名次连续不跳号。

切面（本文方法仅对中国机场有取值，故不能用 551 全样本）：
    CN267  中国机场全样本（n = 267）
    CN_INT 国际客运层中国机场（n = 83）
    CN_CARGO 货运层中国机场（n = 80）

只读既有数据 rankfreq_by_scope.csv；不做新计算；不改论文与既有结果目录。
产出到 results_fig3_fig9/figures/。

运行：D:/Python/Python310/python.exe code/plot_fig3_paperstyle.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "results_fig3_fig9")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

C_OURS = "#C0392B"

# 方法 -> (颜色, 标记)。本文方法用醒目的红色星形。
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
LB = {"CN267": "中国机场全样本", "CN_INT": "国际客运层中国机场",
      "CN_CARGO": "货运层中国机场"}
SCOPE9 = ["CN267", "CN_INT", "CN_CARGO"]

rf = pd.read_csv(os.path.join(OUT, "rankfreq_by_scope.csv"))
METHODS = [m for m in STYLE if m in set(rf.method)]
LOG = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)

# 各方法在 CN267 切面上的最大并列规模（用于图题）
_mx267 = {m: int(rf[(rf.scope == "CN267") & (rf.method == m)]["count"].max())
          for m in METHODS}
_tie = sorted([m for m in METHODS if _mx267[m] > 1], key=lambda m: -_mx267[m])
_tie_txt = " / ".join(_tie) if _tie else "无"
_tie_lo = min((_mx267[m] for m in _tie), default=1)
_tie_hi = max((_mx267[m] for m in _tie), default=1)


# ================================================================ 图 F3-PS
fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.8))
MS = {"OURS": 9.0}
for ax, sc in zip(axes.ravel()[:3], SCOPE9):
    d = rf[rf.scope == sc]
    n = int(d["rank"].max())
    for m in METHODS:
        dd = d[d.method == m]
        if not len(dd):
            continue
        c, mk = STYLE[m]
        ax.scatter(dd["rank"], dd["count"], s=MS.get(m, 15),
                   marker=mk, c=c,
                   edgecolors="white" if m == "OURS" else "none",
                   linewidths=0.5 if m == "OURS" else 0.0,
                   alpha=1.0 if m == "OURS" else 0.72,
                   label="本文方法" if m == "OURS" else m,
                   zorder=10 if m == "OURS" else 2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("名次 Rank（密集名次，双对数轴）", fontsize=10)
    ax.set_ylabel("频次 Frequency（该名次上的机场数）", fontsize=10)
    ax.axhline(1, color="#444444", lw=0.8, ls="--", zorder=1)
    ax.grid(alpha=0.25, which="both")
    ax.set_xlim(0.8, max(n, 2) * 1.3)
    ax.set_ylim(0.7, 300)
    ax.legend(ncol=2, fontsize=7.2, loc="upper right", framealpha=0.9,
              borderpad=0.4, labelspacing=0.3, columnspacing=0.9,
              markerscale=1.5)
    mx = int(d["count"].max())
    nz = int((d["count"] > 1).sum())
    ax.set_title(f"({chr(97 + SCOPE9.index(sc))}) {LB[sc]}（n = {n}）    "
                 f"最大频次 {mx}，存在并列的名次 {nz} 个", fontsize=10.5)

# (d) 并列结构放大：只画有并列的方法 + 本文方法对照（中国机场全样本）
ax = axes.ravel()[3]
d = rf[rf.scope == "CN267"]
n = int(d["rank"].max())
TIE = [m for m in METHODS
       if int(d[d.method == m]["count"].max()) > 1 and m != "OURS"]
DRAW = ["OURS"] + TIE
for m in DRAW:
    dd = d[d.method == m].sort_values("rank")
    c, mk = STYLE[m]
    ax.plot(dd["rank"], dd["count"], ls="none", marker=mk,
            ms=9.0 if m == "OURS" else 6.5,
            c=c, markeredgecolor="white", markeredgewidth=0.5,
            alpha=1.0 if m == "OURS" else 0.85,
            label="本文方法（全程无并列）" if m == "OURS" else f"{m}（最大 {int(dd['count'].max())}）")
ax.set_yscale("log")
ax.set_xlabel("名次 Rank（线性轴，铺满 1 – 267）", fontsize=10)
ax.set_ylabel("频次 Frequency（对数轴）", fontsize=10)
ax.axhline(1, color="#444444", lw=0.8, ls="--")
ax.grid(alpha=0.25, which="both")
ax.set_xlim(0, n + 2)
ax.set_ylim(0.7, 300)
ax.legend(ncol=2, fontsize=8.0, loc="upper center", framealpha=0.9)
ax.set_title("(d) 放大：本文方法全程频次 = 1；并列全部集中在其他方法上",
             fontsize=10.5)

fig.suptitle("图F3-PS  不同中心性度量下各名次的出现频率（严格复刻 topsis.pdf 图 3 形式；"
             "双对数散点）\n"
             "虚线 y = 1 表示该名次只对应 1 个机场（即完全可区分）；"
             f"本文方法在全部 {len(SCOPE9)} 个切面均为 1，"
             f"与之并列最多的方法（{_tie_txt}）出现频次 {_tie_lo} – {_tie_hi}",
             fontsize=11.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.955])
p = os.path.join(FIG, "figF3PS_2x2.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
P("[ok] figF3PS_2x2.png")

# ================================================================ 文本摘要
P()
P("=" * 90)
P("各切面并列结构（密集名次；频次 > 1 即发生并列）")
for sc in SCOPE9:
    d = rf[rf.scope == sc]
    P(f"\n  --- {sc}  {LB[sc]} (n = {int(d['rank'].max())}) ---")
    for m in METHODS:
        dd = d[d.method == m]
        if not len(dd):
            continue
        mx = int(dd["count"].max())
        nz = int((dd["count"] > 1).sum())
        r_at = dd.loc[dd["count"].idxmax(), "rank"]
        flag = "  <-- 全唯一区分" if mx == 1 else ""
        P(f"    {m:9s} 可区分名次 {len(dd):4d}  最大频次 {mx:4d}"
          f"（@rank {int(r_at)}）  有并列的名次 {nz:3d}{flag}")

with open(os.path.join(OUT, "fig3_paperstyle_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))
P("\nDONE")
