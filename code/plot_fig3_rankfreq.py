# -*- coding: utf-8 -*-
"""
补充对比实验 A —— 出图（复刻 topsis.pdf 图 3 / §4.4 可区分性）
=====================================================================
产出（results_fig3_fig9/figures/）：
    figF3_rankfreq.png        1×3  名次 1..10 的节点数（复刻 Fig.3 形式，log y，带数值标注）
    figF3_rankfreq_full.png   1×3  完整名次范围（step 曲线，log-log；仅画有并列的方法，
                                   其余 8 个方法合并为一条"恒为 1"的灰线）
    figF3_granularity.png     1×3  (a) 可区分名次数 (b) 最大并列规模 (c) 名次覆盖率

字体：Microsoft YaHei；图内标注避开缺字的下标字符。
运行：D:/Python/Python310/python.exe code/plot_fig3_rankfreq.py
"""
import os
import json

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
PAL = ["#2E86AB", "#27AE60", "#8E44AD", "#E67E22", "#16A085", "#7F8C8D",
       "#2980B9", "#D35400", "#9B59B6", "#1ABC9C", "#34495E", "#95A5A6"]


def lbl(m):
    return "本文方法 OURS" if m == "OURS" else m


with open(os.path.join(OUT, "meta_fig3.json"), "r", encoding="utf-8") as f:
    M3 = json.load(f)
METHODS = M3["methods"]
SCOPE_LAB = {k: v["label"] for k, v in M3["scopes"].items()}
SCOPE_ORDER = ["CN267", "CN_INT", "CN_CARGO"]

CMAP, _i = {}, 0
for m in METHODS:
    if m == "OURS":
        CMAP[m] = C_OURS
    else:
        CMAP[m] = PAL[_i % len(PAL)]; _i += 1

rf = pd.read_csv(os.path.join(OUT, "rankfreq_by_scope.csv"))
mt = pd.read_csv(os.path.join(OUT, "finegrained_metrics.csv"))

m267 = mt[mt.scope == "CN267"].set_index("method")
# 有并列（n_distinct < n）的方法 → 单列展示；其余方法完全无并列
TIED = [m for m in METHODS if m267.loc[m, "n_distinct"] < m267.loc[m, "n_nodes"]]
FLAT = [m for m in METHODS if m not in TIED]
print("[info] 有并列的方法:", TIED)
print("[info] 完全无并列的方法:", FLAT)

# ================================================================ 图 F3-1
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), sharey=True)
for ax, sc in zip(axes, SCOPE_ORDER):
    d = rf[(rf.scope == sc) & (rf["rank"] <= 10)]
    piv = (d.pivot(index="rank", columns="method", values="count")
           .reindex(columns=METHODS).reindex(range(1, 11)).fillna(0))
    x = np.arange(1, 11)
    w = 0.8 / len(METHODS)
    for j, m in enumerate(METHODS):
        v = piv[m].values
        ax.bar(x - 0.4 + w * (j + 0.5), v, w * 0.95, color=CMAP[m],
               label=lbl(m), edgecolor="white", linewidth=0.3)
        for xi, vi in zip(x, v):
            if vi > 1.5:
                ax.text(xi - 0.4 + w * (j + 0.5), vi * 1.12, str(int(vi)),
                        ha="center", fontsize=6.2, color="#333333", rotation=90)
    ax.axhline(1.0, color="#888888", lw=1.0, ls="--")
    ax.set_yscale("log"); ax.set_ylim(0.85, 60)
    ax.set_xticks(x)
    ax.set_xlabel("名次 rank（按中心性值降序，取值相同者同名次）")
    ax.set_title(f"({chr(97 + SCOPE_ORDER.index(sc))}) {SCOPE_LAB[sc]}   "
                 f"n = {M3['scopes'][sc]['n']}", fontsize=11)
    ax.grid(alpha=0.3, axis="y", which="both")
axes[0].set_ylabel("该名次上的节点数（出现频率）")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=7, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.075),
           frameon=False)
fig.suptitle("图F3  不同中心性度量下各名次的出现频率（复刻 topsis.pdf 图 3 形式；"
             "虚线 y=1 = 每个名次只对应 1 个机场，即完全可区分）", fontsize=12, y=1.03)
_t10 = [m for m in METHODS
        if (rf[(rf.scope == "CN267") & (rf["rank"] <= 10) & (rf.method == m)]["count"] > 1).any()]
_flat10 = [m for m in METHODS if m not in _t10]
fig.text(0.5, -0.145,
         f"注：在名次 1–10 的窗口内，只有 {', '.join(_t10)} 出现并列；其余 {len(_flat10)} 个方法"
         f"（含本文方法）每个名次均只对应 1 个机场，条形高度恒为 1（与虚线重合）。",
         ha="center", fontsize=9, color="#444444")
fig.tight_layout()
p = os.path.join(FIG, "figF3_rankfreq.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
print("[ok] figF3_rankfreq.png", flush=True)

# ================================================================ 图 F3-2
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
for ax, sc in zip(axes, SCOPE_ORDER):
    n = M3["scopes"][sc]["n"]
    for m in TIED:
        d = rf[(rf.scope == sc) & (rf.method == m)].sort_values("rank")
        if not len(d):
            continue
        ax.step(d["rank"].values, d["count"].values, where="post", color=CMAP[m],
                lw=1.6, label=lbl(m))
    # 完全无并列的方法 → 合并为一条 y=1 的灰线
    dd = rf[(rf.scope == sc) & (rf.method == FLAT[0])].sort_values("rank")
    ax.plot([1, n], [1, 1], color="#AAAAAA", lw=2.2,
            label=f"其余 {len(FLAT)} 个方法（含本文方法）：恒为 1")
    ax.plot([1, n], [1, n], color="#DDDDDD", lw=1.0, ls=":", zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(0.85, 400)
    ax.set_xlabel("名次 rank（对数轴）")
    ax.set_title(f"({chr(97 + SCOPE_ORDER.index(sc))}) {SCOPE_LAB[sc]}   "
                 f"n = {n}；点线为 y=x 基准", fontsize=11)
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("该名次上的节点数（对数轴）")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.09),
           frameon=False)
_tie_txt = " / ".join(TIED) if TIED else "无"
fig.suptitle(f"图F3S  名次—频率完整分布：只有 {_tie_txt} 出现并列，"
             f"其余 {len(FLAT)} 个方法在全部名次上均可唯一区分", fontsize=12, y=1.03)
fig.tight_layout()
p = os.path.join(FIG, "figF3_rankfreq_full.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
print("[ok] figF3_rankfreq_full.png", flush=True)

# ================================================================ 图 F3-3
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(20, 5.4))
x = np.arange(len(METHODS))
w = 0.26
for i, sc in enumerate(SCOPE_ORDER):
    d = mt[mt.scope == sc].set_index("method").reindex(METHODS)
    a1.bar(x + (i - 1) * w, d["n_distinct"].values, w * 0.92,
           color=["#2E86AB", "#27AE60", "#E67E22"][i], label=SCOPE_LAB[sc],
           edgecolor="white", linewidth=0.4)
for xi, m in zip(x, METHODS):
    v = int(m267.loc[m, "n_distinct"])
    a1.text(xi, v + 7, str(v), ha="center", fontsize=7, color="#333333")
a1.axhline(267, color=C_OURS, lw=1.0, ls="--")
a1.text(0.02, 0.72, "267 = 中国机场全部唯一区分", transform=a1.transAxes, ha="left",
        fontsize=8.5, color=C_OURS)
a1.set_xticks(x); a1.set_xticklabels([lbl(m) for m in METHODS], rotation=45,
                                     ha="right", fontsize=8.5)
a1.set_ylabel("可区分名次数（不同取值个数）")
a1.set_ylim(0, 372)
a1.set_title("(a) 排序细粒度：可区分名次数（越大越细）", fontsize=11)
a1.legend(fontsize=7.5, loc="upper center", ncol=3, framealpha=1.0)
a1.grid(alpha=0.3, axis="y")

mx = m267.reindex(METHODS)["max_mult"].values
a2.bar(x, mx, 0.62, color=[CMAP[m] for m in METHODS], edgecolor="white", linewidth=0.4)
for xi, v in zip(x, mx):
    a2.text(xi, v * 1.25, str(int(v)), ha="center", fontsize=7.5, color="#333333")
a2.set_yscale("log"); a2.set_ylim(0.85, 400)
a2.axhline(1, color="#888888", lw=1.0, ls="--")
a2.set_xticks(x); a2.set_xticklabels([lbl(m) for m in METHODS], rotation=45,
                                     ha="right", fontsize=8.5)
a2.set_ylabel("最大并列规模（共享同一名次的最多节点数，对数轴）")
a2.set_title("(b) 最坏并列情况（越小越好，1 = 无并列）", fontsize=11)
a2.grid(alpha=0.3, axis="y", which="both")

for m in TIED + ["OURS"]:
    d = rf[(rf.scope == "CN267") & (rf.method == m)].sort_values("rank")
    cum = np.cumsum(d["count"].values)
    a3.step(np.concatenate([[0], cum]), np.concatenate([[0], d["rank"].values]),
            where="post", color=CMAP[m], lw=3.0 if m == "OURS" else 1.8,
            alpha=1.0 if m == "OURS" else 0.9, label=lbl(m),
            zorder=10 if m == "OURS" else 1)
n = 267
a3.plot([0, n], [0, n], color="#CCCCCC", lw=1.1, ls=":", zorder=0)
a3.text(n * 0.58, n * 0.70, "完全可区分基准 y = x", fontsize=9, color="#777777",
        rotation=28)
a3.set_xlabel("累计排列的机场数")
a3.set_ylabel("累计消耗的名次数")
a3.set_xlim(0, n); a3.set_ylim(0, n)
a3.set_title("(c) 名次覆盖率：越贴近对角线，排序越细", fontsize=11)
a3.legend(fontsize=8.5, loc="upper left"); a3.grid(alpha=0.3)
fig.suptitle("图F3G  排序细粒度汇总（中国机场 267；仅列出出现并列的方法与本文方法）",
             fontsize=12.5, y=1.03)
fig.tight_layout()
p = os.path.join(FIG, "figF3_granularity.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
print("[ok] figF3_granularity.png", flush=True)
print("DONE")
