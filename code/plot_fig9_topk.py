# -*- coding: utf-8 -*-
"""
补充对比实验 B —— 出图（复刻 topsis.pdf 图 9 / §4.6 top-K 平均感染规模）
=====================================================================
产出（results_fig3_fig9/figures/）：
    figF9_topk_beta0.10.png   1×1  ★ 用户指定口径：β=0.10，t=10，K=1..30
    figF9_topk_by_beta.png    1×4  四档 β 对照
    figF9_topk_scope.png      1×3  三个种子切面对照（β=0.10）

字体：Microsoft YaHei；图内标注避开缺字的下标字符。
运行：D:/Python/Python310/python.exe code/plot_fig9_topk.py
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


with open(os.path.join(OUT, "meta_fig9.json"), "r", encoding="utf-8") as f:
    M9 = json.load(f)
METHODS = M9["methods"]
CONF = [tuple(c) for c in M9["configs"]]
T_EVAL = M9["t_eval"]
COL = f"F_t{T_EVAL}"
SCOPE_N = M9["scopes"]

CMAP, _i = {}, 0
for m in METHODS:
    if m == "OURS":
        CMAP[m] = C_OURS
    else:
        CMAP[m] = PAL[_i % len(PAL)]; _i += 1

tk = pd.read_csv(os.path.join(OUT, "topk_infected_by_K.csv"))
sm = pd.read_csv(os.path.join(OUT, "topk_slope_metrics.csv"))
figs = []


def draw(ax, beta, scope, lw_ours=3.0):
    d = tk[(np.isclose(tk.beta, beta)) & (tk.scope == scope)]
    ends = {}
    for m in METHODS:
        dd = d[d.method == m].sort_values("K")
        if not len(dd):
            continue
        ax.plot(dd["K"].values, dd[COL].values, "-", color=CMAP[m],
                lw=lw_ours if m == "OURS" else 1.4, marker="o",
                ms=4.6 if m == "OURS" else 2.2, alpha=1.0 if m == "OURS" else 0.85,
                label=lbl(m), zorder=10 if m == "OURS" else 1)
        ends[m] = float(dd[COL].values[-1])
    return ends


# ================================================================ 图 F9-1
beta0, runs0 = CONF[0]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(19, 6.0))
ends = draw(ax, beta0, "ALL267")
r = pd.Series(ends).rank(ascending=False)
ax.annotate(f"本文方法 第 {int(r['OURS'])}/{len(ends)}",
            xy=(30, ends["OURS"]), xytext=(-95, 30), textcoords="offset points",
            fontsize=10.5, color=C_OURS, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.3))
sub = sm[(np.isclose(sm.beta, beta0)) & (sm.scope == "ALL267")].set_index("method")
txt = (f"t={T_EVAL} 全网感染 {sub.loc['OURS', 'F1']:.0f} ~ {sub.loc['OURS', 'F30']:.0f} 个节点"
       f"（共 {M9['n_supra']} 个层拷贝节点）")
ax.set_xlabel("K（按各方法排序取前 K 个机场作为初始感染源）", fontsize=11)
ax.set_ylabel(f"top-K 节点的平均感染节点数 F(t)  t={T_EVAL}", fontsize=11)
ax.set_title(f"(a) 绝对值：曲线单调下降说明该方法的前 K 名确实更“能传”", fontsize=11.5)
ax.grid(alpha=0.3)
ax.set_xlim(0.5, 30.5)
ax.legend(ncol=2, fontsize=8.8, loc="lower left", framealpha=0.93)

# 相对化：以每个 K 下的最优方法为 100%
d = tk[(np.isclose(tk.beta, beta0)) & (tk.scope == "ALL267")]
piv = d.pivot(index="K", columns="method", values=COL).reindex(columns=METHODS)
rel = piv.div(piv.max(axis=1), axis=0) * 100.0
for m in METHODS:
    if m not in rel:
        continue
    ax2.plot(rel.index.values, rel[m].values, "-", color=CMAP[m],
             lw=3.0 if m == "OURS" else 1.4, marker="o",
             ms=4.6 if m == "OURS" else 2.2, alpha=1.0 if m == "OURS" else 0.85,
             label=lbl(m), zorder=10 if m == "OURS" else 1)
ax2.axhline(100, color="#888888", lw=0.9, ls="--")
ax2.set_xlabel("K", fontsize=11)
ax2.set_ylabel("相对最优方法的比例（%，每个 K 下最优者 = 100）", fontsize=11)
ax2.set_title("(b) 相对值：把 1~2% 的差距放大，看清位次结构", fontsize=11.5)
ax2.grid(alpha=0.3); ax2.set_xlim(0.5, 30.5)
ax2.legend(ncol=2, fontsize=8.8, loc="lower left", framealpha=0.93)

_last = piv.iloc[-1]
fig.suptitle(f"图F9  top-K 节点的平均感染规模（复刻 topsis.pdf 图 9；SIR 单模型，"
             f"β={beta0:.2f}，t={T_EVAL}，runs={runs0}）\n{txt}；共 {len(METHODS)} 个方法，"
             f"K=30 时全体方法的极差仅 "
             f"{(_last.max() - _last.min()) / _last.max() * 100:.1f}%",
             fontsize=12, y=1.05)
fig.tight_layout()
p = os.path.join(FIG, "figF9_topk_beta0.10.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); figs.append(p)
print("[ok] figF9_topk_beta0.10.png", flush=True)

# ================================================================ 图 F9-2
fig, axes = plt.subplots(1, 4, figsize=(23, 5.4), sharex=True)
for ax, (beta, runs) in zip(axes, CONF):
    e = draw(ax, beta, "ALL267", lw_ours=2.6)
    rr = pd.Series(e).rank(ascending=False)
    ax.set_xlabel("K")
    ax.set_title(f"β = {beta:.2f}  (runs={runs})   本文方法第 {int(rr['OURS'])}/{len(e)}",
                 fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.5, 30.5)
axes[0].set_ylabel(f"top-K 平均感染节点数 F(t={T_EVAL})")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=7, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.11),
           frameon=False)
fig.suptitle("图F9B  top-K 平均感染规模随感染概率 β 的变化（中国机场 267，"
             f"t={T_EVAL}；最左为用户指定口径 β=0.10）", fontsize=12.5, y=1.03)
fig.tight_layout()
p = os.path.join(FIG, "figF9_topk_by_beta.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); figs.append(p)
print("[ok] figF9_topk_by_beta.png", flush=True)

# ================================================================ 图 F9-3
SCOPE9 = ["ALL267", "CN_INT", "CN_CARGO"]
LBL9 = {"ALL267": "中国机场全样本", "CN_INT": "国际客运层中国机场",
        "CN_CARGO": "货运层中国机场"}
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.4))
tb = []
for ax, sc in zip(axes, SCOPE9):
    e = draw(ax, beta0, sc, lw_ours=2.8)
    rr = pd.Series(e).rank(ascending=False)
    tb.append((sc, int(rr["OURS"]), len(e), rr.idxmax()))
    ax.set_xlabel("K")
    ax.set_title(f"({chr(97 + SCOPE9.index(sc))}) {LBL9[sc]}   n = {SCOPE_N[sc]}   "
                 f"本文方法第 {int(rr['OURS'])}/{len(e)}", fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.5, min(30, SCOPE_N[sc]) + 0.5)
axes[0].set_ylabel(f"top-K 平均感染节点数 F(t={T_EVAL})")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=7, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.11),
           frameon=False)
fig.suptitle(f"图F9S  top-K 平均感染规模的切面稳健性（β={beta0:.2f}，t={T_EVAL}，"
             f"runs={runs0}）", fontsize=12.5, y=1.03)
fig.tight_layout()
p = os.path.join(FIG, "figF9_topk_scope.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); figs.append(p)
print("[ok] figF9_topk_scope.png", flush=True)

# ================================================================ 控制台摘要
pd.set_option("display.width", 220)
print("\n--- 单调性（Kendall τ(F(K), K)，-1 = 严格单调下降；n_up = 回升次数）---")
for beta, runs in CONF:
    d = sm[(np.isclose(sm.beta, beta)) & (sm.scope == "ALL267")].set_index("method")
    print(f"\nβ={beta:.2f} (runs={runs})  F(t={T_EVAL})")
    print(d[["F1", "F10", "F30", "total_drop", "rel_drop", "kendall_K", "n_up"]]
          .reindex(METHODS).round(3).to_string())
print("\n切面位次：", tb)
print("DONE")
