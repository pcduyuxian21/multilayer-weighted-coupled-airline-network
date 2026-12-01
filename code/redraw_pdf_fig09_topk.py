# -*- coding: utf-8 -*-
"""重绘论文图 9（top-K 节点平均感染规模，复刻文献 [50] 图 9 形式）· 英文 PDF，4 面板拆分。

数据与口径同 plot_fig9_paperstyle.py（只读 results_fig3_fig9/curves_beta0.10.csv
与 results_real/scores_real_unified.csv；切面成员由 load_real_data 现取）：
  (a)(b)(c) 三个切面 F_m(K) 曲线；(d) 三切面对照（本文方法实线 vs 该切面最优基线虚线，
  最优基线按 K=30 取值判定）。

产出：figures/pdf/fig09a_topk_all267.pdf / fig09b_topk_cn_int.pdf /
      fig09c_topk_cn_cargo.pdf / fig09d_scope_compare.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig09_topk.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import load_real_data
from paper_fig_style import use_fontsize, configure, ticks, C_METHOD, method_label
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（6）：四个面板纵轴统一 500–650、间隔 20；
#   每个方法的颜色与图 8 完全一致；图例固定在主图内部左下角。
YLEG9 = dict(loc="lower left", ncols=2, frameon=True, framealpha=0.93)
for _f in ["fig09a_topk_all267.pdf", "fig09b_topk_cn_int.pdf",
           "fig09c_topk_cn_cargo.pdf", "fig09d_scope_compare.pdf"]:
    configure(_f, ylim=(500, 650), yticks=ticks(500, 650, 20), legend=YLEG9)

RES = os.path.join(BASE, "data", "results_real")
DAT = os.path.join(BASE, "data", "results_fig3_fig9")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

T_EVAL = 10
C_OURS = C_METHOD["OURS"]

M9 = json.load(open(os.path.join(DAT, "meta_fig9.json"), encoding="utf-8"))
METHODS = M9["methods"]
CONF = [tuple(c) for c in M9["configs"]]
N = M9["n_supra"]
SCOPE_N = M9["scopes"]
beta0, runs0 = CONF[0]

scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
_ap, _ = load_real_data()
china_nodes = _ap[_ap.is_china == 1].index.tolist()
_sub = _ap.loc[china_nodes]
SCOPE_NODES = {
    "ALL267": china_nodes,
    "CN_INT": _sub.index[_sub.in_int == 1].tolist(),
    "CN_CARGO": _sub.index[_sub.in_cargo == 1].tolist(),
}
for sc in SCOPE_N:
    assert len(SCOPE_NODES[sc]) == SCOPE_N[sc]

CMAP = {m: C_METHOD[m] for m in METHODS}     # 与图 8/图 10 同一方法一色


def lbl(m):
    return method_label(m)


def load_F(beta):
    cf = os.path.join(DAT, "curves_beta%.2f.csv" % beta)
    cdf = pd.read_csv(cf, index_col=0)
    cdf.columns = ["t%d" % t for t in range(cdf.shape[1])]
    return {c: float(v) * N for c, v in cdf["t%d" % T_EVAL].items()}


def curve_for(scope_nodes, m, F10):
    v = scores.loc[scope_nodes, m].values.astype(float)
    ok = np.isfinite(v)
    nd = [c for c, o in zip(scope_nodes, ok) if o]
    v = v[ok]
    f = np.asarray([F10[c] for c in nd], float)
    order = np.argsort(-v, kind="mergesort")
    fs = f[order]
    K = np.arange(1, len(fs) + 1)
    return K, np.cumsum(fs) / K


F10 = load_F(beta0)
SHORT = {"ALL267": "all", "CN_INT": "international", "CN_CARGO": "cargo"}
FN9 = {"ALL267": "fig09a_topk_all267.pdf",
       "CN_INT": "fig09b_topk_cn_int.pdf",
       "CN_CARGO": "fig09c_topk_cn_cargo.pdf"}
SCOPE9 = ["ALL267", "CN_INT", "CN_CARGO"]

# ---------------- (a)(b)(c) 三切面 ----------------
# ★ 作者 2026-10-14 第四轮指令（4）：删除每个面板最上方的题目；
#   并且四张图必须**大小完全一致** —— 因此不再用 bbox_inches="tight"（它会按各图
#   内容多少裁出不同尺寸的页面），改为直接按统一画布尺寸 (7.4 × 5.6 in) 整页输出。
FIGSIZE9 = (7.4, 5.6)
for sc in SCOPE9:
    nd = SCOPE_NODES[sc]
    cur = {}
    fig, ax = plt.subplots(figsize=FIGSIZE9)
    for m in METHODS:
        K, Fk = curve_for(nd, m, F10)
        ax.plot(K, Fk, "-", color=CMAP[m], lw=2.9 if m == "OURS" else 1.25,
                alpha=1.0 if m == "OURS" else 0.85, label=lbl(m),
                zorder=10 if m == "OURS" else 1)
        cur[m] = Fk

    ax.set_xlabel("Rank")
    ax.set_ylabel("$\\langle F(t)\\rangle$")
    ax.grid(alpha=0.28)
    ax.set_xlim(1, len(nd))
    ax.legend(ncol=2, fontsize=7.4, loc="lower left", framealpha=0.93,
              borderpad=0.4, labelspacing=0.32, columnspacing=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, FN9[sc]))
    plt.close(fig)
    print("[ok]", FN9[sc])

# ---------------- (d) 三切面对照 ----------------
fig, ax = plt.subplots(figsize=FIGSIZE9)
K_REF = 30
for sc in SCOPE9:
    nd = SCOPE_NODES[sc]
    v30 = {}
    for m in METHODS:
        _, Fk = curve_for(nd, m, F10)
        v30[m] = float(Fk[min(K_REF, len(Fk)) - 1])
    best = pd.Series(v30).drop("OURS").idxmax()
    # 实线 = 本文方法（统一高亮红），虚线 = 该切面最优基线（用该基线的固定色）
    for m, ls, lwid, tag in [("OURS", "-", 3.0, "Proposed"), (best, "--", 1.7, best)]:
        K, Fk = curve_for(nd, m, F10)
        ax.plot(K, Fk, ls, color=CMAP[m], lw=lwid, alpha=0.95,
                label="%s – %s" % (tag, SHORT[sc]))
ax.set_xlabel("Rank")
ax.set_ylabel("$\\langle F(t)\\rangle$")
ax.grid(alpha=0.28)
ax.set_xlim(1, max(SCOPE_N[sc] for sc in SCOPE9))
ax.legend(ncol=2, fontsize=7.8, loc="lower left", framealpha=0.93)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig09d_scope_compare.pdf"))
plt.close(fig)
print("[ok] fig09d_scope_compare.pdf")
print("DONE fig09")
