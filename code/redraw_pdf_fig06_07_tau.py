# -*- coding: utf-8 -*-
"""重绘论文图 6（τ 随 β 变化，11 方法同图）与图 7（β = 0.10 单组条形图）· 英文 PDF。

数据与口径同 plot_sir_uniform.py（只读 results_sir_uniform/ 的
tau_by_beta.csv、diagnostics_by_beta.csv、meta_uniform.json，不做新仿真）。

产出：figures/pdf/fig06_tau_vs_beta.pdf / fig07_tau_beta0.10.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig06_07_tau.py
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import (use_fontsize, configure, ticks, C_METHOD,
                             METHOD_ORDER, method_label)
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（3）：图 6 纵轴 0.30–0.70、间隔 0.05；图例固定在主图内部
#   上方居中；每个方法的颜色与图 8 完全一致（跨图同一方法一色），图例顺序统一为
#   Proposed、DC、BC、CC、EC、PR、WKS、EDCC、DCC、PC、FTOPSIS。
configure("fig06_tau_vs_beta.pdf", ylim=(0.30, 0.70),
          yticks=ticks(0.30, 0.70, 0.05),
          legend=dict(loc="upper center", ncols=6, frameon=True,
                      framealpha=0.92))
# 指令（4）：图 7 纵轴 0–0.8、间隔 0.1（无图例，其余不变）
configure("fig07_tau_beta0.10.pdf", ylim=(0.0, 0.8), yticks=ticks(0.0, 0.8, 0.1))
DAT = os.path.join(BASE, "data", "results_sir_uniform")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

C_OURS = "#C0392B"
C_BASE = "#2E86AB"

tau = pd.read_csv(os.path.join(DAT, "tau_by_beta.csv"), index_col=0)
diag = pd.read_csv(os.path.join(DAT, "diagnostics_by_beta.csv"))
META = json.load(open(os.path.join(DAT, "meta_uniform.json"), encoding="utf-8"))
METHODS = list(tau.index)
NM = len(METHODS)

diag_main = diag[diag.group == "main"].sort_values("beta").reset_index(drop=True)
BETAS = list(diag_main["beta"].values)


def col(b):
    return "b%g" % b


def lbl(m):
    return method_label(m)


# 统一的图例顺序（artist 建立顺序即为图例顺序；paper_fig_style 会原样保留）
PLOT_ORDER = ["OURS"] + [m for m in METHOD_ORDER if m != "OURS"]

# ---------------- 图 6：τ–β 汇总 ----------------
xs = np.arange(len(BETAS))
fig, ax = plt.subplots(figsize=(11.2, 6.2))
for m in PLOT_ORDER:
    ys = np.array([tau.loc[m, col(b)] for b in BETAS], dtype=float)
    if m == "OURS":
        ax.plot(xs, ys, "-o", color=C_METHOD[m], lw=3.4, ms=9, zorder=10,
                label=lbl(m), markeredgecolor="white", markeredgewidth=1.2)
    else:
        ax.plot(xs, ys, "-o", color=C_METHOD[m],
                lw=1.4, alpha=0.95, ms=4.2, label=lbl(m))
for xi, b in zip(xs, BETAS):
    r = int(tau[col(b)].rank(ascending=False)["OURS"])
    ax.annotate(str(r), (xi, tau.loc["OURS", col(b)]),
                textcoords="offset points", xytext=(0, 11), ha="center",
                fontsize=9.5, color=C_OURS if r > 1 else "#1E7A46",
                fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels(["%.2f" % b for b in BETAS], fontsize=10)
ax.set_xlim(-0.6, len(BETAS) - 0.4)
allv = tau.loc[PLOT_ORDER, [col(b) for b in BETAS]].values.astype(float)
ax.set_ylim(0.30, 0.70)
ax.set_xlabel("Infection probability $\\beta$ (uniform over all nodes)", fontsize=11)
ax.set_ylabel("Kendall $\\tau$ (method ranking vs true SIR spreading ability)",
              fontsize=11)
ax.set_title("Ranking accuracy $\\tau$ versus infection probability $\\beta$ "
             "(%d methods); red numbers mark the rank of the proposed method"
             % NM, fontsize=11)
ax.grid(alpha=0.3)
ax.legend(ncol=6, fontsize=8.6, loc="upper center", columnspacing=1.1,
          handlelength=1.9, frameon=True, framealpha=0.92)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig06_tau_vs_beta.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig06_tau_vs_beta.pdf")

# ---------------- 图 7：β = 0.10 单组条形图 ----------------
b = 0.10
tv = tau[col(b)]
o = list(tv.sort_values(ascending=False).index)
rw = diag_main[np.isclose(diag_main.beta, b)].iloc[0]
r = int(tv.rank(ascending=False)["OURS"])

fig, ax = plt.subplots(figsize=(9.2, 4.9))
ax.bar(range(len(o)), [tv[m] for m in o],
       color=[C_OURS if m == "OURS" else C_BASE for m in o],
       edgecolor="white", linewidth=0.6)
ax.axhline(0, color="#555555", lw=0.7)
ax.set_xticks(range(len(o)))
ax.set_xticklabels([lbl(m) for m in o], rotation=45, ha="right", fontsize=9)
ys = tv.values
lo, hi = min(0.0, ys.min()), max(0.05, ys.max())
pad = 0.12 * (hi - lo)
ax.set_ylim(lo - pad, hi + 1.6 * pad)
for i, m in enumerate(o):
    v = tv[m]
    ax.text(i, v + (0.03 * (hi - lo) if v >= 0 else -0.055 * (hi - lo)),
            "%.2f" % v, ha="center", va="bottom" if v >= 0 else "top",
            fontsize=7.4, color="#333333")
ax.set_ylabel("Kendall $\\tau$")
ax.set_title("$\\beta$ = %.2f; attack rate %.1f%%; $R_0$ = %.1f; "
             "proposed method ranks %d/%d"
             % (b, rw.mean_sigma * 100, rw.r0_gamma_weighted, r, NM), fontsize=10.5)
ax.grid(alpha=0.28, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig07_tau_beta0.10.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig07_tau_beta0.10.pdf")
print("DONE fig06/07")
