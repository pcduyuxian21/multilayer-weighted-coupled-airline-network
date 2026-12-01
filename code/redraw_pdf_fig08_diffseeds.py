# -*- coding: utf-8 -*-
"""重绘论文图 8(a)–(j)（差异种子多源 SIR 传播曲线两两对比）· 英文 PDF，每子图单独成件。

数据与口径同 plot_sir_diffseeds_rand_errbar.py（只读 results_sir_sec542/ 的
band / curves / summary / meta，不做新仿真）：
  均值线 + 每 5 步一根 ±1 SE 误差棒；OURS 实线星标、基线虚线；两曲线间淡色填充。

★ 作者 2026-09-24 指令：图内只标注两个方法的差异种子节点名单，不展示其它信息
  （不写终态 ρ、SE、t50、面积、重合数、β/T、随机种子等）。

产出：figures/pdf/fig08a_diff_ours_vs_dc.pdf ... fig08j_diff_ours_vs_ftopsis.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig08_diffseeds.py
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
from paper_fig_style import use_fontsize, configure, ticks, C_METHOD
use_fontsize(16)                       # ★ 作者 2026-10-14 指令：全图 16 号字

# ★ 作者 2026-10-14 第三轮指令（5）：纵轴 0–0.52、间隔 0.1；图例固定在主图内部右下角；
#   删除图内“两个方法各自差异种子名单”的说明文字框（图例只保留两条曲线的条目）。
YLEG = dict(loc="lower right", ncols=1, frameon=True, framealpha=0.92)
DAT = os.path.join(BASE, "data", "results_sir_sec542")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

BETA = 0.01
T_RUN = 200
TAG = "beta%.2f_T%d" % (BETA, T_RUN)
XSTEP = 50
MKSTEP = 20
ERRSTEP = 5

# 论文图 8 子图字母序（呈现序）
ORDER = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "DCC", "PC", "FTOPSIS"]

C_OURS = "#C0392B"
STYLE = {
    "DC": (C_METHOD["DC"], "s"), "BC": (C_METHOD["BC"], "o"),
    "CC": (C_METHOD["CC"], "^"), "EC": (C_METHOD["EC"], "v"),
    "PR": (C_METHOD["PR"], "D"), "WKS": (C_METHOD["WKS"], "P"),
    "EDCC": (C_METHOD["EDCC"], "X"), "PC": (C_METHOD["PC"], "p"),
    "DCC": (C_METHOD["DCC"], "h"), "FTOPSIS": (C_METHOD["FTOPSIS"], "<"),
}

band = pd.read_csv(os.path.join(DAT, "band_diffseeds_%s.csv" % TAG), index_col=0)
summ = pd.read_csv(os.path.join(DAT, "diffseeds_%s_summary.csv" % TAG)).set_index("baseline")
meta = json.load(open(os.path.join(DAT, "meta_diffseeds_%s.json" % TAG), encoding="utf-8"))
T = band.shape[1] - 1
assert T == T_RUN
tt = np.arange(T + 1, dtype=float)

MEAN = {(b, s): band.loc["%s|%s|mean" % (b, s)].values.astype(float)
        for b in ORDER for s in ("OURS", b)}
SE = {(b, s): band.loc["%s|%s|se" % (b, s)].values.astype(float)
      for b in ORDER for s in ("OURS", b)}
YLIM_TOP = float(min(1.0, max((MEAN[k] + SE[k]).max() for k in MEAN) + 0.04))

# 与 curves 交叉核对（同源一致性）
cur = pd.read_csv(os.path.join(DAT, "curves_diffseeds_%s.csv" % TAG), index_col=0)
for b in ORDER:
    for side in ("OURS", b):
        assert np.allclose(cur.loc["%s|%s" % (b, side)].values.astype(float),
                           MEAN[(b, side)], atol=1e-12), "band 与 curves 不一致"


def seed_list(cell):
    """summary 中的种子名单单元格 → 'ZHCC, ZWWW'；空 → '(none)'"""
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return "(none)"
    return ", ".join(t.strip() for t in s.replace("、", ",").split(",") if t.strip())


for i, b in enumerate(ORDER):
    letter = chr(97 + i)
    r = summ.loc[b]
    cb, mk = STYLE[b]
    yo, yb = MEAN[(b, "OURS")], MEAN[(b, b)]
    eo, eb = SE[(b, "OURS")], SE[(b, b)]
    sel = np.arange(0, T + 1, ERRSTEP)
    if sel[-1] != T:
        sel = np.append(sel, T)

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    ax.fill_between(tt, yo, yb, color=cb, alpha=0.15, zorder=1, linewidth=0)
    ax.errorbar(tt[sel], yo[sel], yerr=eo[sel], fmt="none", ecolor=C_OURS,
                elinewidth=0.85, capsize=2.2, capthick=0.85, alpha=0.9, zorder=7)
    ax.errorbar(tt[sel], yb[sel], yerr=eb[sel], fmt="none", ecolor=cb,
                elinewidth=0.85, capsize=2.2, capthick=0.85, alpha=0.9, zorder=6)
    ax.plot(tt, yo, "-", color=C_OURS, lw=2.8, marker="*", markevery=MKSTEP,
            ms=8.5, markeredgecolor="white", markeredgewidth=0.8, zorder=10,
            label="Proposed (difference seeds)")
    ax.plot(tt, yb, "--", color=cb, lw=1.9, marker=mk, markevery=MKSTEP,
            ms=6.0, markeredgecolor="#333333" if b == "WKS" else "white",
            markeredgewidth=0.7, zorder=9,
            label="%s (difference seeds)" % b)
    ax.set_xlim(-8.0, T + 8.0)
    ax.set_ylim(0.0, YLIM_TOP)
    ax.set_xticks(np.arange(0, T + 1, XSTEP))
    ax.grid(alpha=0.3)
    ax.set_xlabel("Spreading time step $t$", fontsize=10)
    ax.set_ylabel("Cumulative infected fraction $\\rho(t)$", fontsize=10)
    ax.legend(loc="lower right", fontsize=8.6,
              frameon=True, framealpha=0.92, borderpad=0.35)

    # ★ 作者 2026-09-24 指令：图内只标注两个方法的差异种子节点名单，不展示其它信息
    #   （不写终态 ρ、SE、t50、面积、重合数、β/T、随机种子等）。
    # ★ 2026-10-14 第三轮指令：删除“两种方法各自种子的名单”说明框
    #   （图例改放右下角后该位置已被图例占据）。

    ax.set_title("(%s) Proposed vs %s" % (letter, b), fontsize=11)
    fig.tight_layout()
    fn = "fig08%s_diff_ours_vs_%s.pdf" % (letter, b.lower())
    configure(fn, ylim=(0.0, 0.52), yticks=ticks(0.0, 0.52, 0.1), legend=YLEG)
    fig.savefig(os.path.join(OUT, fn), bbox_inches="tight")
    plt.close(fig)
    print("[ok]", fn)

print("DONE fig08 (10 PDFs)")
