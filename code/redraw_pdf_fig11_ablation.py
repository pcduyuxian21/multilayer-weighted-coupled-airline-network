# -*- coding: utf-8 -*-
"""重绘论文图 11（消融实验：维度组合与权重策略）· 英文 PDF，2 面板拆分。

数据与口径同 plot_ablation_real.py（只读 results_sir_uniform/ablation_sir.csv）：
  (a) 传播精度 Kendall τ（vs SIR σ）；(b) 通用 Top-35% 移除效率衰减 AUC（越小越优）。

产出：figures/pdf/fig11a_ablation_tau.pdf / fig11b_ablation_auc.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig11_ablation.py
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
from paper_fig_style import use_fontsize, C_SEQ4, C_HL
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（8）：横坐标拉长，让四组的两行式较长的分组标签正常显示
#   （此前 6.8 in 宽的画布在 14 号字下标签互相挤压，横向加宽到 10.6 in）。
FIGW = 10.6
DAT = os.path.join(BASE, "data", "results_sir_uniform")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

ab = pd.read_csv(os.path.join(DAT, "ablation_sir.csv"), encoding="utf-8-sig")
assert len(ab) == 4

# 中文组名 → 英文（与论文表 5 的 4 组一一对应）
EN = {
    "T（仅拓扑）": ("T", "topology\nonly"),
    "TF（拓扑+功能）": ("TF", "topology +\nfunctional"),
    "TFD（完整三维，CRITIC-auto w3）": ("TFD", "full three-dim\n(CRITIC-auto $w_3$)"),
    "TFD（完整三维，验证驱动 w3=[0.1, 0.1, 0.8]）":
        ("TFD", "full three-dim\n(validation-driven $w_3$)"),
}
heads, tails, hl = [], [], []
for c in ab["config"]:
    assert c in EN, "未知消融组: %s" % c
    h, t = EN[c]
    heads.append(h)
    tails.append(t)
    hl.append("验证驱动" in c)
xlab = ["%s\n%s" % (h, t) for h, t in zip(heads, tails)]

# ★ 作者 2026-10-14 指令：改用《Nature》系配色（ggsci::npg）。
#   四个消融组按“维度递增”用冷色递进（浅紫蓝 → 天蓝 → 深蓝），
#   本文最终方案（验证驱动 w3）用与其它实验图一致的强调红 C_HL，保证跨图一致。
C_TAU = C_AUC = None
C_SEQ = C_SEQ4[:3]
_cols, _k = [], 0
for _h in hl:
    _cols.append(C_HL if _h else C_SEQ[_k])
    if not _h:
        _k += 1
COLS = _cols
x = np.arange(len(ab))

# ---------------- (a) 传播精度 τ ----------------
fig, ax = plt.subplots(figsize=(FIGW, 4.9))
cols = COLS
ax.bar(x, ab["tau"].values, 0.58, color=cols, edgecolor="white")
for xi, v, r in zip(x, ab["tau"].values, ab["rank"].values):
    ax.text(xi, v + 0.006, "%.3f" % v, ha="center", va="bottom",
            fontsize=10, fontweight="bold")
    ax.text(xi, 0.012, "rank %d" % int(r), ha="center", va="bottom",
            fontsize=8.5, color="white")
ax.set_xticks(x)
ax.set_xticklabels(xlab, fontsize=9)
ax.set_ylabel("Kendall $\\tau$ (vs SIR $\\sigma$)")
ax.set_title("(a) Spreading accuracy: Kendall $\\tau$ (larger is better)",
             fontsize=10.5)
ax.set_ylim(0, float(ab["tau"].max()) * 1.24)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig11a_ablation_tau.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig11a_ablation_tau.pdf")

# ---------------- (b) 移除 AUC ----------------
fig, ax = plt.subplots(figsize=(FIGW, 4.9))
cols = COLS
ax.bar(x, ab["auc"].values, 0.58, color=cols, edgecolor="white")
for xi, v in zip(x, ab["auc"].values):
    ax.text(xi, v + 0.0012, "%.4f" % v, ha="center", va="bottom",
            fontsize=10, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(xlab, fontsize=9)
# ★ 作者 2026-10-14 第四轮指令（5）：后半段 "(Top-35% removal)" 换行，
#   使纵轴标题在有限图高下完整、清晰地显示（不再被压扁或截断）。
ax.set_ylabel("AUC of the efficiency-decay curve\n(Top-35% removal)")
ax.set_title("(b) Removal robustness: AUC (smaller is better)", fontsize=10.5)
ax.set_ylim(0, float(ab["auc"].max()) * 1.24)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig11b_ablation_auc.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig11b_ablation_auc.pdf")
print("DONE fig11")
