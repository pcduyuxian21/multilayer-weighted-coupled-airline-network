# -*- coding: utf-8 -*-
"""重绘论文图 12（超参数灵敏度：η、ε、w3 扰动、λ_c）· 英文 PDF，4 面板拆分。

数据与口径同 run_sensitivity_real.py 的 plot_tau（只读
sensitivity_real.csv / sensitivity_real_critic.csv / sensitivity_real_meta.json）。

产出：figures/pdf/fig12a_eta.pdf / fig12b_epsilon.pdf /
      fig12c_w3_perturb.pdf / fig12d_lambda.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig12_sensitivity.py
"""
import json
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

# ★ 作者 2026-10-14 第三轮指令（9）：(c) 直方图纵轴 0–10.05、间隔 2（最高一根恰好 10）。
configure("fig12c_w3_perturb.pdf", ylim=(0, 10.05), yticks=ticks(0, 10, 2))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

C = "#2c5f8a"

df = pd.read_csv(os.path.join(RES, "sensitivity_real.csv"), encoding="utf-8-sig")
meta = json.load(open(os.path.join(RES, "sensitivity_real_meta.json"),
                      encoding="utf-8"))
pert = pd.read_csv(os.path.join(RES, "sensitivity_real_critic.csv"),
                   encoding="utf-8-sig")["tau"].values
assert len(pert) == meta["n_pert"]


def series(p):
    d = df[df["param"] == p].sort_values("value")
    return d["value"].values, d["tau"].values


# ---------------- (a) η ----------------
xe, ye = series("eta")
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(xe, ye, "o-", color="#c0392b")
ax.axhline(0.95, color="#7f8c8d", ls=":", lw=1)
ax.set_xlabel("Coupling fusion coefficient $\\eta$")
ax.set_ylabel("Kendall $\\tau$ vs the baseline ranking")
ax.set_title("(a) Sensitivity to $\\eta$ (min $\\tau$ = %.4f)" % ye.min(),
             fontsize=10.5)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig12a_eta.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig12a_eta.pdf")

# ---------------- (b) ε ----------------
xp, yp = series("epsilon")
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(xp, yp, "s-", color=C)
ax.axhline(0.95, color="#7f8c8d", ls=":", lw=1)
ax.set_xlabel("Capacity redundancy coefficient $\\varepsilon$")
ax.set_ylabel("Kendall $\\tau$ vs the baseline ranking")
ax.set_title("(b) Sensitivity to $\\varepsilon$ (min $\\tau$ = %.4f)" % yp.min(),
             fontsize=10.5)
ax.grid(alpha=3e-1)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig12b_epsilon.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig12b_epsilon.pdf")

# ---------------- (c) w3 ±20% 扰动直方图 ----------------
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.hist(pert, bins=20, color=C, alpha=0.85)
ax.axvline(pert.mean(), color="#c0392b", ls="--",
           label="mean = %.4f" % pert.mean())
ax.set_xlabel("Kendall $\\tau$ vs the baseline ranking")
ax.set_ylabel("Frequency")
ax.set_title("(c) Perturbation of each $w_3$ component by $\\pm$20%% "
             "(%d runs)" % meta["n_pert"], fontsize=10.5)
# 14 号字下 0.980–1.000 的默认刻度会互相压字，收稀到 6 档（内容不变）
from matplotlib.ticker import MaxNLocator
ax.xaxis.set_major_locator(MaxNLocator(6))
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig12c_w3_perturb.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig12c_w3_perturb.pdf")

# ---------------- (d) λ_c ----------------
xl, yl = series("lambda_cargo")
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(xl, yl, "^-", color="#8e44ad")
ax.axhline(0.95, color="#7f8c8d", ls=":", lw=1)
ax.set_xlabel("Cargo-to-passenger equivalence coefficient $\\lambda_c$")
ax.set_ylabel("Kendall $\\tau$ vs the baseline ranking")
ax.set_title("(d) Sensitivity to $\\lambda_c$ (min $\\tau$ = %.4f)" % yl.min(),
             fontsize=10.5)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig12d_lambda.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig12d_lambda.pdf")
print("DONE fig12")
