# -*- coding: utf-8 -*-
"""重绘论文图 13（航线旅客量估算参数灵敏度：客座率与座位档中值）· 英文 PDF，2 面板拆分。

数据：results_real/sensitivity_loadfactor.csv 与 sensitivity_seatband.csv
（run_experiments_real.py 产出；τ = 与基准排序的 Kendall τ）。

产出：figures/pdf/fig13a_loadfactor.pdf / fig13b_seatband.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig13_loadfactor.py
"""
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import use_fontsize
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

lf = pd.read_csv(os.path.join(RES, "sensitivity_loadfactor.csv"), encoding="utf-8-sig")
st = pd.read_csv(os.path.join(RES, "sensitivity_seatband.csv"), encoding="utf-8-sig")

# ---------------- (a) 客座率 ----------------
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(lf["lf"], lf["tau"], "o-", color="#c0392b")
ax.axvline(0.851, color="#2c5f8a", ls="--",
           label="CAAC annual average 0.851")
ax.set_xlabel("Assumed load factor")
ax.set_ylabel("Kendall $\\tau$ vs the baseline ranking")
ax.set_title("(a) Sensitivity to the load-factor assumption (min $\\tau$ = %.4f)"
             % lf["tau"].min(), fontsize=10.5)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig13a_loadfactor.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig13a_loadfactor.pdf")

# ---------------- (b) 座位档中值 ----------------
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(st["scale"], st["tau"], "s-", color="#2c5f8a")
ax.axvline(1.0, color="#c0392b", ls="--", label="baseline (scale = 1.0)")
ax.set_xlabel("Scaling factor of the seat-band midpoint")
ax.set_ylabel("Kendall $\\tau$ vs the baseline ranking")
ax.set_title("(b) Sensitivity to the seat-band midpoint (min $\\tau$ = %.4f)"
             % st["tau"].min(), fontsize=10.5)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig13b_seatband.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig13b_seatband.pdf")
print("DONE fig13")
