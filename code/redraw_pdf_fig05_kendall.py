# -*- coding: utf-8 -*-
"""重绘论文图 5（各方法节点排序 Kendall 相关系数热图）· 英文 PDF。

口径同 plot_kendall_heatmap.py：优先读 results_real/kendall_main.npy（11×11）；
若缺失或阶数不符则由 scores_real_unified.csv 现算（267 个中国机场，平均秩）。

产出：figures/pdf/fig05_kendall_heatmap.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig05_kendall.py
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from scipy.stats import kendalltau

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import use_fontsize, text_size
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第四轮指令（3）：热图**格内数字**单独用 13 号
#   （格子宽度有限，跟 14 号走会溢出格线；轴标签 / 色标刻度等仍为 14 号）
#   ⚠ 不能用“文字长得像 0.12”来判定：色标刻度（0.50 / -0.50 等）同形，会被误伤。
#     这里按**对象身份**精确匹配，格内数字的句柄在出图时收集到 CELL_TEXTS。
CELL_TEXTS = []
text_size("fig05_kendall_heatmap.pdf", lambda t: t in CELL_TEXTS, 13)
RES = os.path.join(BASE, "data", "results_real")
SIR = os.path.join(BASE, "data", "results_sir_uniform")
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
METHODS = ["OURS"] + [m for m in cfg["all_baselines"]]
M = len(METHODS)

KNPY = os.path.join(RES, "kendall_main.npy")
if os.path.exists(KNPY) and np.load(KNPY).shape == (M, M):
    K = np.load(KNPY)
else:
    scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"),
                         index_col=0)[METHODS]
    china = pd.read_csv(os.path.join(SIR, "sigma_by_beta.csv"),
                        encoding="utf-8-sig", index_col=0).index.tolist()
    china = [n for n in china if n in scores.index]
    rank_df = scores.rank(ascending=False, method="average").loc[china]
    K = np.ones((M, M))
    for i, a in enumerate(METHODS):
        for j, b in enumerate(METHODS):
            K[i, j] = kendalltau(rank_df[a], rank_df[b]).statistic

labels = ["Proposed" if m == "OURS" else m for m in METHODS]
fig, ax = plt.subplots(figsize=(8.6, 7.2))
im = ax.imshow(K, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(M)); ax.set_yticks(range(M))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(labels, fontsize=9)
for a in range(M):
    for b in range(M):
        CELL_TEXTS.append(ax.text(b, a, "%.2f" % K[a, b], ha="center",
                                  va="center", fontsize=6.8))
plt.colorbar(im, label="Kendall $\\tau$", fraction=0.046, pad=0.04)
ax.set_title("Kendall rank correlations among the rankings of the 11 methods "
             "(real network)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig05_kendall_heatmap.pdf"), bbox_inches="tight")
plt.close(fig)
print("[ok] fig05_kendall_heatmap.pdf")
