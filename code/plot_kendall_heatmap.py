# -*- coding: utf-8 -*-
"""
重绘论文图 3：各方法节点排序的 Kendall 相关系数热图（真实网络，统一方法集）。

方法集由 results_real/unified_baseline_config.json 的 all_baselines 决定
（当前为 OURS + 10 个基线 = 11 种方法）。
中国机场集合取自 results_sir_uniform/sigma_by_beta.csv 的索引（267 个）。

产出：
  figures_real/fig2_kendall_real.png（论文图 3）
  results_real/kendall_main.npy

运行：D:/Python/Python310/python.exe code/plot_kendall_heatmap.py
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
SIR = os.path.join(BASE, "data", "results_sir_uniform")
FIG = os.path.join(BASE, "figures", "png_real")
os.makedirs(FIG, exist_ok=True)

with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
METHODS = ["OURS"] + [m for m in cfg["all_baselines"]]
print("方法集（%d 种）: %s" % (len(METHODS), METHODS))

scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
missing = [m for m in METHODS if m not in scores.columns]
assert not missing, "得分表缺少方法列: %s" % missing
scores = scores[METHODS]

china_nodes = pd.read_csv(os.path.join(SIR, "sigma_by_beta.csv"),
                          encoding="utf-8-sig", index_col=0).index.tolist()
china_nodes = [n for n in china_nodes if n in scores.index]
assert len(china_nodes) == 267, "中国机场数 %d != 267" % len(china_nodes)

rank_df = scores.rank(ascending=False, method="average").loc[china_nodes]

M = len(METHODS)
K = np.ones((M, M))
for i, a in enumerate(METHODS):
    for j, b in enumerate(METHODS):
        K[i, j] = kendalltau(rank_df[a], rank_df[b]).statistic
np.save(os.path.join(RES, "kendall_main.npy"), K)

labels = ["本文方法" if m == "OURS" else m for m in METHODS]
fig, ax = plt.subplots(figsize=(12.0, 10.0))
im = ax.imshow(K, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(M)); ax.set_yticks(range(M))
ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
for i in range(M):
    for j in range(M):
        ax.text(j, i, f"{K[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, label="Kendall τ", shrink=0.75)
ax.set_title("各方法节点排序的 Kendall 相关系数（真实网络，统一方法集）")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_kendall_real.png"), dpi=200)
plt.close()

print("\n与本文方法的 Kendall τ（按值降序）:")
s = pd.Series({m: K[0, i] for i, m in enumerate(METHODS)}).drop("OURS")
print(s.sort_values(ascending=False).round(4).to_string())
print("\n已保存 figures_real/fig2_kendall_real.png")
