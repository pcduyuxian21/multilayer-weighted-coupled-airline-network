# -*- coding: utf-8 -*-
"""
剔除 K-shell（KS）与 TOPSIS 多中心性融合（TOPSIS4）两个基线后重算全部实验图表
---------------------------------------------------------------------------
背景：对比基线中已有加权 K-shell（WKS），且 TOPSIS4 与本文 TOPSIS 综合思路高度重合，
     按作者决定从全部对比中同时移除 KS 与 TOPSIS4。
影响面：Kendall 热图、排序精度条形图、节点移除鲁棒性曲线、传播参数敏感性图，
       以及对应的全部结果表（表 3 / 表 5 / 表 8 / 表 9）。

说明：σ（真实传播能力）是节点属性，与方法无关，因此不重算传播仿真，
     直接复用 results_real/sigma_real.csv 与 param_sensitivity_detail.csv，
     仅剔除 KS 与 TOPSIS4 后重新计算位次、最优基线与 Δτ。

产出（覆盖同名文件）：
  figures_real/fig2_kendall_real.png    图3  Kendall 相关热图（10 方法）
  figures_real/fig3b_tau_sigma_real.png 图4  排序精度条形图（10 方法）
  figures_real/fig4_removal_real.png    图6  移除鲁棒性曲线（10 方法）
  figures_real/fig9_param_sensitivity.png  图12 参数敏感性（10 方法）
  figures_real/fig9b_tau_gap.png           图13 与最优基线的 τ 差值
  results_real/tau_vs_sigma_real.csv      各方法 τ（10 方法）
  results_real/removal_auc_real.csv       各方法移除 AUC（10 方法）
  results_real/param_sensitivity.csv      参数敏感性汇总（10 方法）
  results_real/param_sensitivity_detail.csv  参数敏感性逐点（10 方法）
  results_real/removal_curves.csv          移除曲线数据（备查）
"""
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures_real", f"{BASE}/data/results_real"

OURS = "OURS"
LABEL = {"OURS": "本文方法"}
# 对比基线中已有加权 K-shell（WKS），且 TOPSIS4 与本文 TOPSIS 综合思路高度重合，
# 按作者决定从全部对比中同时移除 KS 与 TOPSIS4，仅保留 9 种方法（含本文方法）。
METHODS9 = [OURS, "DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "FTOPSIS"]
METHODS10 = METHODS9  # 兼容旧变量名
VALID_LABELS = {LABEL.get(m, m) for m in METHODS9}
MODEL_ORDER = ["SI", "SIR", "IC"]
BASELINE = {"SI": 0.008, "SIR": 0.008, "IC": 0.05}


def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def lbl(m):
    return LABEL.get(m, m)


# ---------------------------------------------------------------- 1. 数据与排名
tick("加载真实数据并构建网络...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)

rank_all = pd.read_csv(f"{RES}/rankings_real.csv", encoding="utf-8-sig", index_col=0)
rank_df = rank_all[METHODS10]
tick(f"参与比较的方法（{len(METHODS10)} 种）: {METHODS10}")

sigma = pd.read_csv(f"{RES}/sigma_real.csv", encoding="utf-8-sig", index_col=0)
sigma = sigma.reindex(rank_df.index)

# ---------------------------------------------------------------- 2. 排序精度 τ
tick("重算 Kendall τ ...")
tau = {}
for model in MODEL_ORDER:
    sr = sigma[model].rank(ascending=False)
    tau[model] = pd.Series({m: kendalltau(rank_df[m], sr).statistic for m in METHODS10})
tau_df = pd.DataFrame(tau)[MODEL_ORDER]
tau_df.to_csv(f"{RES}/tau_vs_sigma_real.csv", encoding="utf-8-sig")
tick("\n各方法 Kendall τ（剔除 KS 后）：\n" + tau_df.round(4).to_string())

# ---------------------------------------------------------------- 3. 图3 Kendall 热图
tick("绘制图3: Kendall 相关热图...")
M = len(METHODS10)
K = np.zeros((M, M))
for a in range(M):
    for b in range(M):
        K[a, b] = kendalltau(rank_df[METHODS10[a]], rank_df[METHODS10[b]]).statistic
fig, ax = plt.subplots(figsize=(8.2, 6.6))
im = ax.imshow(K, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(M)); ax.set_yticks(range(M))
ax.set_xticklabels([lbl(m) for m in METHODS10], rotation=45, ha="right")
ax.set_yticklabels([lbl(m) for m in METHODS10])
for a in range(M):
    for b in range(M):
        ax.text(b, a, f"{K[a,b]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, label="Kendall τ")
ax.set_title("各方法节点排序的 Kendall 相关系数（真实网络，剔除 KS 与 TOPSIS4）")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_kendall_real.png", dpi=200); plt.close()

# ---------------------------------------------------------------- 4. 图4 排序精度
tick("绘制图4: 排序精度条形图...")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, model in zip(axes, MODEL_ORDER):
    order_m = sorted(METHODS10, key=lambda m: -tau[model][m])
    ax.bar(range(len(order_m)), [tau[model][m] for m in order_m],
           color=["#c0392b" if m == OURS else "#2c5f8a" for m in order_m])
    ax.set_xticks(range(len(order_m)))
    ax.set_xticklabels([lbl(m) for m in order_m], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Kendall τ")
    ax.set_title(f"({model}) 与 {model} 传播能力排序的相关性")
    ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig3b_tau_sigma_real.png", dpi=200); plt.close()

# ---------------------------------------------------------------- 5. 图6 移除鲁棒性
tick("重跑节点移除鲁棒性（Top-35%）... 约需数分钟")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
auc = {}
rows = []
for m in METHODS10:
    # 并列节点的移除顺序会影响 AUC，必须用稳定排序保证结果可复现
    order = rank_df[m].sort_values(kind="mergesort").index.tolist()
    xs, lcc, eff, a = removal_robustness(G_agg, order, frac=0.35)
    auc[m] = a
    lb = lbl(m)
    axes[0].plot(xs, lcc, lw=2.4 if m == OURS else 1.0, label=lb,
                 color="#c0392b" if m == OURS else None, alpha=1 if m == OURS else 0.75)
    axes[1].plot(xs, eff, lw=2.4 if m == OURS else 1.0, label=lb,
                 color="#c0392b" if m == OURS else None, alpha=1 if m == OURS else 0.75)
    for i, x in enumerate(xs):
        rows.append(dict(method=m, frac=round(x, 5), lcc=lcc[i], eff=eff[i]))
    tick(f"  {m:9s} AUC = {a:.4f}")
axes[0].set_title("(a) 最大连通子图规模"); axes[1].set_title("(b) 全局效率衰减")
for a in axes:
    a.set_xlabel("移除节点比例"); a.grid(alpha=0.3); a.legend(fontsize=8, ncol=2)
axes[0].set_ylabel("LCC / N"); axes[1].set_ylabel("E / E₀")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_removal_real.png", dpi=200); plt.close()

auc_s = pd.Series(auc)
auc_s.to_csv(f"{RES}/removal_auc_real.csv", encoding="utf-8-sig")
pd.DataFrame(rows).to_csv(f"{RES}/removal_curves.csv", index=False, encoding="utf-8-sig")
tick("\n移除 AUC（越小越优）：\n" + auc_s.sort_values().round(4).to_string())

# ---------------------------------------------------------------- 6. 参数敏感性
tick("重建传播参数敏感性分析（剔除 KS 与 TOPSIS4）...")
det = pd.read_csv(f"{RES}/param_sensitivity_detail.csv", encoding="utf-8-sig")
# 明细表 method 列可能是中文标签（本文方法）或英文键（OURS）；先归一化再按保留集合过滤，
# 避免往返映射导致 OURS 标签丢失。
det["method"] = det["method"].replace({"OURS": "本文方法"})
KEEP = {"本文方法", "DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "FTOPSIS"}
det = det[det.method.isin(KEEP)].copy()
det["tau_rank"] = det.groupby(["model", "param"]).tau.rank(ascending=False).astype(int)
det["top10_rank"] = det.groupby(["model", "param"]).top10_sigma.rank(ascending=False).astype(int)
det["method"] = det["method"].map(lambda m: lbl(m))
det.to_csv(f"{RES}/param_sensitivity_detail.csv", index=False, encoding="utf-8-sig")

ours = det[det.method == "本文方法"].set_index(["model", "param"])
summary = []
for model in MODEL_ORDER:
    sub = det[(det.model == model) & (det.method == "本文方法")]
    best_rows = []
    for p in sub.param:
        blk = det[(det.model == model) & (det.param == p)]
        base = blk[blk.method != "本文方法"].nlargest(1, "tau").iloc[0]
        best_rows.append(dict(param=p, best=base.method, best_tau=base.tau))
    B = pd.DataFrame(best_rows)
    # 基准参数点
    bp = BASELINE[model]
    base_pt = B.iloc[(B.param - bp).abs().argmin()]
    sub2 = sub.merge(B, on="param")
    sub2["gap"] = sub2.tau - sub2.best_tau
    summary.append(dict(
        model=model,
        param_range={"SI": "β ∈ [0.001, 0.020]",
                     "SIR": "β/γ ∈ [0.02, 0.20]",
                     "IC": "β ∈ [0.010, 0.100]"}[model],
        tau_mean=round(sub.tau.mean(), 4),
        tau_std=round(sub.tau.std(), 4),
        tau_min=round(sub.tau.min(), 4),
        tau_max=round(sub.tau.max(), 4),
        rank_range=f"{int(sub.tau_rank.min())}–{int(sub.tau_rank.max())}",
        rank_median=round(sub.tau_rank.median(), 1),
        best_baseline=f"{base_pt.best}（{len(B)}/{len(B)} 个参数点）" if (B.best == base_pt.best).all() else "随参数变化",
    ))
    tick(f"  {model}: τ 均值 {sub.tau.mean():.4f}，位次 {int(sub.tau_rank.min())}–{int(sub.tau_rank.max())}，"
         f"最优基线 {'、'.join(B.best.unique())}")

summ = pd.DataFrame(summary)
summ.to_csv(f"{RES}/param_sensitivity.csv", index=False, encoding="utf-8-sig")
tick("\n参数敏感性汇总：\n" + summ.to_string(index=False))

# 图12：τ 随参数变化 + 本文方法位次
tick("绘制图12 / 图13: 参数敏感性...")
fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))
palette = ["#c0392b", "#2c5f8a", "#e67e22", "#16a085", "#8e44ad", "#7f8c8d",
           "#c0a02c", "#d35400", "#2980b9", "#27ae60"]
for j, model in enumerate(MODEL_ORDER):
    ax = axes[0, j]
    for i, m in enumerate(METHODS10):
        s = det[(det.model == model) & (det.method == lbl(m))].sort_values("param")
        ax.plot(s.param, s.tau, marker="o", ms=3.2, lw=2.6 if m == OURS else 1.1,
                color=palette[i % len(palette)], label=lbl(m),
                alpha=1.0 if m == OURS else 0.8, zorder=10 if m == OURS else 1)
    ax.set_title(f"({model}) τ 随传播参数变化")
    ax.set_xlabel({"SI": "β", "SIR": "β / γ", "IC": "β"}[model])
    ax.set_ylabel("Kendall τ"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax2 = axes[1, j]
    s = det[(det.model == model) & (det.method == "本文方法")].sort_values("param")
    ax2.plot(s.param, s.tau_rank, marker="s", ms=4, color="#c0392b", label="本文方法位次")
    ax2.set_ylim(len(METHODS10) + 0.5, 0.5)
    ax2.set_ylabel("位次（越小越优）"); ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(s.param, s.top10_sigma, marker="^", ms=4, color="#2c5f8a", ls="--",
              label="全网平均最终感染比例")
    ax2b.set_ylabel("平均最终感染比例")
    ax2.set_xlabel({"SI": "β", "SIR": "β / γ", "IC": "β"}[model])
    ax2.set_title(f"({model}) 位次与传播强度")
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig(f"{FIG}/fig9_param_sensitivity.png", dpi=200); plt.close()

# 图13：与最优基线的 τ 差值
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, model, name in zip(axes, MODEL_ORDER, ["SI", "SIR", "IC"]):
    s = det[(det.model == model) & (det.method == "本文方法")].sort_values("param")
    gaps, bests = [], []
    for p in s.param:
        blk = det[(det.model == model) & (det.param == p) & (det.method != "本文方法")]
        b = blk.nlargest(1, "tau").iloc[0]
        gaps.append(kendalltau(rank_df[OURS], sigma[model].rank(ascending=False)).statistic
                    if False else b.tau)
        bests.append(b.method)
    ours_tau = det[(det.model == model) & (det.method == "本文方法")].sort_values("param").tau.values
    gap = ours_tau - np.array(gaps)
    cols = ["#c0392b" if g < 0 else "#27ae60" for g in gap]
    ax.bar(range(len(gap)), gap, color=cols)
    ax.axhline(0, color="#555", lw=1)
    ax.set_xticks(range(len(gap)))
    ax.set_xticklabels([f"{p:g}\n{b}" for p, b in zip(s.param, bests)], fontsize=7)
    ax.set_ylabel("Δτ（本文方法 − 最优基线）")
    ax.set_title(f"({name}) 与最优基线的 τ 差值")
    ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig9b_tau_gap.png", dpi=200); plt.close()

tick("全部完成。")
