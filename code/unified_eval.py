# -*- coding: utf-8 -*-
"""
统一版主方法集评估（8 主基线 + OURS）
产出：
  - results_real/tau_vs_sigma_real.csv（主方法 τ 表）
  - results_real/removal_auc_real.csv（主方法 Top-35% 移除 AUC）
  - results_real/spreading_significance.json（置换检验 / bootstrap CI）
  - results_real/tau_vs_sigma_real_appendix.csv（附录 4 基线 τ 表）
  - results_real/removal_auc_real_appendix.csv（附录 4 基线 AUC）
  - results_real/kendall_main.npy（主方法间 Kendall 相关矩阵，用于图 2）
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, aggregate_real, build_supra_real,
                          removal_robustness, bootstrap_tau, permutation_test_tau)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, "figures", "png_real")
RES = os.path.join(BASE, "data", "results_real")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---- 加载配置 ----
with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
ALL_METHODS = ["OURS"] + cfg["all_baselines"]
MAIN_METHODS = ["OURS"] + cfg["main_baselines"]
APP_METHODS = ["OURS"] + cfg["appendix_baselines"]  # 附录含 OURS 作参照

tick("加载数据并构建网络...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
tick(f"聚合网络: {len(G_agg)} 节点, {G_agg.number_of_edges()} 边; 中国机场 {len(china_nodes)} 个")

# ---- 加载统一得分/排名并过滤中国机场 ----
scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
rank_df_all = scores.rank(ascending=False, method="average")
rank_df = rank_df_all.loc[china_nodes]
scores_cn = scores.loc[china_nodes]

# ---- 加载 σ（2026-09-06 新传播基准）----
sigma = pd.read_csv(os.path.join(RES, "sigma_real.csv"), encoding="utf-8-sig", index_col=0)
sigma = sigma.reindex(china_nodes)

def tau_table(methods):
    out = {}
    for col in ["SI", "SIR", "IC"]:
        sig_rank = sigma[col].rank(ascending=False)
        out[col] = {m: kendalltau(rank_df[m], sig_rank).statistic for m in methods}
    return pd.DataFrame(out).loc[methods]

# ---- 1. 主方法 τ 表 ----
tick("计算主方法 Kendall τ...")
tau_main = tau_table(MAIN_METHODS)
tau_main.to_csv(os.path.join(RES, "tau_vs_sigma_real.csv"), encoding="utf-8-sig", float_format="%.6f")
tick(f"主方法 τ:\n{tau_main.round(3).to_string()}")

# ---- 附录方法 τ 表 ----
tau_app = tau_table(APP_METHODS)
tau_app.to_csv(os.path.join(RES, "tau_vs_sigma_real_appendix.csv"), encoding="utf-8-sig", float_format="%.6f")

# ---- 2. 移除鲁棒性 AUC（Top-35%）----
tick("计算移除鲁棒性 AUC...")
def auc_table(methods):
    aucs = {}
    for m in methods:
        # 确定性断路：先按秩升序，并列时按机场四字码字母序（与 replot_removal_unified.py 一致）
        order = (rank_df[[m]].assign(_code=rank_df.index)
                 .sort_values([m, "_code"], kind="mergesort").index.tolist())
        _, _, _, a = removal_robustness(G_agg, order, frac=0.35)
        aucs[m] = a
    return pd.Series(aucs, name="AUC").loc[methods]

auc_main = auc_table(MAIN_METHODS)
auc_main.to_csv(os.path.join(RES, "removal_auc_real.csv"), encoding="utf-8-sig", header=True, float_format="%.6f")
tick(f"主方法 AUC:\n{auc_main.round(4).to_string()}")

auc_app = auc_table(APP_METHODS)
auc_app.to_csv(os.path.join(RES, "removal_auc_real_appendix.csv"), encoding="utf-8-sig", header=True, float_format="%.6f")

# ---- 3. 显著性检验 ----
tick("计算显著性检验...")
sig = {}
for col in ["SI", "SIR", "IC"]:
    sig_rank = sigma[col].rank(ascending=False)
    our_tau = kendalltau(rank_df["OURS"], sig_rank).statistic
    best_base = tau_main[col].drop("OURS").idxmax()
    best_tau = tau_main.loc[best_base, col]
    _, _, obs, p = permutation_test_tau(rank_df["OURS"], sig_rank, rank_df[best_base], n_perm=5000)
    mean_tau, ci_lo, ci_hi = bootstrap_tau(rank_df["OURS"], sig_rank, n_boot=1000)
    sig[col] = {
        "OURS_tau": float(our_tau),
        "best_baseline": best_base,
        "best_tau": float(best_tau),
        "delta_tau": float(obs),
        "p_value": float(p),
        "bootstrap_mean": float(mean_tau),
        "bootstrap_ci": [float(ci_lo), float(ci_hi)]
    }
with open(os.path.join(RES, "spreading_significance.json"), "w", encoding="utf-8") as f:
    json.dump(sig, f, ensure_ascii=False, indent=2)
tick(f"显著性结果:\n{json.dumps(sig, ensure_ascii=False, indent=2)}")

# ---- 4. 主方法 Kendall 相关矩阵（图 2）----
tick("计算主方法间 Kendall 相关矩阵...")
M = len(MAIN_METHODS)
K = np.ones((M, M))
for i, a in enumerate(MAIN_METHODS):
    for j, b in enumerate(MAIN_METHODS):
        K[i, j] = kendalltau(rank_df[a], rank_df[b]).statistic
np.save(os.path.join(RES, "kendall_main.npy"), K)

labels = ["本文方法" if m == "OURS" else m for m in MAIN_METHODS]
fig, ax = plt.subplots(figsize=(12.0, 10.0))
im = ax.imshow(K, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(M)); ax.set_yticks(range(M))
ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
for i in range(M):
    for j in range(M):
        ax.text(j, i, f"{K[i,j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, label="Kendall τ", shrink=0.75)
ax.set_title("各方法节点排序的 Kendall 相关系数（真实网络，统一方法集）")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_kendall_real.png"), dpi=200)
plt.close()
tick("图 2 已保存")

# ---- 5. 汇总打印 ----
print("\n" + "="*60)
print(f"统一版主方法集（{len(MAIN_METHODS)} 种方法）核心结果")
print("="*60)
print("\nKendall τ vs 真实传播能力 σ:")
print(tau_main.round(3).to_string())
print("\n通用移除鲁棒性 AUC（Top-35%，越小越优）:")
print(auc_main.round(4).to_string())
print("\n各模型最优基线 vs OURS:")
for col, s in sig.items():
    print(f"  {col}: OURS={s['OURS_tau']:.3f}, best={s['best_baseline']}({s['best_tau']:.3f}), Δτ={s['delta_tau']:.4f}, p={s['p_value']:.4f}")
print("="*60)
