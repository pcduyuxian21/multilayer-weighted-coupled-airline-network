# -*- coding: utf-8 -*-
"""
统一版：重绘图 6（按排名顺序移除 Top-35% 节点的网络鲁棒性衰减曲线）
与图 4（各方法排序与 SI/SIR/IC 真实传播能力的 Kendall τ 条形图）。

两图原先由 run_experiments_real.py 在旧的 9 方法集合下生成，
与正文方法集（OURS + 全部基线）不一致，这里按统一方法集重算。

产出：
  - figures_real/fig4_removal_real.png（图6）
  - figures_real/fig3b_tau_sigma_real.png（图4）
  - results_real/removal_auc_real.csv
  - results_real/removal_curves.csv
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, aggregate_real, removal_robustness)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, "figures", "png_real")
RES = os.path.join(BASE, "data", "results_real")
os.makedirs(FIG, exist_ok=True)


def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
METHODS = ["OURS"] + [m for m in cfg["all_baselines"]]
N_METHOD = len(METHODS)
tick(f"统一方法集（{N_METHOD} 种）: {METHODS}")

tick("加载数据并构建聚合网络...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
tick(f"聚合网络: {len(G_agg)} 节点, {G_agg.number_of_edges()} 边")

scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
rank_df = scores.rank(ascending=False, method="average").loc[china_nodes]

# ---------------- 图 6：移除鲁棒性 ----------------
tick("计算各方法移除曲线（Top-35%）...")
curves, aucs, rows = {}, {}, []
for m in METHODS:
    # 统一断路：先按秩升序，并列时按四字码字母序，保证可复现
    order = (rank_df[[m]].assign(_code=rank_df.index)
             .sort_values([m, "_code"], kind="mergesort").index.tolist())
    xs, lcc, eff, a = removal_robustness(G_agg, order, frac=0.35)
    curves[m] = (xs, lcc, eff)
    aucs[m] = a
    for x, l, e in zip(xs, lcc, eff):
        rows.append({"method": m, "frac": x, "lcc": l, "eff": e})
    tick(f"  {m}: AUC={a:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
for m in METHODS:
    xs, lcc, eff = curves[m]
    lb = "本文方法" if m == "OURS" else m
    axes[0].plot(xs, lcc, lw=2.6 if m == "OURS" else 1.1, label=lb,
                 color="#c0392b" if m == "OURS" else None,
                 alpha=1.0 if m == "OURS" else 0.8)
    axes[1].plot(xs, eff, lw=2.6 if m == "OURS" else 1.1, label=lb,
                 color="#c0392b" if m == "OURS" else None,
                 alpha=1.0 if m == "OURS" else 0.8)
axes[0].set_title("(a) 最大连通子图规模")
axes[1].set_title("(b) 全局效率衰减")
for a in axes:
    a.set_xlabel("移除节点比例")
    a.grid(alpha=0.3)
    a.legend(fontsize=8, ncol=2)
axes[0].set_ylabel("LCC / N")
axes[1].set_ylabel("E / E0")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig4_removal_real.png"), dpi=200)
plt.close()
tick("图 6 已保存")

auc_s = pd.Series(aucs, name="AUC").loc[METHODS]
auc_s.to_csv(os.path.join(RES, "removal_auc_real.csv"), encoding="utf-8-sig",
             header=True, float_format="%.6f")
pd.DataFrame(rows).to_csv(os.path.join(RES, "removal_curves.csv"), index=False,
                          encoding="utf-8-sig")
tick("移除 AUC（越小越优）:\n" + auc_s.sort_values().round(4).to_string())

# ---------------- 图 4：τ 对比条形图 ----------------
tau_path = os.path.join(RES, "tau_vs_sigma_real.csv")
if os.path.exists(tau_path):
    tau = pd.read_csv(tau_path, encoding="utf-8-sig", index_col=0)
    tau = tau.reindex([m for m in METHODS if m in tau.index])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, col in zip(axes, ["SI", "SIR", "IC"]):
        order_m = list(tau[col].sort_values(ascending=False).index)
        ax.bar(range(len(order_m)), [tau.loc[m, col] for m in order_m],
               color=["#c0392b" if m == "OURS" else "#2c5f8a" for m in order_m])
        ax.set_xticks(range(len(order_m)))
        ax.set_xticklabels(["本文方法" if m == "OURS" else m for m in order_m],
                           rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Kendall tau")
        ax.set_title(f"({col}) 与 {col} 传播能力排序的相关性")
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig3b_tau_sigma_real.png"), dpi=200)
    plt.close()
    tick("图 4 已保存")
else:
    tick("[warn] 未找到 tau_vs_sigma_real.csv，跳过图 4")

print("\n" + "=" * 60)
print(f"统一版 {N_METHOD} 种方法 移除鲁棒性 AUC 排名")
print("=" * 60)
for i, (m, v) in enumerate(auc_s.sort_values().items(), 1):
    print(f"  {i:2d}. {'本文方法' if m == 'OURS' else m:10s} {v:.4f}")
