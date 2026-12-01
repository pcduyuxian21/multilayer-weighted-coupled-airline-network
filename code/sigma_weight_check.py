# -*- coding: utf-8 -*-
"""
新传播基准（β_ij = β0·w_ij/w_max）的 σ 分布形态预检
=====================================================
目的：在全量重跑之前，检查新 σ 是否出现退化：
  (1) 唯一值数量（IC 旧版曾退化为 16 个唯一值）
  (2) 分位数与均值（是否双峰化 / 头部压缩）
  (3) 直方图（人工判读形态）
  (4) 与旧 σ（uniform β）的 Spearman 相关，评估基准切换的剧烈程度

设定（用户 2026-09-06 拍板）：
  SI : β0=1.0，runs=40，T=25
  SIR: β0=1.0，γ_i = 0.1·(1−0.5·L̃_i)/(1−0.5·E[L̃])（拥堵叙事），runs=20，T=25
  IC : β0=1.0（p_ij = w_ij/w_max 一次性激活），runs=20
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures_real", f"{BASE}/data/results_real"
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

tick("加载真实数据并构建超图...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
supra = build_supra_real(graphs, couple)
tick(f"超图: {len(supra)} 节点, {supra.number_of_edges()} 边")

# ---- 边概率与节点 γ 的总体统计 ----
nodes, idx, U, V, W, P = supra_edge_probs(supra, beta0=1.0)
tick(f"w_max = {W.max():.4f}；P(β_ij) 分位数: "
     + str({f'{q:.0%}': round(float(np.quantile(P, q)), 4) for q in [0, .25, .5, .75, .9, .99, 1.0]}))
gnodes, GAMMA = supra_node_gamma(supra, gamma0=0.1, lam=0.5)
tick(f"γ_i 统计: mean={GAMMA.mean():.4f}, min={GAMMA.min():.4f}, max={GAMMA.max():.4f}；"
     f"枢纽(min γ)={GAMMA.min():.4f} vs 末梢(max γ)={GAMMA.max():.4f}")

# ---- 生成三种模型的新 σ ----
t0 = time.time()
si_sigma = sigma_spreading(supra, china_nodes, model="SI", runs=40, T=25,
                           seed_by_flow=True, beta_mode="weight", beta0=1.0)
tick(f"SI σ 完成（{time.time()-t0:.0f}s）")
t0 = time.time()
sir_sigma = sigma_spreading(supra, china_nodes, model="SIR", runs=20, T=25,
                            seed_by_flow=True, beta_mode="weight", beta0=1.0,
                            gamma_mode="load", gamma=0.1, lam=0.5)
tick(f"SIR σ 完成（{time.time()-t0:.0f}s）")
t0 = time.time()
ic_sigma = sigma_spreading(supra, china_nodes, model="IC", runs=20, T=25,
                           seed_by_flow=True, beta_mode="weight", beta0=1.0)
tick(f"IC σ 完成（{time.time()-t0:.0f}s）")

sig = pd.DataFrame({"SI": si_sigma, "SIR": sir_sigma, "IC": ic_sigma})
sig.to_csv(f"{RES}/sigma_weight_check.csv", encoding="utf-8-sig", float_format="%.6f")

# ---- 分布形态报告 ----
old = pd.read_csv(f"{RES}/sigma_real.csv", encoding="utf-8-sig", index_col=0)
print("\n================ σ 分布形态报告（新基准 β0=1.0） ================")
rows = []
for m in ["SI", "SIR", "IC"]:
    s = sig[m]
    uniq = s.round(6).nunique()
    q = {f"{p:.0%}": round(float(s.quantile(p)), 4) for p in [0, .1, .25, .5, .75, .9, 1.0]}
    top_share = float((s >= 0.9 * s.max()).mean())
    from scipy.stats import spearmanr
    rho_old = spearmanr(s, old[m].reindex(s.index)).statistic if m in old.columns else np.nan
    rows.append(dict(model=m, n_unique=uniq, mean=round(float(s.mean()), 4),
                     std=round(float(s.std()), 4), top10pct_share=round(top_share, 3),
                     spearman_vs_old=round(float(rho_old), 3)))
    print(f"\n[{m}] 唯一值={uniq}/267  均值={s.mean():.4f}  std={s.std():.4f}  "
          f"与旧σ的Spearman={rho_old:.3f}")
    print(f"    分位数: {q}")
    print(f"    σ≥0.9·max 的机场占比: {top_share:.1%}（头部压缩指标）")
    print(f"    Top-5: {list(s.sort_values(ascending=False).head(5).index)}")
    print(f"    Bottom-5 值: {[round(v,5) for v in s.sort_values().head(5)]}")
rep = pd.DataFrame(rows)
rep.to_csv(f"{RES}/sigma_weight_report.csv", index=False, encoding="utf-8-sig")
print("\n" + rep.to_string(index=False))

# ---- 直方图 ----
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
for ax, m in zip(axes, ["SI", "SIR", "IC"]):
    ax.hist(sig[m], bins=40, color="#2c5f8a", alpha=0.85, edgecolor="white", lw=0.4)
    ax.set_title(f"({m}) 新 σ 分布（唯一值 {sig[m].round(6).nunique()}）")
    ax.set_xlabel("σ（平均最终感染比例）"); ax.set_ylabel("机场数")
    ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{FIG}/sigma_weight_dist.png", dpi=200); plt.close()
tick(f"直方图已保存: {FIG}/sigma_weight_dist.png")
tick("DONE.")
