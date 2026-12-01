# -*- coding: utf-8 -*-
"""
SI / SIR / IC 传播模型参数敏感性分析
=====================================
目的：验证本文方法在传播验证基准上的表现是否依赖于特定的感染概率设定。

扫描设置（2026-09-06 新传播基准：β_ij = β0·w_ij/w_max，基准点 β0 = 1.0 保留在网格内）：
  SI  : β0 ∈ [0.15, 2.80]（中位边有效 β ≈ β0×0.0072，等效旧均匀 β ∈ [0.001, 0.020]）
  SIR : γ_i 负载异质（拥堵叙事，均值 0.1）固定，β0 ∈ [0.30, 2.80]（中位边有效 β/γ ≈ β0×0.072）
  IC  : β0 ∈ [0.10, 2.00]（p_ij = β0·w_ij/w_max 一次性激活）

每个参数点输出：
  (1) 各方法排序与 σ 排序的 Kendall τ
  (2) 本文方法的 τ 排名位次
  (3) 各方法 Top-10 种子的平均最终感染比例（最终感染规模）
  (4) 全网平均最终感染比例（用于刻画传播强度区间）

产出：
  results_real/param_sensitivity.csv      长表
  results_real/param_sensitivity.json     汇总统计
  figures_real/fig9_param_sensitivity.png 曲线图
"""
import numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
import os, sys, json, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures_real", f"{BASE}/data/results_real"
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---------------- 1. 构建网络与指标 ----------------
log("加载真实数据并构建多层网络...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
log(f"网络就绪：物理节点 {len(ap)}，中国机场 {len(china_nodes)}，超图 {len(supra)} 节点")

log("读取统一版主方法排名矩阵...")
with open(f"{RES}/unified_baseline_config.json", "r", encoding="utf-8") as f:
    ucfg = json.load(f)
all_methods = ["OURS"] + ucfg["main_baselines"]
rank_df = pd.read_csv(f"{RES}/rankings_real_unified.csv", encoding="utf-8-sig", index_col=0)
rank_df = rank_df[all_methods]
rank_df = rank_df.loc[rank_df.index.isin(china_nodes)]
assert rank_df.index.isin(china_nodes).all(), "排名矩阵必须仅含中国机场"
log(f"排序矩阵就绪：{rank_df.shape[0]} 个中国机场 × {len(all_methods)} 种方法: {all_methods}")

# ---------------- 2. 参数网格 ----------------
eval_nodes = china_nodes
GRID = {
    "SI":  {"runs": 40, "beta":   [0.15, 0.30, 0.55, 0.85, 1.00, 1.40, 1.90, 2.80],
            "gamma": None, "baseline_beta": 1.00},
    "SIR": {"runs": 20, "beta":   [0.30, 0.55, 0.85, 1.00, 1.65, 2.20, 2.80],
            "gamma": 0.1, "baseline_beta": 1.00},
    "IC":  {"runs": 20, "beta":   [0.10, 0.25, 0.50, 1.00, 1.50, 2.00],
            "gamma": None, "baseline_beta": 1.00},
}
T_STEPS = 25

def eval_param(model, beta0, gamma, runs):
    """在给定传播参数下计算 σ，并评估各方法的排序精度与最终感染比例。
    新基准（2026-09-06）：β_ij = β0·w_ij/w_max；SIR 的 γ_i 为负载异质（拥堵叙事）。"""
    kw = dict(runs=runs, T=T_STEPS, seed_by_flow=True,
              beta_mode="weight", beta0=beta0)
    if model == "SIR":
        kw.update(gamma=gamma, gamma_mode="load", lam=0.5)
    sigma = sigma_spreading(supra, eval_nodes, model=model, **kw)
    sig = pd.Series(sigma).reindex(rank_df.index)
    sig_rank = sig.rank(ascending=False)

    taus = {m: kendalltau(rank_df[m], sig_rank).statistic for m in all_methods}
    tau_s = pd.Series(taus)
    # 排名（τ 越大越优）
    order = tau_s.sort_values(ascending=False)
    rank_of = {m: i + 1 for i, m in enumerate(order.index)}
    # Top-10 种子平均最终感染比例（越大越优）
    # 确定性断路：先按方法秩升序，并列时按机场四字码字母序（与 topk_spreading_models.py 一致）
    top10 = {}
    for m in all_methods:
        tk = (rank_df.assign(_code=rank_df.index)
              .sort_values([m, "_code"], kind="mergesort")
              .head(10).index)
        top10[m] = float(sig.reindex(tk).mean())
    top10_s = pd.Series(top10)
    order10 = top10_s.sort_values(ascending=False)
    rank10_of = {m: i + 1 for i, m in enumerate(order10.index)}

    return dict(sigma=sig, tau=taus, rank=rank_of, top10=top10, rank10=rank10_of,
                mean_sigma=float(sig.mean()), best_base=order.drop("OURS").index[0],
                best_base_tau=float(order.drop("OURS").iloc[0]))

# ---------------- 3. 执行扫描 ----------------
rows = []
curves = {}
detail_rows = []

for model, cfg in GRID.items():
    for beta in cfg["beta"]:
        gamma = cfg["gamma"]
        t0 = time.time()
        r = eval_param(model, beta, gamma, cfg["runs"])
        main_param = beta  # beta0（全局缩放系数）
        pname = "beta0"
        log(f"{model:3s} {pname}={main_param:.3f} | OURS τ={r['tau']['OURS']:.3f} "
            f"排名 {r['rank']['OURS']}/{len(all_methods)} | 最优基线 {r['best_base']} "
            f"τ={r['best_base_tau']:.3f} | 平均感染比例={r['mean_sigma']:.3f} | "
            f"{time.time()-t0:.0f}s")

        tag = f"{model}@{main_param:.4f}"
        curves[model] = curves.get(model, []) + [(main_param, r)]
        rows.append(dict(model=model, param_name=pname, param=main_param,
                         is_baseline=bool(abs(beta - cfg["baseline_beta"]) < 1e-12),
                         tau_ours=r["tau"]["OURS"],
                         rank_ours=r["rank"]["OURS"],
                         n_methods=len(all_methods),
                         best_base=r["best_base"], best_base_tau=r["best_base_tau"],
                         gap_to_best=r["tau"]["OURS"] - r["best_base_tau"],
                         top10_ours=r["top10"]["OURS"], rank10_ours=r["rank10"]["OURS"],
                         best_top10=max(r["top10"].values()),
                         mean_sigma=r["mean_sigma"]))
        for m in all_methods:
            detail_rows.append(dict(model=model, param_name=pname, param=main_param,
                                    method="本文方法" if m == "OURS" else m,
                                    tau=r["tau"][m], tau_rank=r["rank"][m],
                                    top10_sigma=r["top10"][m], top10_rank=r["rank10"][m]))

df = pd.DataFrame(rows)
dd = pd.DataFrame(detail_rows)
df.to_csv(f"{RES}/param_sensitivity.csv", index=False, encoding="utf-8-sig")
dd.to_csv(f"{RES}/param_sensitivity_detail.csv", index=False, encoding="utf-8-sig")

# ---------------- 4. 汇总统计 ----------------
summary = {}
for model in GRID:
    sub = df[df.model == model]
    base = sub[sub.is_baseline].iloc[0] if sub.is_baseline.any() else None
    summary[model] = {
        "n_points": int(len(sub)),
        "param_range": [float(sub.param.min()), float(sub.param.max())],
        "tau_ours_mean": float(sub.tau_ours.mean()),
        "tau_ours_std": float(sub.tau_ours.std()),
        "tau_ours_min": float(sub.tau_ours.min()),
        "tau_ours_max": float(sub.tau_ours.max()),
        "rank_ours_min": int(sub.rank_ours.min()),
        "rank_ours_max": int(sub.rank_ours.max()),
        "rank_ours_median": float(sub.rank_ours.median()),
        "top10_ours_mean": float(sub.top10_ours.mean()),
        "rank10_ours_min": int(sub.rank10_ours.min()),
        "rank10_ours_max": int(sub.rank10_ours.max()),
        "mean_sigma_range": [float(sub.mean_sigma.min()), float(sub.mean_sigma.max())],
        "baseline": ({"param": float(base.param), "tau_ours": float(base.tau_ours),
                      "rank_ours": int(base.rank_ours),
                      "top10_ours": float(base.top10_ours),
                      "rank10_ours": int(base.rank10_ours)} if base is not None else None),
    }
with open(f"{RES}/param_sensitivity.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
log("汇总: " + json.dumps(summary, ensure_ascii=False))

# ---------------- 5. 绘图 ----------------
log("绘制参数敏感性曲线图...")
labels = {"SI": "(a) SI 模型", "SIR": "(b) SIR 模型", "IC": "(c) IC 模型"}
pname = {"SI": "beta0", "SIR": "beta0", "IC": "beta0"}
fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))

for j, model in enumerate(["SI", "SIR", "IC"]):
    pts = curves[model]
    xs = [p for p, _ in pts]
    base_x = [p for p, r in pts if abs(p - GRID[model]["baseline_beta"]) < 1e-9]

    # 上行：τ 随参数变化
    ax = axes[0, j]
    for m in all_methods:
        ys = [r["tau"][m] for _, r in pts]
        if m == "OURS":
            ax.plot(xs, ys, "-o", lw=2.6, ms=6, color="#c0392b", label="本文方法", zorder=5)
        else:
            ax.plot(xs, ys, "-", lw=1.0, color="#9aa5b1", alpha=0.85, zorder=1)
    if base_x:
        ax.axvline(base_x[0], color="#2c5f8a", ls="--", lw=1.4, label="基准参数")
    ax.set_xlabel(f"传播参数 {pname[model]}")
    ax.set_ylabel("与 σ 排序的 Kendall τ")
    ax.set_title(labels[model])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")

    # 下行：本文方法排名位次 + 平均最终感染比例
    ax2 = axes[1, j]
    ranks = [r["rank"]["OURS"] for _, r in pts]
    ms = [r["mean_sigma"] for _, r in pts]
    ax2.plot(xs, ranks, "-s", lw=2.2, ms=6, color="#c0392b", label="本文方法 τ 排名")
    ax2.set_ylim(len(all_methods) + 0.5, 0.5)
    ax2.set_yticks(range(1, len(all_methods) + 1))
    ax2.set_xlabel(f"传播参数 {pname[model]}")
    ax2.set_ylabel("τ 排名位次（越小越优）")
    ax2.set_title(f"({chr(100+j)}) {model}: 排名位次与传播强度")
    ax2.grid(alpha=0.3)
    if base_x:
        ax2.axvline(base_x[0], color="#2c5f8a", ls="--", lw=1.4)
    ax3 = ax2.twinx()
    ax3.plot(xs, ms, "--^", lw=1.6, ms=5, color="#2c5f8a", alpha=0.9, label="平均最终感染比例")
    ax3.set_ylabel("全网平均最终感染比例")
    ax3.set_ylim(0, min(1.0, max(ms) * 1.35 + 0.02))
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower right")

plt.tight_layout()
plt.savefig(f"{FIG}/fig9_param_sensitivity.png", dpi=200)
plt.close()
log(f"图已保存: {FIG}/fig9_param_sensitivity.png")

# 附加图：本文方法 τ 与最优基线 τ 的差
fig, ax = plt.subplots(figsize=(9.5, 5.0))
for model, marker in zip(["SI", "SIR", "IC"], ["o", "s", "^"]):
    sub = df[df.model == model]
    ax.plot(sub.param, sub.gap_to_best, f"-{marker}", lw=1.8, ms=5, label=model)
ax.axhline(0, color="#333", lw=1.0, ls="-")
ax.set_xlabel("传播参数取值（各模型量纲不同）")
ax.set_ylabel("Δτ = τ(本文方法) − τ(最优基线)")
ax.set_title("各传播参数下本文方法与最优基线的 τ 差值")
ax.grid(alpha=0.3); ax.legend()
plt.tight_layout()
plt.savefig(f"{FIG}/fig9b_tau_gap.png", dpi=200)
plt.close()
log(f"图已保存: {FIG}/fig9b_tau_gap.png")

log("DONE.")
