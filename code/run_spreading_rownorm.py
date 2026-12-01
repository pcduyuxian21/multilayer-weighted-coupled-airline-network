# -*- coding: utf-8 -*-
"""
§5.4 传播模型验证 —— 行归一化感染概率对照实验（一次性，不修改论文）
=====================================================================
口径（2026-09-11 用户确认）：
  1) 只改传播实验（SI / SIR / IC），级联失效与移除鲁棒性实验保持不变；
  2) β0 = 1.0；
  3) 层内航段：β_ij = β0·w_ij / Σ_k w_ik，Σ_k 只累加节点 i 的**层内出边权**
     （层间共址边不参与归一化）；
  4) 层间共址边：仍参与传播，概率直接取 β_ij = β0·w_ij（w∈[0,1]，天然 ≤1）。

产出目录：results_rownorm/  （不覆盖既有 results_real/）
  - sigma_rownorm.csv                三种模型 σ（逐机场）
  - tau_vs_sigma_rownorm.csv         11 方法 Kendall τ
  - spreading_rownorm_summary.json   汇总 + bootstrap / 置换检验
  - edge_prob_stats_rownorm.csv      概率分布诊断（是否退化）
  - beta0_scan_rownorm.csv           β0 敏感性扫描（诊断 SI/SIR 退化区间）
运行：D:/Python/Python310/python.exe code/run_spreading_rownorm.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, build_supra_real, supra_edges,
                          sigma_spreading, bootstrap_tau, permutation_test_tau)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "_历史归档", "results_rownorm")
os.makedirs(OUT, exist_ok=True)

BETA0 = 1.0
RUNS = {"SI": 40, "SIR": 20, "IC": 20}
T = 25


def tick(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------- 1. 建网
tick("加载真实数据并构建超图...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
supra = build_supra_real(graphs, couple)
nodes, idx, U, V, W = supra_edges(supra)
N = len(nodes)
lyr = np.array([n[1] for n in nodes])
is_intra = lyr[U] == lyr[V]
tick(f"超图 {N} 节点 / {supra.number_of_edges()} 无向边；有向边 {len(U)} 条"
     f"（层内 {int(is_intra.sum())}，层间 {int((~is_intra).sum())}）；中国机场 {len(china_nodes)}")

# ---------------------------------------------------------- 2. 概率分布诊断
d_out = np.zeros(N, dtype=float)
np.add.at(d_out, U[is_intra], W[is_intra])
P = np.zeros_like(W)
good = is_intra & (d_out[U] > 1e-12)
P[good] = BETA0 * W[good] / d_out[U[good]]
P[~is_intra] = np.minimum(BETA0 * W[~is_intra], 1.0)
P = np.clip(P, 0.0, 1.0)

intra_tot = np.zeros(N, dtype=float); np.add.at(intra_tot, U[is_intra], P[is_intra])
inter_tot = np.zeros(N, dtype=float); np.add.at(inter_tot, U[~is_intra], P[~is_intra])
tot_out = intra_tot + inter_tot
deg_intra = np.zeros(N, dtype=float); np.add.at(deg_intra, U[is_intra], 1.0)
deg_inter = np.zeros(N, dtype=float); np.add.at(deg_inter, U[~is_intra], 1.0)

code_of = np.array([n[0] for n in nodes])
cn_mask = np.isin(code_of, china_nodes)
stat = pd.DataFrame({
    "node_layer": [f"{a}|{b}" for a, b in nodes],
    "airport": code_of,
    "is_china": cn_mask.astype(int),
    "intra_out_degree": deg_intra,
    "inter_out_degree": deg_inter,
    "sum_beta_intra": intra_tot,
    "sum_beta_inter": inter_tot,
    "sum_beta_total": tot_out,
})
stat.to_csv(os.path.join(OUT, "edge_prob_stats_rownorm.csv"), index=False, encoding="utf-8-sig")
tick(f"概率诊断：层内边 Σβ 均值 {intra_tot[deg_intra > 0].mean():.4f}"
     f"（应恒为 {BETA0}）；层间边 Σβ 均值 {inter_tot[deg_inter > 0].mean():.4f}，"
     f"最大 {inter_tot.max():.4f}；层间边被截断条数 {int(((~is_intra) & (BETA0 * W >= 1.0)).sum())}")
tick(f"节点总传播力 Σβ：均值 {tot_out.mean():.3f}，最大 {tot_out.max():.3f}，"
     f"最大/最小 {tot_out.max() / max(tot_out[tot_out > 0].min(), 1e-9):.1f} 倍")

# ---------------------------------------------------------- 3. 冻结排名矩阵（11 方法）
with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
rank_df = scores.rank(ascending=False, method="average").reindex(china_nodes)
METHODS = ["OURS"] + cfg["all_baselines"]
METHODS = [m for m in METHODS if m in rank_df.columns]
tick(f"冻结排名矩阵：{len(METHODS)} 种方法 × {len(rank_df)} 个中国机场 → {METHODS}")

# ---------------------------------------------------------- 4. 主实验：β0=1.0
tick("计算行归一化 σ（SI/SIR/IC，β0=1.0）...")
t0 = time.time()
sig = {}
sig["SI"] = sigma_spreading(supra, china_nodes, model="SI", beta0=BETA0, runs=RUNS["SI"], T=T,
                            seed_by_flow=True, beta_mode="row_norm")
sig["SIR"] = sigma_spreading(supra, china_nodes, model="SIR", beta0=BETA0, gamma=0.1, runs=RUNS["SIR"], T=T,
                             seed_by_flow=True, beta_mode="row_norm", gamma_mode="load", lam=0.5)
sig["IC"] = sigma_spreading(supra, china_nodes, model="IC", beta0=BETA0, runs=RUNS["IC"], T=T,
                            seed_by_flow=True, beta_mode="row_norm")
tick(f"σ 计算完成，用时 {time.time() - t0:.1f}s")

sigma_df = pd.DataFrame(sig)
sigma_df.to_csv(os.path.join(OUT, "sigma_rownorm.csv"), encoding="utf-8-sig")

deg = {}
for k, v in sig.items():
    s = pd.Series(v.values())
    deg[k] = {
        "n_unique": int(s.nunique()),
        "min": float(s.min()), "q25": float(s.quantile(.25)),
        "median": float(s.median()), "q75": float(s.quantile(.75)), "max": float(s.max()),
        "mean": float(s.mean()), "std": float(s.std()),
        "frac_at_1.0": float((s >= 0.999).mean()),
        "frac_below_0.5": float((s < 0.5).mean()),
    }
tick("σ 区分度诊断：" + json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                                        for kk, vv in v.items()} for k, v in deg.items()},
                                   ensure_ascii=False))

# ---------------------------------------------------------- 5. Kendall τ
tau = {}
sig_rank = {}
for k, v in sig.items():
    sr = pd.Series(v).rank(ascending=False).reindex(rank_df.index)
    sig_rank[k] = sr
    tau[k] = {m: kendalltau(rank_df[m], sr).statistic for m in METHODS}
tau_df = pd.DataFrame(tau).loc[METHODS]
tau_df.to_csv(os.path.join(OUT, "tau_vs_sigma_rownorm.csv"), encoding="utf-8-sig", float_format="%.6f")
tick("行归一化 τ 表：\n" + tau_df.round(3).to_string())

for k in ["SI", "SIR", "IC"]:
    tt = tau_df[k].drop("OURS")
    best = tt.idxmax()
    order = tau_df[k].sort_values(ascending=False)
    tick(f"{k}: 最优 {best}={tt.max():.4f}；OURS={tau_df[k]['OURS']:.4f} "
         f"（位次 {int(order.index.get_loc('OURS')) + 1}/{len(METHODS)}）")

# ---------------------------------------------------------- 6. 显著性
sig_out = {"setting": {"beta_mode": "row_norm", "beta0": BETA0,
                       "intra_layer": "beta_ij = beta0*w_ij / sum_k(intra out-weight)",
                       "inter_layer": "beta_ij = beta0*w_ij (unnormalized)",
                       "runs": RUNS, "T": T, "seed_by_flow": True},
           "tau": tau_df.round(6).to_dict(),
           "sigma_diagnostics": deg}
for k in ["SI", "SIR", "IC"]:
    mean_tau, lo, hi = bootstrap_tau(rank_df["OURS"], sig_rank[k], n_boot=1000)
    best = tau_df[k].drop("OURS").idxmax()
    _, _, dlt, p = permutation_test_tau(rank_df["OURS"], sig_rank[k], rank_df[best], n_perm=5000)
    sig_out[f"significance_{k}"] = {
        "bootstrap_OURS_tau": round(mean_tau, 4), "bootstrap_ci95": [round(lo, 4), round(hi, 4)],
        "best_baseline": best, "tau_base": round(float(tau_df[k][best]), 4),
        "delta_tau": round(float(dlt), 4), "p_value": round(float(p), 4)}
    tick(f"{k} 显著性：bootstrap τ={mean_tau:.3f} [{lo:.3f},{hi:.3f}]；vs {best} Δτ={dlt:.4f}, p={p:.4f}")

with open(os.path.join(OUT, "spreading_rownorm_summary.json"), "w", encoding="utf-8") as f:
    json.dump(sig_out, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------- 7. β0 敏感性扫描（诊断退化）
tick("β0 敏感性扫描（诊断 SI/SIR 是否整体饱和）...")
B0_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
rows = []
for b0 in B0_GRID:
    for mdl in ["SI", "SIR", "IC"]:
        kw = dict(model=mdl, beta0=b0, runs=10, T=T, seed_by_flow=True, beta_mode="row_norm")
        if mdl == "SIR":
            kw.update(gamma=0.1, gamma_mode="load", lam=0.5)
        s = sigma_spreading(supra, china_nodes, **kw)
        sv = pd.Series(s)
        s_rank = sv.rank(ascending=False).reindex(rank_df.index)
        tv = {m: kendalltau(rank_df[m], s_rank).statistic for m in METHODS}
        base = {m: v for m, v in tv.items() if m != "OURS"}
        best = max(base, key=base.get)
        ordr = sorted(tv, key=tv.get, reverse=True)
        rows.append({"model": mdl, "beta0": b0,
                     "mean_sigma": float(sv.mean()), "std_sigma": float(sv.std()),
                     "n_unique": int(sv.nunique()), "frac_at_1.0": float((sv >= 0.999).mean()),
                     "tau_OURS": round(tv["OURS"], 4), "rank_OURS": ordr.index("OURS") + 1,
                     "tau_DC": round(tv.get("DC", np.nan), 4), "rank_DC": (ordr.index("DC") + 1) if "DC" in ordr else None,
                     "tau_WKS": round(tv.get("WKS", np.nan), 4), "best_baseline": best,
                     "tau_best_baseline": round(base[best], 4)})
        tick(f"  β0={b0:<5} {mdl:<4} meanσ={sv.mean():.3f} unique={sv.nunique():<4} "
             f"τ_OURS={tv['OURS']:.3f}(#{ordr.index('OURS') + 1}) τ_{best}={base[best]:.3f}")
scan = pd.DataFrame(rows)
scan.to_csv(os.path.join(OUT, "beta0_scan_rownorm.csv"), index=False, encoding="utf-8-sig")

tick("DONE. 产出目录：" + OUT)
