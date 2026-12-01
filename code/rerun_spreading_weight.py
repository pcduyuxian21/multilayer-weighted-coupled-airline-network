# -*- coding: utf-8 -*-
"""
重跑传播验证实验（新基准 β_ij = β0·w_ij/w_max）
=================================================
在冻结 w3 与 rankings_real.csv 的前提下，用 2026-09-06 确认的传播基准重新生成：
  - results_real/sigma_real.csv
  - results_real/tau_vs_sigma_real.csv
  - results_real/spreading_significance.json（bootstrap / permutation）
  - results_real/top10_spreading_final.csv（调用 topk_spreading_models.py）
  - results_real/param_sensitivity.csv（调用 param_sensitivity.py）

用法：将本脚本分别置于 paper_output_A/code/ 与 paper_output_C/code/ 下运行。
"""
import numpy as np, pandas as pd, networkx as nx
from scipy.stats import kendalltau
import os, sys, json, time, subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures_real", f"{BASE}/data/results_real"
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
CODE = os.path.dirname(os.path.abspath(__file__))

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---------------- 1. 构建网络并复用既有排名 ----------------
log("加载真实数据并构建多层网络...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
log(f"超图就绪：{len(supra)} 节点, {supra.number_of_edges()} 边")

log("读取既有排名矩阵（复用 rankings_real.csv，保证与主实验一致）...")
rank_df = pd.read_csv(f"{RES}/rankings_real.csv", encoding="utf-8-sig", index_col=0)
rank_df = rank_df.drop(columns=["机场", "airport"], errors="ignore")
# 统一处理 KS/TOPSIS4 列：若存在则删除（与 topk_spreading_models.py 一致）
rank_df = rank_df.drop(columns=["KS", "TOPSIS4"], errors="ignore")
all_methods = [c for c in rank_df.columns if c != "OURS"]
all_methods = ["OURS"] + [m for m in all_methods if m != "OURS"]
log(f"方法集（{len(all_methods)} 种）: {all_methods}")

# ---------------- 2. 新基准 σ 计算 ----------------
log("计算新基准 σ（SI/SIR/IC，β0=1.0）...")
eval_nodes = china_nodes
si_sigma = sigma_spreading(supra, eval_nodes, model="SI", beta0=1.0, runs=40, T=25,
                            seed_by_flow=True, beta_mode="weight")
sir_sigma = sigma_spreading(supra, eval_nodes, model="SIR", beta0=1.0, gamma=0.1, runs=20, T=25,
                            seed_by_flow=True, beta_mode="weight", gamma_mode="load", lam=0.5)
ic_sigma = sigma_spreading(supra, eval_nodes, model="IC", beta0=1.0, runs=20, T=25,
                            seed_by_flow=True, beta_mode="weight")
pd.DataFrame({"SI": si_sigma, "SIR": sir_sigma, "IC": ic_sigma}).to_csv(
    f"{RES}/sigma_real.csv", encoding="utf-8-sig")
log(f"σ 唯一值: SI={len(set(si_sigma.values()))}, SIR={len(set(sir_sigma.values()))}, IC={len(set(ic_sigma.values()))}")

# ---------------- 3. Kendall τ 与统计显著性 ----------------
log("计算 Kendall τ 与显著性检验...")
def tau_table(sigma_dict):
    sig_rank = pd.Series(sigma_dict).rank(ascending=False).reindex(rank_df.index)
    taus = {m: kendalltau(rank_df[m], sig_rank).statistic for m in all_methods}
    return pd.Series(taus), sig_rank

tau_si, sig_rank_si = tau_table(si_sigma)
tau_sir, sig_rank_sir = tau_table(sir_sigma)
tau_ic, sig_rank_ic = tau_table(ic_sigma)
pd.concat([tau_si.rename("SI"), tau_sir.rename("SIR"), tau_ic.rename("IC")], axis=1).to_csv(
    f"{RES}/tau_vs_sigma_real.csv", encoding="utf-8-sig")
log("SI  τ 前5: " + str({k: round(v, 3) for k, v in sorted(tau_si.items(), key=lambda x: -x[1])[:5]}))
log("SIR τ 前5: " + str({k: round(v, 3) for k, v in sorted(tau_sir.items(), key=lambda x: -x[1])[:5]}))
log("IC  τ 前5: " + str({k: round(v, 3) for k, v in sorted(tau_ic.items(), key=lambda x: -x[1])[:5]}))

# bootstrap CI for OURS vs SI
mean_tau, ci_lo, ci_hi = bootstrap_tau(rank_df["OURS"], sig_rank_si, n_boot=1000)
log(f"OURS vs SI σ 的 bootstrap τ = {mean_tau:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]")

# permutation test: OURS vs best baseline on SI
best_base = tau_si.drop("OURS").idxmax()
tau_a, tau_c, obs, p = permutation_test_tau(rank_df["OURS"], sig_rank_si, rank_df[best_base], n_perm=5000)
log(f"OURS vs {best_base} 置换检验: Δτ={obs:.4f}, p={p:.4f}")

# permutation test: OURS vs best baseline on SIR
best_base_sir = tau_sir.drop("OURS").idxmax()
_, _, obs_sir, p_sir = permutation_test_tau(rank_df["OURS"], sig_rank_sir, rank_df[best_base_sir], n_perm=5000)
log(f"OURS vs {best_base_sir} (SIR) 置换检验: Δτ={obs_sir:.4f}, p={p_sir:.4f}")

# permutation test: OURS vs best baseline on IC
best_base_ic = tau_ic.drop("OURS").idxmax()
_, _, obs_ic, p_ic = permutation_test_tau(rank_df["OURS"], sig_rank_ic, rank_df[best_base_ic], n_perm=5000)
log(f"OURS vs {best_base_ic} (IC) 置换检验: Δτ={obs_ic:.4f}, p={p_ic:.4f}")

sig_json = {
    "bootstrap": {"model": "SI", "mean_tau": round(mean_tau, 4),
                  "ci_95": [round(ci_lo, 4), round(ci_hi, 4)]},
    "permutation": {
        "SI": {"best_base": best_base, "tau_ours": round(tau_si["OURS"], 4),
               "tau_base": round(tau_si[best_base], 4), "delta_tau": round(obs, 4),
               "p_value": round(p, 4)},
        "SIR": {"best_base": best_base_sir, "tau_ours": round(tau_sir["OURS"], 4),
                "tau_base": round(tau_sir[best_base_sir], 4), "delta_tau": round(obs_sir, 4),
                "p_value": round(p_sir, 4)},
        "IC": {"best_base": best_base_ic, "tau_ours": round(tau_ic["OURS"], 4),
               "tau_base": round(tau_ic[best_base_ic], 4), "delta_tau": round(obs_ic, 4),
               "p_value": round(p_ic, 4)},
    }
}
with open(f"{RES}/spreading_significance.json", "w", encoding="utf-8") as f:
    json.dump(sig_json, f, ensure_ascii=False, indent=2)

# ---------------- 4. 调用下游脚本 ----------------
log("调用 topk_spreading_models.py ...")
subprocess.run([sys.executable, os.path.join(CODE, "topk_spreading_models.py")], check=True)

log("调用 param_sensitivity.py ...")
subprocess.run([sys.executable, os.path.join(CODE, "param_sensitivity.py")], check=True)

log("传播验证重跑完成。产出文件：")
log(f"  {RES}/sigma_real.csv")
log(f"  {RES}/tau_vs_sigma_real.csv")
log(f"  {RES}/spreading_significance.json")
log(f"  {RES}/top10_spreading_final.csv")
log(f"  {RES}/param_sensitivity.csv")
log("DONE.")
