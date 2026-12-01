# -*- coding: utf-8 -*-
"""
快速参数搜索：
  1. 固定 epsilon=0.3 的动态指标（只计算一次），专注搜索最终三维权重 w3、层权重 lambda、耦合融合系数 eta；
  2. 快速评估通用移除 AUC；
  3. 对 AUC 最优参数组合，系统扫描传播模型参数。
"""
import numpy as np, pandas as pd, networkx as nx
import os, sys, json, time
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{BASE}/data/results_real"
os.makedirs(RES, exist_ok=True)

log = []
def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    log.append(f"{time.strftime('%H:%M:%S')} {msg}")

# ---------------- 加载数据 ----------------
tick("加载真实数据...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
F = func_indicators_real(ap, graphs)

# 预计算基线方法排名
tick("预计算基线方法...")
base_scores = baselines_real(G_agg)
base_ranks = {m: pd.Series(s).loc[china_nodes].rank(ascending=False) for m, s in base_scores.items()}

# ---------------- 可自定义 w3 的评分函数 ----------------
def proposed_score_w3(topo, F, dyn, w3=None):
    nodes = list(F.index)
    T = pd.DataFrame({k: pd.Series(v) for k, v in topo.items()}).loc[nodes].fillna(0)
    D = pd.DataFrame({k: pd.Series(v) for k, v in dyn.items()}).loc[nodes].fillna(0)
    Fv = F.loc[nodes].fillna(0)
    t_score = T.values @ critic_weights(T.values)
    f_score = Fv.values @ critic_weights(Fv.values)
    d_score = D.values @ critic_weights(D.values)
    M = np.column_stack([t_score, f_score, d_score])
    if w3 is None:
        w = critic_weights(M)
    else:
        w = np.asarray(w3, dtype=float)
        w /= w.sum()
    cc = topsis(M, w)
    return pd.Series(cc, index=nodes), dict(t=t_score, f=f_score, d=d_score, w3=w)

# ---------------- 传播评估 ----------------
def evaluate_spreading(score_ours, supra, base_ranks, beta_si=0.008, beta_sir=0.008, gamma_sir=0.1, beta_ic=0.05, runs=40):
    our_rank = score_ours.loc[china_nodes].rank(ascending=False)

    def best_tau(sigma_dict):
        sig_rank = pd.Series(sigma_dict).rank(ascending=False)
        tau_ours = kendalltau(our_rank, sig_rank.reindex(our_rank.index)).statistic
        base_taus = {m: kendalltau(base_ranks[m], sig_rank.reindex(base_ranks[m].index)).statistic for m in base_ranks}
        best_base = max(base_taus, key=base_taus.get)
        return tau_ours, best_base, base_taus[best_base]

    si_sigma = sigma_spreading(supra, china_nodes, model="SI", beta=beta_si, runs=runs, T=25, seed_by_flow=True)
    tau_si, best_si, tau_best_si = best_tau(si_sigma)

    sir_sigma = sigma_spreading(supra, china_nodes, model="SIR", beta=beta_sir, gamma=gamma_sir, runs=runs, T=25, seed_by_flow=True)
    tau_sir, best_sir, tau_best_sir = best_tau(sir_sigma)

    ic_sigma = sigma_spreading(supra, china_nodes, model="IC", beta=beta_ic, runs=runs, T=25, seed_by_flow=True)
    tau_ic, best_ic, tau_best_ic = best_tau(ic_sigma)

    top10 = our_rank.nsmallest(10).index.tolist()
    si_final = sigma_spreading(supra, top10, model="SI", beta=beta_si, runs=runs, T=25, seed_by_flow=True)
    si_final_mean = np.mean(list(si_final.values())) if si_final else 0.0

    return {
        "tau_si": tau_si, "best_base_si": best_si, "tau_best_si": tau_best_si,
        "tau_sir": tau_sir, "best_base_sir": best_sir, "tau_best_sir": tau_best_sir,
        "tau_ic": tau_ic, "best_base_ic": best_ic, "tau_best_ic": tau_best_ic,
        "si_final_mean": si_final_mean,
    }

# ---------------- 第一阶段：快速 AUC 搜索 ----------------
tick("计算固定 epsilon=0.3 的动态指标...")
dyn = multilayer_dynamic_indicators(supra, tol=0.3)

tick("第一阶段：扫描 w3 / lambda / eta 对通用移除 AUC 的影响...")
auc_records = []
for lam in [5.0, 7.5, 10.0, 12.5, 15.0]:
    omega = layer_weights_real(ap, lambda_cargo=lam)
    for eta in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        topo, _ = topo_indicators_real(graphs, couple, omega, eta=eta)
        for w3 in [None,
                   [0.35, 0.25, 0.40],
                   [0.30, 0.20, 0.50],
                   [0.25, 0.20, 0.55],
                   [0.20, 0.20, 0.60],
                   [0.15, 0.20, 0.65],
                   [0.15, 0.15, 0.70],
                   [0.10, 0.15, 0.75],
                   [0.10, 0.10, 0.80]]:
            score_ours, detail = proposed_score_w3(topo, F, dyn, w3=w3)
            order = score_ours.loc[china_nodes].sort_values(ascending=False).index.tolist()
            _, _, _, auc = removal_robustness(G_agg, order, frac=0.35)
            auc_records.append({
                "lambda_cargo": lam, "eta": eta, "epsilon": 0.3,
                "w3": str(w3),
                "w3_t": detail["w3"][0], "w3_f": detail["w3"][1], "w3_d": detail["w3"][2],
                "auc": auc,
            })

auc_df = pd.DataFrame(auc_records)
auc_df.to_csv(f"{RES}/parameter_search_auc_fast.csv", index=False, encoding="utf-8-sig")
tick(f"AUC 扫描完成，共 {len(auc_df)} 组参数")

# 输出 AUC 最优前几名
tick("AUC 最优 Top-10:")
for _, r in auc_df.nsmallest(10, "auc").iterrows():
    tick(f"  AUC={r['auc']:.4f} λ={r['lambda_cargo']} η={r['eta']} w3={r['w3']}")

# ---------------- 第二阶段：传播参数扫描 ----------------
tick("第二阶段：对 AUC 最优参数运行传播模型...")
top_n = 4
top_configs = auc_df.nsmallest(top_n, "auc").to_dict("records")
# 加入 CRITIC 自动权重作为对照
baseline_row = auc_df[(auc_df["lambda_cargo"]==10.0) & (auc_df["eta"]==0.3) & (auc_df["w3"]=="None")]
if not baseline_row.empty:
    top_configs.append(baseline_row.iloc[0].to_dict())

# 传播参数网格（控制总量）
beta_si_vals = [0.005, 0.008, 0.012, 0.020]
beta_sir_vals = [0.005, 0.008, 0.012]
gamma_sir_vals = [0.05, 0.10, 0.20]
beta_ic_vals = [0.03, 0.05, 0.08, 0.12]

full_records = []
for cfg in top_configs:
    lam, eta = cfg["lambda_cargo"], cfg["eta"]
    w3_str = cfg["w3"]
    w3 = None if w3_str == "None" else [float(x) for x in w3_str.strip("[]").split(",")]
    omega = layer_weights_real(ap, lambda_cargo=lam)
    topo, _ = topo_indicators_real(graphs, couple, omega, eta=eta)
    score_ours, detail = proposed_score_w3(topo, F, dyn, w3=w3)
    base_rec = {
        "lambda_cargo": lam, "eta": eta, "epsilon": 0.3, "w3": w3_str,
        "w3_t": detail["w3"][0], "w3_f": detail["w3"][1], "w3_d": detail["w3"][2],
        "auc": cfg["auc"],
    }

    # SI 扫描
    for b in beta_si_vals:
        tick(f"SI β={b} λ={lam} η={eta} w3={w3_str}")
        ev = evaluate_spreading(score_ours, supra, base_ranks, beta_si=b, beta_sir=0.008, gamma_sir=0.1, beta_ic=0.05, runs=40)
        full_records.append({**base_rec, "model": "SI", "beta": b, "gamma": None, **ev})

    # SIR 扫描
    for b in beta_sir_vals:
        for g in gamma_sir_vals:
            tick(f"SIR β={b} γ={g} λ={lam} η={eta} w3={w3_str}")
            ev = evaluate_spreading(score_ours, supra, base_ranks, beta_si=0.008, beta_sir=b, gamma_sir=g, beta_ic=0.05, runs=40)
            full_records.append({**base_rec, "model": "SIR", "beta": b, "gamma": g, **ev})

    # IC 扫描
    for b in beta_ic_vals:
        tick(f"IC β={b} λ={lam} η={eta} w3={w3_str}")
        ev = evaluate_spreading(score_ours, supra, base_ranks, beta_si=0.008, beta_sir=0.008, gamma_sir=0.1, beta_ic=b, runs=40)
        full_records.append({**base_rec, "model": "IC", "beta": b, "gamma": None, **ev})

full_df = pd.DataFrame(full_records)
full_df.to_csv(f"{RES}/parameter_search_full_fast.csv", index=False, encoding="utf-8-sig")

# ---------------- 汇总 ----------------
tick("汇总最优参数...")
summary = {}

# 按模型分组找最优
for model in ["SI", "SIR", "IC"]:
    sub = full_df[full_df["model"] == model]
    best = sub.loc[sub["tau_si" if model=="SI" else ("tau_sir" if model=="SIR" else "tau_ic")].idxmax()]
    summary[f"best_{model.lower()}"] = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in best.to_dict().items()}

# 通用移除 AUC 最优
best_auc = auc_df.loc[auc_df["auc"].idxmin()]
summary["best_auc"] = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in best_auc.to_dict().items()}

# 显著优势统计（以 tau 差距 > 0.03 作为“明显优势”，> 0.05 作为“显著优势”）
for model, tau_col in [("SI","tau_si"), ("SIR","tau_sir"), ("IC","tau_ic")]:
    sub = full_df[full_df["model"]==model]
    summary[f"{model}_ours_better_count"] = int((sub[tau_col] > sub[f"tau_best_{model.lower()}"]).sum())
    summary[f"{model}_significant_count_0.03"] = int((sub[tau_col] > sub[f"tau_best_{model.lower()}"] + 0.03).sum())
    summary[f"{model}_significant_count_0.05"] = int((sub[tau_col] > sub[f"tau_best_{model.lower()}"] + 0.05).sum())
    # 最大领先幅度
    summary[f"{model}_max_lead"] = float((sub[tau_col] - sub[f"tau_best_{model.lower()}"]).max())

with open(f"{RES}/parameter_search_summary_fast.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

tick(f"最优 AUC: {summary['best_auc']['auc']:.4f} @ λ={summary['best_auc']['lambda_cargo']} η={summary['best_auc']['eta']} w3={summary['best_auc']['w3']}")
tick(f"最优 SI τ: {summary['best_si']['tau_si']:.3f} vs {summary['best_si']['best_base_si']}={summary['best_si']['tau_best_si']:.3f} @ β={summary['best_si']['beta']}")
tick(f"最优 SIR τ: {summary['best_sir']['tau_sir']:.3f} vs {summary['best_sir']['best_base_sir']}={summary['best_sir']['tau_best_sir']:.3f} @ β={summary['best_sir']['beta']} γ={summary['best_sir']['gamma']}")
tick(f"最优 IC τ: {summary['best_ic']['tau_ic']:.3f} vs {summary['best_ic']['best_base_ic']}={summary['best_ic']['tau_best_ic']:.3f} @ β={summary['best_ic']['beta']}")
tick("显著优势统计: " + json.dumps({k: summary[k] for k in summary if "significant" in k or "max_lead" in k or "better_count" in k}, ensure_ascii=False))

with open(f"{RES}/parameter_search_log_fast.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log))

tick("ALL DONE. 结果保存于 results_real/parameter_search_auc_fast.csv, parameter_search_full_fast.csv, parameter_search_summary_fast.json")
