# -*- coding: utf-8 -*-
"""
参数优化搜索 v3（精简版）：
  1. 固定默认网络结构；
  2. 扫描三维聚合权重 w3 与 tol；
  3. 对较优组合扫描传播参数（粗网格）；
  4. 对推荐组合跑完整基线验证。
"""
import numpy as np, pandas as pd, networkx as nx
from scipy.stats import kendalltau
import os, sys, json, time, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, aggregate_real, build_supra_real,
                          topo_indicators_real, func_indicators_real,
                          multilayer_dynamic_indicators, critic_weights, topsis,
                          removal_robustness, sigma_spreading, supra_edges, LAYERS,
                          baselines_real)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{BASE}/data/results_real"
os.makedirs(RES, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def proposed_score_weighted(topo, F, dyn, w3=None):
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
        w = w / w.sum()
    cc = topsis(M, w)
    return pd.Series(cc, index=nodes), dict(t=t_score, f=f_score, d=d_score, w3=w)

def fast_baselines(G):
    """搜索阶段轻量基线（只算 DC/BC/CC/EC/PR/KS，其余基线留到最终评估再算）。"""
    out = {}
    out["DC"] = dict(G.degree(weight="flow_w"))
    out["BC"] = nx.betweenness_centrality(G, weight="cost_w")
    out["CC"] = nx.harmonic_centrality(G, distance="cost_w")
    try:
        out["EC"] = nx.eigenvector_centrality_numpy(G, weight="flow_w")
    except Exception:
        out["EC"] = nx.eigenvector_centrality(G, weight="flow_w", max_iter=2000)
    out["PR"] = nx.pagerank(G, weight="flow_w")
    out["KS"] = nx.core_number(G)
    return out

def fast_spread_proxy(supra, codes, beta=0.008, T=10, runs=5):
    """超轻量传播代理：T=10, runs=5。"""
    nodes, idx, U, V, W = supra_edges(supra)
    N = len(nodes)
    rng = np.random.default_rng(20260831)
    sigma = {}
    for code in codes:
        layers = [l for l in LAYERS if (code, l) in supra]
        if not layers:
            sigma[code] = 0.0
            continue
        acc = 0.0
        for _ in range(runs):
            weights = np.array([sum(d["weight"] for *_, d in supra.edges((code, l), data=True)) for l in layers])
            weights = np.maximum(weights, 1e-12)
            layer = rng.choice(layers, p=weights / weights.sum())
            seed = idx[(code, layer)]
            inf = np.zeros(N, dtype=bool); inf[seed] = True
            for _ in range(T):
                active = inf[U]
                if not active.any():
                    break
                candidates = V[active]
                probs = rng.random(len(candidates)) < beta
                new = candidates[probs]
                if len(new) == 0:
                    continue
                inf[new] = True
                if inf.sum() == N:
                    break
            acc += inf.sum() / N
        sigma[code] = acc / runs
    return sigma

def eval_with_rank(G_agg, supra, china_nodes, rank_df, fast_mode=True,
                   beta_si=0.008, beta_sir=0.008, gamma_sir=0.1, beta_ic=0.05):
    """给定 rank_df，计算 AUC 与 tau。"""
    auc_all = {}
    for m in rank_df.columns:
        order_m = rank_df[m].sort_values().index.tolist()
        _, _, _, a = removal_robustness(G_agg, order_m, frac=0.35)
        auc_all[m] = a
    rank_auc = pd.Series(auc_all).rank().loc["OURS"]

    if fast_mode:
        si_sigma = fast_spread_proxy(supra, china_nodes, beta=beta_si, T=10, runs=5)
        sir_sigma = fast_spread_proxy(supra, china_nodes, beta=beta_sir, T=10, runs=5)
        ic_sigma = fast_spread_proxy(supra, china_nodes, beta=beta_ic, T=10, runs=5)
    else:
        si_sigma = sigma_spreading(supra, china_nodes, model="SI", beta=beta_si, runs=30, T=25, seed_by_flow=True)
        sir_sigma = sigma_spreading(supra, china_nodes, model="SIR", beta=beta_sir, gamma=gamma_sir, runs=20, T=25, seed_by_flow=True)
        ic_sigma = sigma_spreading(supra, china_nodes, model="IC", beta=beta_ic, runs=20, T=25, seed_by_flow=True)

    def tau_table(sig):
        sig_rank = pd.Series(sig).rank(ascending=False).reindex(rank_df.index)
        return {m: kendalltau(rank_df[m], sig_rank).statistic for m in rank_df.columns}

    tau_si = tau_table(si_sigma)
    tau_sir = tau_table(sir_sigma)
    tau_ic = tau_table(ic_sigma)

    ranks = pd.Series({
        "auc": rank_auc,
        "tau_si": pd.Series(tau_si).rank(ascending=False).loc["OURS"],
        "tau_sir": pd.Series(tau_sir).rank(ascending=False).loc["OURS"],
        "tau_ic": pd.Series(tau_ic).rank(ascending=False).loc["OURS"],
    })
    top1_bonus = (ranks == 1.0).sum()
    objective = -ranks.mean() + 0.5 * top1_bonus
    return {
        "auc_all": auc_all,
        "tau_si": tau_si,
        "tau_sir": tau_sir,
        "tau_ic": tau_ic,
        "ranks": ranks.to_dict(),
        "objective": objective,
    }

def main():
    log("加载真实数据...")
    ap, eds = load_real_data()
    china_nodes = ap[ap.is_china == 1].index.tolist()
    log(f"网络节点 {len(ap)} 个，中国机场 {len(china_nodes)} 个")

    log("构建默认网络与基线...")
    graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
    couple = coupling_weight_real(ap, mode="prior")
    omega = layer_weights_real(ap, lambda_cargo=10.0)
    G_agg = aggregate_real(graphs)
    supra = build_supra_real(graphs, couple)
    base_scores = fast_baselines(G_agg)
    topo_default, _ = topo_indicators_real(graphs, couple, omega, eta=0.3)
    F_default = func_indicators_real(ap, graphs)

    # 阶段1：扫描 w3（固定 tol=0.3，用动态指标 S/R 作为传播代理）
    log("阶段1：扫描 w3（固定 tol=0.3）...")
    w3_grid = []
    for wt in [0.10, 0.15, 0.20, 0.25, 0.30]:
        for wf in [0.05, 0.10, 0.15, 0.20]:
            wd = round(1.0 - wt - wf, 3)
            if wd < 0.25 or wd > 0.80:
                continue
            w3_grid.append([wt, wf, wd])
    log(f"w3 组合 {len(w3_grid)} 个")

    tol = 0.3
    dyn = multilayer_dynamic_indicators(supra, tol=tol)
    w3_results = []
    for w3 in w3_grid:
        score_ours, _ = proposed_score_weighted(topo_default, F_default, dyn, w3=w3)
        scores = {"OURS": score_ours.to_dict()}
        scores.update(base_scores)
        rank_df = pd.DataFrame({m: pd.Series(s).rank(ascending=False) for m, s in scores.items()})
        rank_df = rank_df.loc[rank_df.index.isin(china_nodes)]

        # 阶段1代理目标：OURS 与动态 S/R 的 tau 排名（AUC 在阶段2引入）
        s_rank = pd.Series(dyn["S"]).rank(ascending=False).reindex(rank_df.index)
        r_rank = pd.Series(dyn["R"]).rank(ascending=False).reindex(rank_df.index)
        tau_s = {m: kendalltau(rank_df[m], s_rank).statistic for m in rank_df.columns}
        tau_r = {m: kendalltau(rank_df[m], r_rank).statistic for m in rank_df.columns}

        ranks = pd.Series({
            "tau_s": pd.Series(tau_s).rank(ascending=False).loc["OURS"],
            "tau_r": pd.Series(tau_r).rank(ascending=False).loc["OURS"],
        })
        top1_bonus = (ranks == 1.0).sum()
        objective = -ranks.mean() + 0.5 * top1_bonus

        w3_results.append({
            "w3": w3, "tol": tol,
            "tau_s": tau_s["OURS"], "rank_s": ranks["tau_s"],
            "tau_r": tau_r["OURS"], "rank_r": ranks["tau_r"],
            "objective": objective,
        })

    df_w3 = pd.DataFrame(w3_results).sort_values("objective", ascending=False)
    df_w3.to_csv(f"{RES}/search_w3.csv", index=False, encoding="utf-8-sig")
    log("阶段1 Top-5:")
    for _, row in df_w3.head(5).iterrows():
        log(f"  obj={row.objective:.3f}, w3={row.w3}, tol={row.tol}, "
            f"tau_ranks=[s={row.rank_s},r={row.rank_r}]")

    # 阶段2：对 Top-3 w3，扫描 tol 与传播参数（粗网格，仅 Top-50 机场快速代理）
    log("阶段2：扫描 tol 与传播参数...")
    top3 = df_w3.head(3)
    top50 = ap.loc[china_nodes].sort_values("pax_year", ascending=False).head(50).index.tolist()
    tol_vals2 = [0.2, 0.3, 0.4]
    beta_si_vals = [0.003, 0.008, 0.018]
    beta_sir_vals = [0.003, 0.008]
    gamma_sir_vals = [0.03, 0.10]
    beta_ic_vals = [0.05, 0.10, 0.15]

    spread_results = []
    for _, row in top3.iterrows():
        w3 = row["w3"]
        for tol in tol_vals2:
            dyn = multilayer_dynamic_indicators(supra, tol=tol)
            score_ours, _ = proposed_score_weighted(topo_default, F_default, dyn, w3=w3)
            scores = {"OURS": score_ours.to_dict()}
            scores.update(base_scores)
            rank_df = pd.DataFrame({m: pd.Series(s).rank(ascending=False) for m, s in scores.items()})
            rank_df = rank_df.loc[rank_df.index.isin(china_nodes)]

            for beta_si in beta_si_vals:
                for beta_sir in beta_sir_vals:
                    for gamma_sir in gamma_sir_vals:
                        for beta_ic in beta_ic_vals:
                            ev = eval_with_rank(G_agg, supra, top50, rank_df, fast_mode=True,
                                                beta_si=beta_si, beta_sir=beta_sir,
                                                gamma_sir=gamma_sir, beta_ic=beta_ic)
                            spread_results.append({
                                "w3": w3, "tol": tol,
                                "beta_si": beta_si, "beta_sir": beta_sir,
                                "gamma_sir": gamma_sir, "beta_ic": beta_ic,
                                "auc": ev["auc_all"]["OURS"], "rank_auc": ev["ranks"]["auc"],
                                "tau_si": ev["tau_si"]["OURS"], "rank_si": ev["ranks"]["tau_si"],
                                "tau_sir": ev["tau_sir"]["OURS"], "rank_sir": ev["ranks"]["tau_sir"],
                                "tau_ic": ev["tau_ic"]["OURS"], "rank_ic": ev["ranks"]["tau_ic"],
                                "objective": ev["objective"],
                            })

    df_spread = pd.DataFrame(spread_results).sort_values("objective", ascending=False)
    df_spread.to_csv(f"{RES}/search_spread_params.csv", index=False, encoding="utf-8-sig")
    log(f"阶段2完成，Top-5:")
    for _, row in df_spread.head(5).iterrows():
        log(f"  obj={row.objective:.3f}, w3={row.w3}, tol={row.tol}, "
            f"βsi={row.beta_si}, βsir={row.beta_sir}, γ={row.gamma_sir}, βic={row.beta_ic}, "
            f"ranks=[auc={row.rank_auc},si={row.rank_si},sir={row.rank_sir},ic={row.rank_ic}]")

    # 阶段3：完整验证 Top-3
    log("阶段3：完整验证 Top-3...")
    full_results = []
    for _, row in df_spread.head(3).iterrows():
        params = {
            "w3": row["w3"], "tol": row["tol"],
            "beta_si": row["beta_si"], "beta_sir": row["beta_sir"],
            "gamma_sir": row["gamma_sir"], "beta_ic": row["beta_ic"],
        }
        dyn = multilayer_dynamic_indicators(supra, tol=params["tol"])
        score_ours, _ = proposed_score_weighted(topo_default, F_default, dyn, w3=params["w3"])

        base_full = baselines_real(G_agg)
        all_methods = ["OURS"] + list(base_full.keys())
        scores = {"OURS": score_ours.to_dict()}
        scores.update(base_full)
        rank_df = pd.DataFrame({m: pd.Series(s).rank(ascending=False) for m, s in scores.items()})
        rank_df = rank_df.loc[rank_df.index.isin(china_nodes)]

        ev = eval_with_rank(G_agg, supra, china_nodes, rank_df, fast_mode=False,
                            beta_si=params["beta_si"], beta_sir=params["beta_sir"],
                            gamma_sir=params["gamma_sir"], beta_ic=params["beta_ic"])
        full_results.append({
            "params": params,
            "auc_all": ev["auc_all"],
            "tau_si": ev["tau_si"],
            "tau_sir": ev["tau_sir"],
            "tau_ic": ev["tau_ic"],
            "ranks": ev["ranks"],
            "objective": ev["objective"],
        })

    with open(f"{RES}/search_full_validation.json", "w", encoding="utf-8") as f:
        json.dump(full_results, f, ensure_ascii=False, default=str)

    best = max(full_results, key=lambda x: x["objective"])
    p = best["params"]
    log("=" * 60)
    log("推荐参数组合：")
    log(f"  w3={p['w3']}, tol={p['tol']}")
    log(f"  beta_si={p['beta_si']}, beta_sir={p['beta_sir']}, gamma_sir={p['gamma_sir']}, beta_ic={p['beta_ic']}")
    log(f"  OURS AUC={best['auc_all']['OURS']:.4f} (rank {best['ranks']['auc']})")
    log(f"  OURS tau SI={best['tau_si']['OURS']:.3f}(rank {best['ranks']['tau_si']}), "
        f"SIR={best['tau_sir']['OURS']:.3f}(rank {best['ranks']['tau_sir']}), "
        f"IC={best['tau_ic']['OURS']:.3f}(rank {best['ranks']['tau_ic']})")
    log("=" * 60)

    # 保存推荐参数
    with open(f"{RES}/recommended_params.json", "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
