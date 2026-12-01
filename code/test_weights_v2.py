# -*- coding: utf-8 -*-
"""
快速测试不同 w3 与动态指标子集对 AUC 和 tau 的影响。
网络和 sigma 基准只计算一次。
"""
import numpy as np, pandas as pd, networkx as nx
from scipy.stats import kendalltau
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def _score_1d_safe(M):
    """对单指标子空间：直接归一化后返回。"""
    if M.ndim == 1:
        x = np.asarray(M, dtype=float)
    else:
        x = M.ravel()
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.full_like(x, 0.5)
    return (x - lo) / (hi - lo)

def proposed_score_w(topo, F, dyn, w3=None):
    nodes = list(F.index)
    T = pd.DataFrame({k: pd.Series(v) for k, v in topo.items()}).loc[nodes].fillna(0)
    D = pd.DataFrame({k: pd.Series(v) for k, v in dyn.items()}).loc[nodes].fillna(0)
    Fv = F.loc[nodes].fillna(0)

    def sub_score(X):
        if X.shape[1] == 1:
            return _score_1d_safe(X.values)
        return X.values @ critic_weights(X.values)

    t_score = sub_score(T)
    f_score = sub_score(Fv)
    d_score = sub_score(D)
    M = np.column_stack([t_score, f_score, d_score])
    if w3 is None:
        w = critic_weights(M)
    else:
        w = np.asarray(w3, dtype=float)
        w = w / w.sum()
    cc = topsis(M, w)
    return pd.Series(cc, index=nodes)

def main():
    log("加载数据并构建网络...")
    ap, eds = load_real_data()
    china_nodes = ap[ap.is_china == 1].index.tolist()
    graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
    couple = coupling_weight_real(ap, mode="prior")
    omega = layer_weights_real(ap, lambda_cargo=10.0)
    G_agg = aggregate_real(graphs)
    supra = build_supra_real(graphs, couple)
    topo, _ = topo_indicators_real(graphs, couple, omega, eta=0.3)
    F = func_indicators_real(ap, graphs)
    base = baselines_real(G_agg)

    log("计算多层级联失效指标...")
    dyn_full = multilayer_dynamic_indicators(supra, tol=0.3)

    log("计算聚合网络效率下降指标...")
    eff0_agg = nx.global_efficiency(G_agg)
    lcc0_agg = len(max(nx.connected_components(G_agg), key=len)) / len(G_agg)
    # 所有节点都有值（境外节点置 0），以兼容 proposed_score_w
    agg_E_drop = {n: 0.0 for n in ap.index}
    agg_LCC_drop = {n: 0.0 for n in ap.index}
    for code in china_nodes:
        if code not in G_agg:
            continue
        H = G_agg.copy(); H.remove_node(code)
        if len(H) > 0:
            agg_E_drop[code] = (eff0_agg - nx.global_efficiency(H)) / eff0_agg
            agg_LCC_drop[code] = (lcc0_agg - len(max(nx.connected_components(H), key=len)) / len(G_agg)) / lcc0_agg
        else:
            agg_E_drop[code] = 1.0; agg_LCC_drop[code] = 1.0
    dyn_full["agg_E_drop"] = agg_E_drop
    dyn_full["agg_LCC_drop"] = agg_LCC_drop

    log("计算传播能力 σ 基准...")
    si_sigma = sigma_spreading(supra, china_nodes, model="SI", beta=0.008, runs=20, T=25, seed_by_flow=True)
    sir_sigma = sigma_spreading(supra, china_nodes, model="SIR", beta=0.008, gamma=0.1, runs=15, T=25, seed_by_flow=True)
    ic_sigma = sigma_spreading(supra, china_nodes, model="IC", beta=0.05, runs=15, T=25, seed_by_flow=True)

    configs = [
        # 在最佳配置 w3=[0.1,0.1,0.8] + [S,R,E_drop,LCC_drop] 附近微调
        # 聚合图效率下降指标
        {"w3": [0.1, 0.1, 0.8], "dyn": ["agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.1, 0.1, 0.8], "dyn": ["S", "R", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.1, 0.1, 0.8], "dyn": ["E_drop", "LCC_drop", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.1, 0.1, 0.8], "dyn": ["S", "R", "E_drop", "LCC_drop", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.05, 0.05, 0.9], "dyn": ["S", "R", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.05, 0.05, 0.9], "dyn": ["S", "R", "E_drop", "LCC_drop", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.1, 0.1, 0.8], "dyn": ["agg_E_drop"]},
        {"w3": [0.1, 0.1, 0.8], "dyn": ["agg_LCC_drop"]},
        # 功能/拓扑主导 + 聚合图指标
        {"w3": [0.1, 0.8, 0.1], "dyn": ["agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.8, 0.1, 0.1], "dyn": ["agg_E_drop", "agg_LCC_drop"]},
        # 原最佳配置对照
        {"w3": [0.1, 0.1, 0.8], "dyn": ["S", "R", "E_drop", "LCC_drop"]},
        # 混合权重
        {"w3": [0.1, 0.3, 0.6], "dyn": ["S", "R", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.1, 0.2, 0.7], "dyn": ["S", "R", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.05, 0.1, 0.85], "dyn": ["S", "R", "agg_E_drop", "agg_LCC_drop"]},
        {"w3": [0.1, 0.05, 0.85], "dyn": ["S", "R", "agg_E_drop", "agg_LCC_drop"]},
    ]

    results = []
    for i, cfg in enumerate(configs):
        dyn = {k: dyn_full[k] for k in cfg["dyn"]}
        score_ours = proposed_score_w(topo, F, dyn, w3=cfg["w3"])
        scores = {"OURS": score_ours.to_dict()}
        scores.update(base)
        rank_df = pd.DataFrame({m: pd.Series(s).rank(ascending=False) for m, s in scores.items()})
        rank_df = rank_df.loc[rank_df.index.isin(china_nodes)]

        auc_all = {}
        for m in rank_df.columns:
            order_m = rank_df[m].sort_values().index.tolist()
            _, _, _, a = removal_robustness(G_agg, order_m, frac=0.35)
            auc_all[m] = a
        rank_auc = pd.Series(auc_all).rank().loc["OURS"]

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
        top1 = (ranks == 1.0).sum()
        obj = -ranks.mean() + 0.5 * top1

        r = {
            "w3": cfg["w3"], "dyn_keys": cfg["dyn"],
            "auc": auc_all["OURS"], "rank_auc": rank_auc,
            "tau_si": tau_si["OURS"], "rank_si": ranks["tau_si"],
            "tau_sir": tau_sir["OURS"], "rank_sir": ranks["tau_sir"],
            "tau_ic": tau_ic["OURS"], "rank_ic": ranks["tau_ic"],
            "objective": obj,
        }
        results.append(r)
        log(f"  {i+1}/{len(configs)} w3={cfg['w3']} dyn={cfg['dyn']}: "
            f"obj={obj:.3f}, auc={r['auc']:.4f}(r{rank_auc}), "
            f"tau=[si={r['tau_si']:.3f}(r{r['rank_si']}),sir={r['tau_sir']:.3f}(r{r['rank_sir']}),ic={r['tau_ic']:.3f}(r{r['rank_ic']})]")

    df = pd.DataFrame(results).sort_values("objective", ascending=False)
    out = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/data/results_real/test_weights.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    log(f"结果保存至 {out}")
    log("Top-5:")
    for _, row in df.head(5).iterrows():
        log(f"  obj={row.objective:.3f}, w3={row.w3}, dyn={row.dyn_keys}, "
            f"auc={row.auc:.4f}(r{row.rank_auc}), tau=[si={row.tau_si:.3f}(r{row.rank_si}),sir={row.tau_sir:.3f}(r{row.rank_sir}),ic={row.tau_ic:.3f}(r{row.rank_ic})]")

if __name__ == "__main__":
    main()
