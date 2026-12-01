# -*- coding: utf-8 -*-
"""
§5.4 传播模型验证 —— SIR 单模型 / 均匀感染概率扫描
=====================================================================
用户口径（2026-09-12 指令）：
    所有节点的感染概率统一设为 beta（与边权无关，即每条存在的有向边
    β_ij = beta），beta 依次取 0.01, 0.02, ..., 0.10，共 10 组独立实验。

其余条件与论文 §5.4 完全一致：
    gamma 负载异质（gamma0=0.1, lam=0.5）；T=25；seed_by_flow=True；
    固定种子 20260831；runs=40（论文原为 20，此处加倍降噪）。
    sigma_i = SIR 终态累计感染比例 C_i(T)，即论文的"传播能力"。

附加（补充对照，非用户指定区间）：BETAS_EXT 在疫情阈值附近
（beta_c ≈ gamma0/rho(A) ≈ 0.0016）取 7 个更小的值，用于判断
"阈值附近是否出现 OURS 领先的窗口"。仅在图上以浅色区分。

只做 SIR，不改论文、不改任何既有结果目录。产出到 results_sir_uniform/。

运行：D:/Python/Python310/python.exe code/run_sir_uniform.py
"""
import os
import sys
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          build_supra_real, supra_edges, bootstrap_tau,
                          permutation_test_tau)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "data", "results_sir_uniform")
os.makedirs(OUT, exist_ok=True)

T = 25              # 与论文 §5.4 一致
RUNS = 40           # 论文 20；加倍以降噪
SEED = 20260831     # 与论文 §5.4 一致的固定种子
GAMMA0, LAM = 0.1, 0.5
BETAS_MAIN = [round(0.01 * k, 2) for k in range(1, 11)]        # 0.01 ... 0.10（用户指定）
BETAS_EXT = [0.0005, 0.0010, 0.0016, 0.0020, 0.0030, 0.0050, 0.0075]  # 阈值附近补充


def tick(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ================================================================ 建网
tick("加载真实数据并构建共址耦合超图...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
supra = build_supra_real(graphs, couple)
nodes, idx, U, V, W = supra_edges(supra)
N = len(nodes)
lyr = np.array([n[1] for n in nodes])
is_intra = lyr[U] == lyr[V]
LAYERS = sorted(set(lyr))
code_of = np.array([n[0] for n in nodes])
tick(f"超图 {N} 节点 / 有向边 {len(U)}（层内 {int(is_intra.sum())}，层间 {int((~is_intra).sum())}）")

# ---------------- 负载、rho（OURS 判别轴）、层内邻接 ----------------
L_all = np.zeros(N); np.add.at(L_all, U, W)
adj = defaultdict(set)
for u, v, m in zip(U, V, is_intra):
    if m:
        adj[u].add(v); adj[v].add(u)
rho = np.array([L_all[i] / max(sum(L_all[j] for j in adj[i]), 1e-9) if adj[i] else 0.0
                for i in range(N)])

# ---------------- 邻接矩阵谱半径 + 理论阈值 ----------------
A = np.zeros((N, N))
np.add.at(A, (U, V), 1.0)
A = (A > 0).astype(float)
RHO_A = float(np.max(np.abs(np.linalg.eigvals(A))))
tick(f"邻接矩阵谱半径 rho(A) = {RHO_A:.4f}  →  均匀 beta 的疫情阈值 beta_c ≈ gamma0/rho(A) = {GAMMA0/RHO_A:.5f}")


def build_gamma():
    """与论文 §5.4 一致的负载异质恢复率。"""
    Ln = (L_all - L_all.min()) / (L_all.max() - L_all.min() + 1e-12)
    g = GAMMA0 * (1.0 - LAM * Ln) / (1.0 - LAM * float(Ln.mean()))
    return np.clip(g, 1e-4, 1.0)


G = build_gamma()
GAM_MEAN = float(G.mean())


# ================================================================ SIR 仿真
def sir_curve(P, seed, rng):
    """单种子 SIR，返回 C(t) = (R+I)/N，t = 0..T。恢复者本步即可愈。"""
    S = np.ones(N, bool); I = np.zeros(N, bool); R = np.zeros(N, bool)
    S[seed] = False; I[seed] = True
    cum = np.empty(T + 1)
    cum[0] = 1.0 / N
    for t in range(1, T + 1):
        act = I[U]
        if act.any():
            cand = V[act]
            hit = cand[rng.random(cand.size) < P[act]]
            if hit.size:
                new = hit[S[hit]]
                if new.size:
                    I[new] = True; S[new] = False
        ii = np.flatnonzero(I)
        if ii.size:
            rc = ii[rng.random(ii.size) < G[ii]]
            if rc.size:
                I[rc] = False; R[rc] = True
        cum[t] = (int(R.sum()) + int(I.sum())) / N
        if not I.any():
            cum[t:] = cum[t]
            break
    return cum


layer_of = {c: [l for l in LAYERS if (c, l) in supra] for c in china_nodes}
seed_w = {c: np.array([max(sum(d.get("weight", 0.0) for *_, d in supra.edges((c, l), data=True)),
                           1e-12) for l in layer_of[c]]) for c in china_nodes}


def simulate(P):
    """seed_by_flow=True：按各层副本的出边权和加权随机选层（与论文一致）。"""
    rng = np.random.default_rng(SEED)
    out = {}
    for c in china_nodes:
        lay = layer_of[c]
        if not lay:
            out[c] = np.zeros(T + 1); continue
        w = seed_w[c]
        acc = np.zeros(T + 1)
        for _ in range(RUNS):
            l = lay[rng.choice(len(lay), p=w / w.sum())]
            acc += sir_curve(P, idx[(c, l)], rng)
        out[c] = acc / RUNS
    return out


# ================================================================ 排名基准
with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
rank_df = scores.rank(ascending=False, method="average").reindex(china_nodes)
METHODS = [m for m in (["OURS"] + cfg["all_baselines"]) if m in rank_df.columns]
tick(f"方法 {len(METHODS)} 个；评估机场 {len(rank_df)} 个")

agg = pd.DataFrame({"code": code_of, "rho": rho, "load": L_all})
rho_cn = agg.groupby("code")["rho"].mean().reindex(china_nodes)
load_cn = agg.groupby("code")["load"].mean().reindex(china_nodes)


def order_topk(m, k=10):
    """确定性断路：先按方法秩升序，并列时按机场四字码字母序升序。"""
    return (rank_df[[m]].assign(_code=rank_df.index)
            .sort_values([m, "_code"], kind="mergesort").head(k).index.tolist())


# ================================================================ 主循环
sigma_tab, tau_tab, diag_rows, sig_rows, kcurve_rows = {}, {}, [], [], []
JOBS = [(b, "main") for b in BETAS_MAIN] + [(b, "ext") for b in BETAS_EXT]
for beta, grp in JOBS:
    tag = f"b{beta:g}"
    tick(f"--- beta = {beta:g}  [{grp}] ---")
    t0 = time.time()
    P = np.full(len(U), beta)                # 均匀感染概率（**逐边**常数，与边权无关）
    curves = simulate(P)

    sigma = pd.Series({c: float(curves[c][T]) for c in china_nodes})
    sigma_tab[tag] = sigma
    sig_rank = sigma.rank(ascending=False).reindex(rank_df.index)
    tv = pd.Series({m: kendalltau(rank_df[m], sig_rank).statistic for m in METHODS})
    tau_tab[tag] = tv

    if grp == "main":
        cdf = pd.DataFrame(curves).T
        cdf.columns = [f"t{t}" for t in range(T + 1)]
        cdf.to_csv(os.path.join(OUT, f"curves_beta{beta:.2f}.csv"), encoding="utf-8-sig")
        for m in METHODS:
            cu = cdf.loc[order_topk(m)].mean(axis=0).values
            for t, v in enumerate(cu):
                kcurve_rows.append({"beta": beta, "method": m, "t": t, "ratio": float(v)})

    # 理论 R0（含异质恢复）：K_ij = beta / gamma_j
    try:
        Kmat = np.zeros((N, N))
        Kmat[U, V] = beta / G[V]
        r0_het = float(np.max(np.abs(np.linalg.eigvals(Kmat))))
    except Exception:
        r0_het = float("nan")

    n_uniq = int(sigma.nunique())
    diag_rows.append({"group": grp, "beta": beta, "mean_sigma": sigma.mean(), "std_sigma": sigma.std(),
                      "iqr": sigma.quantile(.75) - sigma.quantile(.25), "n_unique": n_uniq,
                      "cv": sigma.std() / sigma.mean(),
                      "r0_spectral": beta * RHO_A, "r0_gamma_weighted": r0_het,
                      "corr_load": float(np.corrcoef(sigma.values, load_cn.values)[0, 1]),
                      "corr_rho": float(np.corrcoef(sigma.values, rho_cn.values)[0, 1])})

    base = tv.drop("OURS"); best = base.idxmax()
    mt, lo, hi = bootstrap_tau(rank_df["OURS"], sig_rank, n_boot=1000)
    _, _, dlt, p = permutation_test_tau(rank_df["OURS"], sig_rank, rank_df[best], n_perm=5000)
    sig_rows.append({"group": grp, "beta": beta, "tau_OURS": tv["OURS"],
                     "rank_OURS": int(tv.rank(ascending=False)["OURS"]),
                     "best_baseline": best, "tau_best": base[best], "delta_tau": dlt,
                     "bootstrap_lo": lo, "bootstrap_hi": hi, "p_value": p})

    tick(f"    sigma 均值 {sigma.mean():.4f} | 唯一值 {n_uniq} | R0={r0_het:.2f} "
         f"| OURS tau={tv['OURS']:.4f} (#{int(tv.rank(ascending=False)['OURS'])}) "
         f"| best={best} {base[best]:.4f} | p={p:.4f} | {time.time()-t0:.0f}s")

# ---------------- 输出 ----------------
sig_df = pd.DataFrame(sigma_tab).loc[china_nodes]
sig_df.to_csv(os.path.join(OUT, "sigma_by_beta.csv"), encoding="utf-8-sig", float_format="%.6f")
tau_df = pd.DataFrame(tau_tab).loc[METHODS]
tau_df.to_csv(os.path.join(OUT, "tau_by_beta.csv"), encoding="utf-8-sig", float_format="%.6f")
pd.DataFrame(diag_rows).to_csv(os.path.join(OUT, "diagnostics_by_beta.csv"), index=False,
                               encoding="utf-8-sig", float_format="%.6f")
pd.DataFrame(sig_rows).to_csv(os.path.join(OUT, "significance_by_beta.csv"), index=False,
                              encoding="utf-8-sig", float_format="%.6f")
if kcurve_rows:
    pd.DataFrame(kcurve_rows).to_csv(os.path.join(OUT, "topk10_curves_by_beta.csv"), index=False,
                                     encoding="utf-8-sig", float_format="%.6f")
with open(os.path.join(OUT, "meta_uniform.json"), "w", encoding="utf-8") as f:
    json.dump({"betas_main": BETAS_MAIN, "betas_ext": BETAS_EXT, "runs": RUNS, "T": T,
               "seed": SEED, "gamma0": GAMMA0, "lam": LAM, "rho_A": RHO_A,
               "beta_c": GAMMA0 / RHO_A, "n_nodes_supra": N, "n_china": len(china_nodes),
               "methods": METHODS}, f, ensure_ascii=False, indent=2)

tick("DONE")
print("\n" + "=" * 78)
print("各方法 Kendall tau（行 = 方法，列 = 感染概率 beta）")
print(tau_df.round(4).to_string())
print("\nsigma 诊断：")
print(pd.DataFrame(diag_rows).round(4).to_string(index=False))
print("\n显著性：")
print(pd.DataFrame(sig_rows).round(4).to_string(index=False))
