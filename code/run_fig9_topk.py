# -*- coding: utf-8 -*-
"""
§5.4 补充对比实验 B —— top-K 节点的平均感染规模
=====================================================================
复刻参考文献 topsis.pdf（Y. Du et al., Chaos Solitons Fractals 169 (2023)
113310）第 4.6 节 "Relationship of proposed method with other centrality
measures" 中 Fig.9 的实验。

原文口径（含图注）：
    "According to the proposed method and other centrality measures, the
     top-K nodes' average number of infected nodes are shown in Fig. 9. The
     average number of infected nodes by the top-K nodes should be
     decreasing with the increasing of K, which means that the simulation
     line of a good centrality measure should be downward sloping."
    Fig.9 图注："The average number of infected nodes F(t) (t=10) by the
     top-K nodes as ranked by the proposed method and other centrality
     measures. Over 1000 implementations were averaged out to obtain the
     results."

落地口径：
    F_m(K) = (1/K) · Σ_{i ∈ topK_m} F_i(t=10)，
    其中 F_i(t) = 以节点 i 为**唯一初始感染源**的 SIR 仿真中 t 时刻的
    累计感染节点数（含已恢复），对所有实现取平均。
    x 轴 = K（1..30），y 轴 = 平均感染节点数。

    注意：F_m(K) 只有在"方法排序与真实影响力一致"时才是单调下降的
    —— 若方法的排序与影响力无关，其游动平均可以在某些 K 处回升。
    因此本实验同时统计单调性（Kendall τ(F_m(K), K)）与总落差。

传播口径（与上一轮 uniform 实验完全一致）：
    SIR 单模型；**所有节点统一感染概率 β，逐边常数、与边权无关**；
    γ 负载异质（γ0=0.1, λ=0.5）；T=25；按层出边权随机选层；
    固定种子 20260831。

    ★ 主口径 β = 0.10（用户指定）。但本网络谱半径 ρ(A)=63.64、阈值
      β_c≈0.0016，β=0.10 时 R0≈78，t=10 已高度饱和（平均约 500/821
      个节点被感染），方法间 top-K 均值差异只有 1~2 个节点，**落在
      40 次重复的噪声之内**。故主口径提高到 600 次重复，并另设
      β = 0.05 / 0.03 / 0.02 三档作为"未饱和区"的对照面板（各 200 次）。

只读既有结果 + 新仿真，不改论文、不改任何既有结果目录。
产出到 results_fig3_fig9/。

运行：D:/Python/Python310/python.exe code/run_fig9_topk.py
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
                          build_supra_real, supra_edges)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
UNI = os.path.join(BASE, "data", "results_sir_uniform")
OUT = os.path.join(BASE, "data", "results_fig3_fig9")
os.makedirs(OUT, exist_ok=True)

T = 25
SEED = 20260831
GAMMA0, LAM = 0.1, 0.5
CONFIGS = [(0.10, 600), (0.05, 100), (0.03, 100), (0.02, 100)]   # (beta, runs)
T_EVAL = 10          # 论文 Fig.9 的评价时刻
T_EXTRA = [5, 15, 25]
KMAX = 30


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
LAYERS = sorted(set(lyr))
code_of = np.array([n[0] for n in nodes])
tick(f"超图 {N} 节点 / 有向边 {len(U)}")

L_all = np.zeros(N); np.add.at(L_all, U, W)
Ln = (L_all - L_all.min()) / (L_all.max() - L_all.min() + 1e-12)
G = np.clip(GAMMA0 * (1.0 - LAM * Ln) / (1.0 - LAM * float(Ln.mean())), 1e-4, 1.0)
tick(f"γ 均值 {G.mean():.4f}")


def sir_curve(P, seed_node, rng):
    """单种子 SIR，返回 C(t) = (R+I)/N，t = 0..T。"""
    S = np.ones(N, bool); I = np.zeros(N, bool); R = np.zeros(N, bool)
    S[seed_node] = False; I[seed_node] = True
    cum = np.empty(T + 1); cum[0] = 1.0 / N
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
            cum[t:] = cum[t]; break
    return cum


layer_of = {c: [l for l in LAYERS if (c, l) in supra] for c in china_nodes}
seed_w = {c: np.array([max(sum(d.get("weight", 0.0) for *_, d in supra.edges((c, l), data=True)),
                           1e-12) for l in layer_of[c]]) for c in china_nodes}


def simulate(P, runs):
    rng = np.random.default_rng(SEED)
    out = {}
    for c in china_nodes:
        lay = layer_of[c]
        if not lay:
            out[c] = np.zeros(T + 1); continue
        w = seed_w[c]
        acc = np.zeros(T + 1)
        for _ in range(runs):
            l = lay[rng.choice(len(lay), p=w / w.sum())]
            acc += sir_curve(P, idx[(c, l)], rng)
        out[c] = acc / runs
    return out


# ================================================================ 打分与切面
scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
METHODS = [m for m in (["OURS"] + cfg["all_baselines"]) if m in scores.columns]

sub = ap.loc[china_nodes]
SCOPES = {
    "ALL267":  china_nodes,
    "CN_INT":  sub.index[sub.in_int == 1].tolist(),
    "CN_CARGO": sub.index[sub.in_cargo == 1].tolist(),
}


def topk(m, scope_nodes, k):
    """方法 m 在 scope 内的前 k 名（并列按机场四字码升序，确定性）。"""
    s = scores.loc[scope_nodes, m]
    return s.sort_values(ascending=False, kind="mergesort").head(k).index.tolist()


# ================================================================ 主循环
ticks = {t: f"t{t}" for t in [T_EVAL] + T_EXTRA}
rows = []
summary = []

# 断点续算：曲线文件已存在且重复次数一致时跳过仿真
CURVE_INFO = os.path.join(OUT, "curves_runs.json")
try:
    with open(CURVE_INFO, "r", encoding="utf-8") as f:
        _done = json.load(f)
except Exception:
    _done = {}

for beta, runs in CONFIGS:
    cf = os.path.join(OUT, f"curves_beta{beta:.2f}.csv")
    key = f"{beta:.2f}"
    t0 = time.time()
    if _done.get(key) == runs and os.path.exists(cf):
        tick(f"--- beta = {beta:g} 复用已有曲线（runs={runs}）---")
        cdf = pd.read_csv(cf, index_col=0)
        cdf.columns = [f"t{t}" for t in range(T + 1)]
    else:
        tick(f"--- beta = {beta:g} (runs={runs}) ---")
        P = np.full(len(U), beta)
        curves = simulate(P, runs)
        cdf = pd.DataFrame(curves).T
        cdf.columns = [f"t{t}" for t in range(T + 1)]
        cdf.to_csv(cf, encoding="utf-8-sig", float_format="%.6f")
        _done[key] = runs
        with open(CURVE_INFO, "w", encoding="utf-8") as f:
            json.dump(_done, f, ensure_ascii=False, indent=2)

    F = {f"t{t}": cdf[f"t{t}"].values * N for t in [T_EVAL] + T_EXTRA}
    Fit = pd.DataFrame(F, index=cdf.index)

    for sc, snodes in SCOPES.items():
        for m in METHODS:
            for k in range(1, min(KMAX, len(snodes)) + 1):
                nd = topk(m, snodes, k)
                rec = {"beta": beta, "scope": sc, "method": m, "K": k, "n_scope": len(snodes)}
                for t in [T_EVAL] + T_EXTRA:
                    rec[f"F_t{t}"] = float(Fit.loc[nd, f"t{t}"].mean())
                rows.append(rec)

            ndk = topk(m, snodes, min(KMAX, len(snodes)))
            seq = np.array([Fit.loc[topk(m, snodes, k), f"t{T_EVAL}"].mean()
                            for k in range(1, min(KMAX, len(snodes)) + 1)])
            kk = np.arange(1, len(seq) + 1)
            d = np.diff(seq)
            summary.append({
                "beta": beta, "scope": sc, "method": m, "runs": runs,
                "F1": float(seq[0]), "F5": float(seq[min(4, len(seq) - 1)]),
                "F10": float(seq[min(9, len(seq) - 1)]),
                "F30": float(seq[-1]),
                "total_drop": float(seq[0] - seq[-1]),
                "rel_drop": float((seq[0] - seq[-1]) / seq[0]),
                "kendall_K": float(kendalltau(seq, kk).statistic),   # 应为 -1（严格下降）
                "n_up": int((d > 1e-9).sum()),                        # 回升次数
                "n_flat": int((np.abs(d) <= 1e-9).sum()),
            })
    tick(f"    beta={beta:g} 完成，{time.time()-t0:.0f}s")

tk = pd.DataFrame(rows)
tk.to_csv(os.path.join(OUT, "topk_infected_by_K.csv"), index=False, encoding="utf-8-sig",
          float_format="%.6f")
sm = pd.DataFrame(summary)
sm.to_csv(os.path.join(OUT, "topk_slope_metrics.csv"), index=False, encoding="utf-8-sig",
          float_format="%.6f")

with open(os.path.join(OUT, "meta_fig9.json"), "w", encoding="utf-8") as f:
    json.dump({"configs": CONFIGS, "T": T, "t_eval": T_EVAL, "t_extra": T_EXTRA,
               "Kmax": KMAX, "seed": SEED, "gamma0": GAMMA0, "lam": LAM,
               "n_supra": N, "methods": METHODS,
               "scopes": {k: len(v) for k, v in SCOPES.items()},
               "beta_mode": "uniform per-edge constant"},
              f, ensure_ascii=False, indent=2)

pd.set_option("display.width", 220)
for beta, runs in CONFIGS:
    print(f"\n===== beta = {beta:g} (runs={runs})  scope=ALL267  F(t=10) =====")
    d = sm[(sm.beta == beta) & (sm.scope == "ALL267")].set_index("method")
    print(d[["F1", "F10", "F30", "total_drop", "rel_drop", "kendall_K", "n_up"]]
          .reindex(METHODS).round(3).to_string())
tick("DONE")
