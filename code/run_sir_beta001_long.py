# -*- coding: utf-8 -*-
"""
§5.4.2 专用补充实验 —— β = 0.01、长时程 T = 200 的单种子 SIR 仿真
=====================================================================================
作者 2026-09-16 指令：§5.4.2 取感染概率 β = 0.01、传播时间 t = 200。

动机（数据依据，不是假设）：`run_sir_uniform.py` 的 10 组扫描用的是 T = 25。
在 β = 0.01 这一设定下，T = 25 远未饱和 —— 全网 267 个单种子曲线的平均终态
感染比例仅约 10%，且 266/267 条曲线在第 25 步仍在上升。也就是说：
    · 该设定下 R0 只是略高于阈值（典型节点的出度 × β / γ 量级约 1.6），
      传播时间尺度远长于 T = 25，原有数据无法呈现完整传播进程；
    · 因此需要一次**独立的长时程仿真**，而不是对既有曲线做截取或外推。

本脚本与 `run_sir_uniform.py` 的关系：
    · 建网（层构建 / 共址耦合 / 超图）、rho 判别轴、负载异质恢复率 gamma、
      seed_by_flow 选层规则、sir_curve 更新规则、随机种子、重复次数
      —— **逐字一致**，保证与论文 §5.4 其余实验同一动力学口径；
    · 仅有两点不同：BETA 固定为 0.01、T 延长为 200。
    · 由于 T 变化会改变共享 RNG 的抽取序列，本实验的 t <= 25 段与
      curves_beta0.01.csv **不应期望逐点相等**（同一模型、同一参数、不同随机实现）。
      两者的统计量（均值/分位）应接近，脚本会打印对照供人工核对。

产出（results_sir_uniform/）：
    curves_beta0.01_T200.csv    267 机场 × 201 时间步的单种子 SIR 累计感染比例
    meta_beta0.01_T200.json     全部实验元数据（含 rho_A / beta_c / R0 诊断）

运行：
    D:/Python/Python310/python.exe code/run_sir_beta001_long.py            # 全量 267 机场
    D:/Python/Python310/python.exe code/run_sir_beta001_long.py --probe 6  # 计时探针
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          build_supra_real, supra_edges)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "data", "results_sir_uniform")
os.makedirs(OUT, exist_ok=True)

BETA = 0.01
T = 200
RUNS = 40
SEED = 20260831
GAMMA0, LAM = 0.1, 0.5


def tick(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ================================================================ 建网（与 run_sir_uniform.py 同）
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

L_all = np.zeros(N)
np.add.at(L_all, U, W)
adj = {}
for u, v, m in zip(U, V, is_intra):
    if m:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
rho = np.array([L_all[i] / max(sum(L_all[j] for j in adj.get(i, ())), 1e-9)
                if adj.get(i) else 0.0 for i in range(N)])

A = np.zeros((N, N))
np.add.at(A, (U, V), 1.0)
A = (A > 0).astype(float)
RHO_A = float(np.max(np.abs(np.linalg.eigvals(A))))
BETA_C = GAMMA0 / RHO_A
tick(f"邻接矩阵谱半径 rho(A) = {RHO_A:.4f}  →  疫情阈值 beta_c ≈ {BETA_C:.5f}  "
     f"（本实验 beta = {BETA} 为该阈值的 {BETA / BETA_C:.1f} 倍）")


def build_gamma():
    Ln = (L_all - L_all.min()) / (L_all.max() - L_all.min() + 1e-12)
    g = GAMMA0 * (1.0 - LAM * Ln) / (1.0 - LAM * float(Ln.mean()))
    return np.clip(g, 1e-4, 1.0)


G = build_gamma()


# ================================================================ SIR（与 run_sir_uniform.py 逐字一致）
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

P = np.full(len(U), BETA)
rng = np.random.default_rng(SEED)


def simulate(todo, tag=""):
    """seed_by_flow=True：按各层副本的出边权和加权随机选层（与论文一致）。"""
    out, t0, last = {}, time.time(), time.time()
    for n_done, c in enumerate(todo, 1):
        lay = layer_of[c]
        if not lay:
            out[c] = np.zeros(T + 1); continue
        w = seed_w[c]
        acc = np.zeros(T + 1)
        for _ in range(RUNS):
            l = lay[rng.choice(len(lay), p=w / w.sum())]
            acc += sir_curve(P, idx[(c, l)], rng)
        out[c] = acc / RUNS
        if n_done % 10 == 0 or n_done == len(todo):
            el = time.time() - t0
            eta = el / n_done * (len(todo) - n_done)
            tick(f"    {tag}{n_done}/{len(todo)}  已用 {el:.0f}s  预计剩余 {eta:.0f}s")
    return out


# ================================================================ 计时探针
if "--probe" in sys.argv:
    k = int(sys.argv[sys.argv.index("--probe") + 1])
    probe = china_nodes[:k]
    t0 = time.time()
    _ = simulate(probe, tag="probe ")
    el = time.time() - t0
    print(f"\n探针：{k} 个机场 × {RUNS} 次 × T={T} 用 {el:.1f}s")
    print(f"全量 {len(china_nodes)} 个机场预计 {el / k * len(china_nodes):.0f}s "
          f"（约 {el / k * len(china_nodes) / 60:.1f} 分钟）")
    sys.exit(0)

# ================================================================ 全量
tick(f"开始全量仿真：{len(china_nodes)} 机场 × {RUNS} 次 × T={T}，beta={BETA}")
t_start = time.time()
curves = simulate(china_nodes)
tick(f"仿真完成，用时 {time.time() - t_start:.0f}s")

cdf = pd.DataFrame(curves).T
cdf.columns = [f"t{t}" for t in range(T + 1)]
cdf = cdf.reindex(china_nodes)
cdf.to_csv(os.path.join(OUT, f"curves_beta{BETA:.2f}_T{T}.csv"), encoding="utf-8-sig")

end = cdf.iloc[:, -1].values
stage = {t: float(cdf[f"t{t}"].mean()) for t in [0, 10, 25, 50, 100, 150, 200]}
print("\n全网 267 机场平均累计感染比例：")
for t, v in stage.items():
    print("   t=%-4d %.5f" % (t, v))
last_inc = float(np.diff(cdf.values, axis=1)[:, -1].mean())

# 与 T=25 口径的曲线做统计量对照（同一模型、不同 T 的随机实现）
alt = None
p_alt = os.path.join(OUT, "curves_beta0.01.csv")
if os.path.exists(p_alt):
    a = pd.read_csv(p_alt, index_col=0)
    alt = {"T": int(a.shape[1] - 1),
           "mean_end": float(a.iloc[:, -1].mean()),
           "median_end": float(np.median(a.iloc[:, -1].values)),
           "mean_at_25_new": float(cdf["t25"].mean())}

meta = {
    "beta": BETA, "T": T, "runs": RUNS, "seed": SEED, "gamma0": GAMMA0, "lam": LAM,
    "rho_A": RHO_A, "beta_c": BETA_C, "beta_over_beta_c": BETA / BETA_C,
    "n_nodes_supra": N, "n_edges": int(len(U)), "n_china": len(china_nodes),
    "mean_end": float(end.mean()), "std_end": float(end.std()),
    "min_end": float(end.min()), "max_end": float(end.max()),
    "mean_curve_at": stage, "mean_last_increment": last_inc,
    "compare_T25_same_beta": alt,
    "note": "与 run_sir_uniform.py 同建网、同动力学、同种子与重复次数；仅 beta 固定 0.01 且 T=200。",
}
with open(os.path.join(OUT, f"meta_beta{BETA:.2f}_T{T}.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
tick("DONE")
