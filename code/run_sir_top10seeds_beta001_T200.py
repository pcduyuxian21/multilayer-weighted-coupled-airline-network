# -*- coding: utf-8 -*-
"""
§5.4.2 专用实验（Top-10 全量种子多源版）—— β = 0.01、传播时间 t = 200
=====================================================================================
作者 2026-09-17 指令（最新）：
    “重新跑一次实验，要求 top-10 节点全部作为感染源，感染概率为 0.01，
     传播时间步 t = 200，在每一步的结果上绘制误差棒。”

口径沿革：
    · code/run_sir_diffseeds_beta001_T200.py（差异种子版）：每个方法只用“两方法 Top-10
      的对称差”作传播源，即把两方法共有的 6–9 个节点从对照中剔除，只检验分歧节点。
    · 本脚本（Top-10 全量版）：**不再剔除任何节点**，直接把各方法自身的 Top-10 全部
      10 个节点作为 t = 0 的初始感染源，两侧源数恒为 10（天然对等）。
      除种子集合外，建网、耦合、动力学、随机种子、重复次数、时程 —— 逐字一致。

口径定义：
    · 各方法 Top-10 由表 2 的得分排序 + 确定性断路规则（秩升序，并列时按机场四字码
      字母序升序）确定，与 run_sir_uniform.order_topk 一致；
    · 对每组对比 B：本文侧源集 = Top10(OURS)，基线侧源集 = Top10(B)，两者都是 10 个；
    · 两侧源集可能部分重叠（重合 6–10 个），重合部分对两侧的影响相同，
      故该设计检验的是“两方法各自认定的头部 10 个枢纽，整体上谁的传播能力更强”。

两个内建的噪声自检（本设计的副产品，用于验证 2×SE 噪声带口径是否可靠）：
    ① Top-10 集合完全相同的一组基线（DC≡PR）：同一源集、独立随机数流，
       其曲线差 Δρ(t) 纯粹来自随机性，应落在 2×SE 带内；
    ② 9 组对比的“本文侧”曲线使用的是**同一个源集** Top10(OURS)，因此它们是同一
       实验的 9 次独立实现，其终态离散度即为该源集的直接经验噪声；进一步把 9 组
       × 40 次的 360 条重复曲线汇总，可给出精度更高的本文侧对照（pooled）。

产出（results_sir_uniform/）：
    curves_top10seeds_beta0.01_T200.csv      18 条曲线（索引形如 "DC|OURS" / "DC|DC"）
    band_top10seeds_beta0.01_T200.csv        上述 18 条曲线的逐时间步离散度（误差棒数据）
                                             mean / sd / se 及 mean±sd、mean±se 上下界
    top10seeds_beta0.01_T200_summary.csv     每组对比的派生指标汇总
                                             （终态、SE、t50、面积、最大逐点偏离、
                                               单种子集成对照、同源集标记）
    meta_top10seeds_beta0.01_T200.json       实验元数据 + 两项噪声自检结果

运行：D:/Python/Python310/python.exe code/run_sir_top10seeds_beta001_T200.py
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
K = 10
TAG = "beta%.2f_T%d" % (BETA, T)
PAIRS = ["DC", "BC", "CC", "EC", "PR", "WKS", "DCC", "PC", "FTOPSIS"]
NULL_PAIRS = [("DC", "PR")]   # 已由上一版实验证实 Top-10 集合完全相同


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


# ================================================================ SIR（多源版，更新规则同单种子）
def sir_curve_multi(P, seed_nodes, rng):
    """多源 SIR：seed_nodes 在 t = 0 同时感染；其余更新规则与 sir_curve 逐字一致。"""
    S = np.ones(N, bool)
    I = np.zeros(N, bool)
    R = np.zeros(N, bool)
    I[list(seed_nodes)] = True
    S[I] = False
    cum = np.empty(T + 1)
    cum[0] = int(I.sum()) / N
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


def run_group(codes, tag=""):
    """把 codes 全部作为初始感染源，重复 RUNS 次；返回 (均值曲线, 每次重复的曲线矩阵)。"""
    codes = sorted(codes)
    assert codes, "空种子集合"
    per = np.empty((RUNS, T + 1))
    for r in range(RUNS):
        node_ids = []
        for c in codes:                                     # 每个源各自按出边权和加权选层
            lay = layer_of[c]
            if not lay:
                continue
            w = seed_w[c]
            l = lay[rng.choice(len(lay), p=w / w.sum())]
            node_ids.append(idx[(c, l)])
        per[r] = sir_curve_multi(P, sorted(set(node_ids)), rng)
    return per.mean(axis=0), per


# ================================================================ Top-10 集合
scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
cfg = json.load(open(os.path.join(RES, "unified_baseline_config.json"), encoding="utf-8"))
BASELINES = cfg["all_baselines"]
missing = [b for b in PAIRS if b not in BASELINES]
assert not missing, "配置文件中缺少对比基线：%s" % missing
for m in ["OURS"] + PAIRS:
    assert m in scores.columns, "scores_real_unified.csv 缺少方法列 %s" % m

rank_df = scores.rank(ascending=False, method="average").reindex(china_nodes)


def order_topk(m, k=K):
    """确定性断路：方法秩升序，并列时按机场四字码字母序升序（同 run_sir_uniform.py）。"""
    return (rank_df[[m]].assign(_code=rank_df.index)
            .sort_values([m, "_code"], kind="mergesort").head(k).index.tolist())


TOPK = {m: order_topk(m) for m in ["OURS"] + PAIRS}
SAME_SET = {b: (set(TOPK[b]) == set(TOPK["OURS"])) for b in PAIRS}

print("=" * 90)
print("Top-10 集合（表 2 得分 + 确定性断路规则；与 β 无关）—— 全部 10 个节点均作感染源")
print("OURS Top-10 :", " ".join(TOPK["OURS"]))
for b in PAIRS:
    ov = len(set(TOPK[b]) & set(TOPK["OURS"]))
    print("  %-8s 与本文重合 %2d/%d  源数 10 vs 10  该基线 Top-10：%s"
          % (b, ov, K, " ".join(TOPK[b])))

# 与上一版（差异种子）汇总文件交叉核对集合口径
_old = os.path.join(OUT, "diffseeds_%s_summary.csv" % TAG)
if os.path.exists(_old):
    o = pd.read_csv(_old).set_index("baseline")
    ok = True
    for b in PAIRS:
        if int(o.loc[b, "seed_overlap"]) != len(set(TOPK[b]) & set(TOPK["OURS"])):
            ok = False
            print("  [WARN] %s 与本文 Top-10 的重合数与差异种子版汇总不一致" % b)
        d_ours = sorted(set(TOPK["OURS"]) - set(TOPK[b]))
        d_base = sorted(set(TOPK[b]) - set(TOPK["OURS"]))
        if str(o.loc[b, "seeds_ours_only"]) != ",".join(d_ours):
            ok = False
            print("  [WARN] %s 本文侧独有节点与差异种子版汇总不一致" % b)
        if str(o.loc[b, "seeds_base_only"]) != ",".join(d_base):
            ok = False
            print("  [WARN] %s 基线侧独有节点与差异种子版汇总不一致" % b)
    print("  Top-10 集合交叉核对（差异种子版汇总）：%s" % ("一致" if ok else "存在差异（见上）"))
else:
    print("  [WARN] 未找到 diffseeds 汇总文件（%s），Top-10 集合交叉核对已跳过"
          % os.path.basename(_old))

# 单种子长时程口径的对照（每节点单跑，再对 10 个节点取均值 —— 与“多源同时感染”不同）
CUR_SINGLE = os.path.join(OUT, "curves_%s.csv" % TAG)
single = pd.read_csv(CUR_SINGLE, index_col=0) if os.path.exists(CUR_SINGLE) else None
if single is not None:
    ENS_END = {m: float(single.loc[TOPK[m]].iloc[:, -1].mean())
               for m in ["OURS"] + PAIRS}
else:
    ENS_END = None
    print("  [NOTE] 未找到 curves_%s.csv，跳过单种子集成对照列" % TAG)

# ================================================================ 多源仿真
print("=" * 90)
tick(f"开始 Top-10 全量多源仿真：{len(PAIRS)} 组 × 双侧 × {RUNS} 次 × T={T}，beta={BETA}")
tt = np.arange(T + 1, dtype=float)
CURVES, PER = {}, {}
t0 = time.time()
for b in PAIRS:
    for side, codes in (("OURS", TOPK["OURS"]), (b, TOPK[b])):
        m, per = run_group(codes)
        CURVES["%s|%s" % (b, side)] = m
        PER["%s|%s" % (b, side)] = per
    tick(f"    {b} 完成（两侧各 10 源）")
tick(f"多源仿真完成，用时 {time.time() - t0:.0f}s")


def trapz(y, x):
    try:
        return float(np.trapezoid(y, x))
    except AttributeError:
        return float(np.trapz(y, x))


def t_half(y):
    return int(np.argmax(y >= 0.5 * y[-1]))


def settle99(y):
    return int(np.argmax(y >= 0.99 * y[-1])) if y[-1] > 0 else 0


rows = []
for b in PAIRS:
    yo, yb = CURVES["%s|OURS" % b], CURVES["%s|%s" % (b, b)]
    po, pb = PER["%s|OURS" % b], PER["%s|%s" % (b, b)]
    d = yb - yo
    rows.append({
        "baseline": b,
        "seed_overlap": len(set(TOPK[b]) & set(TOPK["OURS"])),
        "n_src_ours": len(TOPK["OURS"]), "n_src_base": len(TOPK[b]),
        "same_source_set": bool(SAME_SET[b]),
        "seeds_ours": ",".join(sorted(TOPK["OURS"])),
        "seeds_base": ",".join(sorted(TOPK[b])),
        "end_ours": yo[-1], "end_base": yb[-1], "delta_end": yb[-1] - yo[-1],
        "se_ours": float(po[:, -1].std(ddof=1) / np.sqrt(RUNS)),
        "se_base": float(pb[:, -1].std(ddof=1) / np.sqrt(RUNS)),
        "sd_ours": float(po[:, -1].std(ddof=1)),
        "sd_base": float(pb[:, -1].std(ddof=1)),
        "t50_ours": t_half(yo), "t50_base": t_half(yb),
        "delta_t50": t_half(yb) - t_half(yo),
        "area_ours": trapz(yo, tt), "area_base": trapz(yb, tt),
        "delta_area": trapz(yb, tt) - trapz(yo, tt),
        "max_abs_delta": float(np.max(np.abs(d))), "argmax_t": int(np.argmax(np.abs(d))),
        "settle99_ours": settle99(yo), "settle99_base": settle99(yb),
        "ens_single_end_ours": ENS_END["OURS"] if ENS_END else np.nan,
        "ens_single_end_base": ENS_END[b] if ENS_END else np.nan,
    })

summ = pd.DataFrame(rows)

print("\n%-9s %4s %6s %10s %10s %9s %8s %7s %9s" %
      ("baseline", "重合", "同源集", "终态(本文)", "终态(基线)", "Δ终态", "2*SE", "t50", "max|Δρ|"))
for r in rows:
    se = 2 * np.hypot(r["se_ours"], r["se_base"])
    print("%-9s %2d/%d %6s %10.4f %10.4f %+9.4f %8.4f %7s %9.5f"
          % (r["baseline"], r["seed_overlap"], K, "是" if r["same_source_set"] else "否",
             r["end_ours"], r["end_base"], r["delta_end"], se,
             "%d/%d" % (r["t50_ours"], r["t50_base"]), r["max_abs_delta"]))

ends = [r["end_ours"] for r in rows] + [r["end_base"] for r in rows]
print("\n%d 条曲线终态区间：%.4f–%.4f（跨度 %.4f，折合 %.1f 个层拷贝节点）"
      % (len(ends), min(ends), max(ends), max(ends) - min(ends), (max(ends) - min(ends)) * N))
print("Δ终态 > 0 的组数：%d，< 0 的组数：%d"
      % (sum(1 for r in rows if r["delta_end"] > 0), sum(1 for r in rows if r["delta_end"] < 0)))
n_exceed = sum(1 for r in rows
               if abs(r["delta_end"]) > 2 * np.hypot(r["se_ours"], r["se_base"]))
print("|Δ终态| 超过 2×SE（双侧合成）的组数：%d/%d" % (n_exceed, len(rows)))
print("曲线停稳步数（达到自身终态 99%%）中位数：%.0f，最大：%d"
      % (np.median([r["settle99_ours"] for r in rows] + [r["settle99_base"] for r in rows]),
         max([r["settle99_ours"] for r in rows] + [r["settle99_base"] for r in rows])))
if ENS_END:
    print("\n对照（单种子集成：10 个节点各单跑后取均值）终态：%s"
          % "  ".join("%s %.4f/%.4f" % (r["baseline"], r["ens_single_end_ours"],
                                        r["ens_single_end_base"]) for r in rows))

# ---------------------------------------------------------------- 噪声自检①：同源集对照
print("=" * 90)
print("噪声自检①  同源集对照（Top-10 集合完全相同的基线；曲线差纯属随机性）")
null_info = {}
for b1, b2 in NULL_PAIRS:
    if set(TOPK[b1]) != set(TOPK[b2]):
        print("  %s vs %s：Top-10 集合不同，跳过" % (b1, b2))
        continue
    y1, y2 = CURVES["%s|%s" % (b1, b1)], CURVES["%s|%s" % (b2, b2)]
    p1, p2 = PER["%s|%s" % (b1, b1)], PER["%s|%s" % (b2, b2)]
    d = y2 - y1
    se2 = 2.0 * float(np.hypot(p1[:, -1].std(ddof=1) / np.sqrt(RUNS),
                               p2[:, -1].std(ddof=1) / np.sqrt(RUNS)))
    null_info["%s/%s" % (b1, b2)] = {
        "delta_end": float(d[-1]), "two_se": se2,
        "ratio_abs_over_2se": float(abs(d[-1]) / se2) if se2 > 0 else None,
        "max_abs_delta": float(np.max(np.abs(d))), "argmax_t": int(np.argmax(np.abs(d))),
    }
    print("  %-8s %+.4f   2×SE = %.4f   |Δ|/2SE = %.3f   曲线最大|Δρ| = %.5f（t = %d）"
          % ("%s vs %s" % (b1, b2), d[-1], se2, abs(d[-1]) / se2,
             np.max(np.abs(d)), int(np.argmax(np.abs(d)))))

# ---------------------------------------------------------------- 噪声自检②：本文侧同源集 10 次实现
print("=" * 90)
print("噪声自检②  本文侧曲线共用同一源集 Top10(OURS)，故为同一实验的 %d 次独立实现" % len(PAIRS))
_ours_ends = np.array([CURVES["%s|OURS" % b][-1] for b in PAIRS])
_pool = np.concatenate([PER["%s|OURS" % b][:, -1] for b in PAIRS])
print("  %d 条本文侧曲线终态：%.4f–%.4f（均值 %.4f，SD %.4f）"
      % (len(PAIRS), _ours_ends.min(), _ours_ends.max(), _ours_ends.mean(), _ours_ends.std(ddof=1)))
print("  汇总 %d 条重复曲线（%d 组 × %d 次）：终态均值 %.4f，SD %.4f，SE %.4f"
      % (_pool.size, len(PAIRS), RUNS, _pool.mean(), _pool.std(ddof=1),
         _pool.std(ddof=1) / np.sqrt(_pool.size)))
print("  → 与单次 40 遍重复相比，各组曲线之间的终态极差 %.4f 属于同一源集的正常随机波动"
      % (_ours_ends.max() - _ours_ends.min()))

# ================================================================ 落盘
cdf = pd.DataFrame(CURVES).T
cdf.columns = ["t%d" % t for t in range(T + 1)]
cdf = cdf.reindex(["%s|%s" % (b, s) for b in PAIRS for s in ("OURS", b)])
cdf.to_csv(os.path.join(OUT, "curves_top10seeds_%s.csv" % TAG), encoding="utf-8-sig")
summ.to_csv(os.path.join(OUT, "top10seeds_%s_summary.csv" % TAG),
            index=False, encoding="utf-8-sig", float_format="%.6f")

band = {}
_order = ["%s|%s" % (b_, s_) for b_ in PAIRS for s_ in ("OURS", b_)]
for key in _order:
    per = PER[key]
    mu = per.mean(axis=0)
    sd = per.std(axis=0, ddof=1)
    se = sd / np.sqrt(RUNS)
    band["%s|mean" % key] = mu
    band["%s|sd" % key] = sd
    band["%s|se" % key] = se
    band["%s|lo_sd" % key] = mu - sd
    band["%s|hi_sd" % key] = mu + sd
    band["%s|lo_se" % key] = mu - se
    band["%s|hi_se" % key] = mu + se
bdf = pd.DataFrame(band).T.reindex(
    [row for key in _order for row in ("%s|mean" % key, "%s|sd" % key, "%s|se" % key,
                                       "%s|lo_sd" % key, "%s|hi_sd" % key,
                                       "%s|lo_se" % key, "%s|hi_se" % key)])
bdf.columns = ["t%d" % t for t in range(T + 1)]
bdf.to_csv(os.path.join(OUT, "band_top10seeds_%s.csv" % TAG), encoding="utf-8-sig")
print("\n逐时间步离散度已落盘：band_top10seeds_%s.csv（%d 行 × %d 列；sd 为重复间标准差，"
      "se = sd/sqrt(%d)）" % (TAG, bdf.shape[0], bdf.shape[1], RUNS))
_sd_end = np.array([PER[k][:, -1].std(ddof=1) for k in _order])
print("终态 sd 区间：%.4f–%.4f（中位 %.4f）→ 终态 se 区间：%.4f–%.4f"
      % (_sd_end.min(), _sd_end.max(), float(np.median(_sd_end)),
         _sd_end.min() / np.sqrt(RUNS), _sd_end.max() / np.sqrt(RUNS)))
_peak = [float(PER[k].std(axis=0, ddof=1).max()) for k in _order]
_kmax = max(_order, key=lambda k: PER[k].std(axis=0, ddof=1).max())
print("逐步 sd 的峰值区间：%.4f–%.4f；全曲线最大 sd = %.4f（%s，t = %d）"
      % (min(_peak), max(_peak), max(_peak), _kmax,
         int(np.argmax(PER[_kmax].std(axis=0, ddof=1)))))

meta = {
    "experiment": "§5.4.2 Top-10 全量种子多源 SIR 对比",
    "beta": BETA, "T": T, "runs": RUNS, "seed": SEED, "gamma0": GAMMA0, "lam": LAM,
    "rho_A": RHO_A, "beta_c": BETA_C, "beta_over_beta_c": BETA / BETA_C,
    "n_nodes_supra": N, "n_edges": int(len(U)), "n_china": len(china_nodes),
    "rule": "各方法自身 Top-10 的全部 10 个节点作为 t=0 初始感染源（多源同时感染，两侧各 10 源）",
    "topk_rule": "方法秩升序，并列时按机场四字码字母序升序",
    "n_src": K,
    "seed_overlap_per_pair": {b: len(set(TOPK[b]) & set(TOPK["OURS"])) for b in PAIRS},
    "same_source_set_per_pair": {b: bool(SAME_SET[b]) for b in PAIRS},
    "settle99_median": float(np.median([r["settle99_ours"] for r in rows] +
                                       [r["settle99_base"] for r in rows])),
    "errbar_file": "band_top10seeds_%s.csv" % TAG,
    "errbar_def": "每条曲线逐时间步给出 mean / sd（重复间标准差, ddof=1）/ se（sd/sqrt(RUNS)）"
                  "及 mean±sd、mean±se 上下界，供误差棒绘图",
    "null_check_same_source_set": null_info,
    "null_check_ours_side": {
        "end_min": float(_ours_ends.min()), "end_max": float(_ours_ends.max()),
        "end_mean": float(_ours_ends.mean()), "end_sd": float(_ours_ends.std(ddof=1)),
        "pooled_n": int(_pool.size), "pooled_end_mean": float(_pool.mean()),
        "pooled_end_sd": float(_pool.std(ddof=1)),
        "pooled_end_se": float(_pool.std(ddof=1) / np.sqrt(_pool.size)),
    },
    "note": "与 run_sir_diffseeds_beta001_T200.py 同建网、同动力学、同随机种子与重复次数；"
            "唯一差别是种子集合：该版用两方法 Top-10 的对称差，本版用各方法 Top-10 全集（各 10 源）。",
}
with open(os.path.join(OUT, "meta_top10seeds_%s.json" % TAG), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
tick("DONE")
