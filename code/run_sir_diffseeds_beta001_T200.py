# -*- coding: utf-8 -*-
"""
§5.4.2 专用实验（差异种子多源版）—— β = 0.01、传播时间 t = 200
=====================================================================================
作者 2026-09-16 指令（最新）：
    “重新进行实验，感染概率为 0.01，传播时间步 t = 200。”

口径沿革：
    · 作者先前指令：只把“OURS 的 Top-10 与基线 Top-10 中不相同的节点”各自作为传播源，
      有多少个不同节点就用多少个传播源（多源同时在 t = 0 感染），而非单传播源。
      该设计在 code/run_sir_diffseeds_beta010_T100.py 中实现（当时 β = 0.10、T = 100）。
    · 本脚本仅把该实验的传播参数改为 β = 0.01、T = 200，其余口径逐字不变。
    · 作者 2026-09-18 指令：**删除 EDCC（有效距离接近中心性）基线**，PAIRS 由 10 个
      基线减为 9 个；图 6 由 10 张子图 (a)–(j) 变为 9 张 (a)–(i)。
      注意本脚本的 rng 是**跨组共用**的（run_group 顺序消耗随机数流），故删除一组
      会使其后各组的随机实现一并前移——这是删除基线后的**新口径真实读数**，不是 bug。

口径定义（对照原文 §5.4.2）：
    · 各方法的 Top-10 由表 2 的得分排序 + 确定性断路规则（秩升序，并列时按机场
      四字码字母序升序）确定，与 run_sir_uniform.order_topk 一致；
    · 记 D_ours(B) = Top10(OURS) \\ Top10(B)，D_base(B) = Top10(B) \\ Top10(OURS)，
      两者基数相同 = 10 − |交集|（本节实测 1–8 个）；
    · **只把差异节点作为传播源**：D_ours(B) 内的全部节点在 t = 0 同时作为初始感染源，
      D_base(B) 同理。故每组对比的两侧源数为同一个 k = 10 − 交集大小，天然对等，
      不存在“源多的一方起点更高”的偏置；
    · 差异节点在 OURS 侧与基线侧不重叠（按定义互斥），因此该实验只检验
      “两方法分歧的那几个节点谁更关键”，把两方法共有的 2–9 个共有节点从对照中剔除。

与 run_sir_diffseeds_beta010_T100.py 的关系：
    · 建网（层构建 / 共址耦合 / 超图）、rho 判别轴、负载异质恢复率 gamma、
      seed_by_flow 选层规则、SIR 更新规则、随机种子、重复次数、差异节点规则 —— **逐字一致**；
    · 唯一差别：β 由 0.10 改为 0.01，T 由 100 改为 200。
    · 单种子长时程参照曲线沿用 code/run_sir_beta001_long.py 产出的
      curves_beta0.01_T200.csv（同为 β = 0.01、T = 200）。

口径定位：
    β = 0.01 是 §5.4.1 节 10 组扫描区间的下限、接近疫情阈值（按本文 R0 口径
    R0 ≈ 7.8，仅为 beta_c ≈ 0.00157 的 6.4 倍）。该设定下 T = 25 时全网 267 个种子的
    平均累计感染比例只有 0.0982、且 266/267 条曲线仍在上升，完全未饱和；
    故本实验把时程延长到 T = 200，以保证曲线走完完整传播过程。

产出（results_sir_uniform/）：
    curves_diffseeds_beta0.01_T200.csv    18 条多源曲线的逐时间步累计感染比例
                                          （索引形如 "DC|OURS" / "DC|DC"）
    band_diffseeds_beta0.01_T200.csv      上述 18 条曲线的**逐时间步离散度**，供误差棒绘图：
                                          索引形如 "DC|OURS|sd" / "DC|OURS|se" / "DC|OURS|sd_lo"…
                                          （mean = 曲线本身，sd = 重复间标准差，se = sd/sqrt(RUNS)，
                                            并给出 mean±sd、mean±se 的上下界，便于直接画误差棒）
    diffseeds_beta0.01_T200_summary.csv   每组对比的派生指标汇总
                                          （差异节点清单、源数、终态、SE、t50、面积、
                                            最大逐点偏离；并附单种子合集口径的对照列）
    meta_diffseeds_beta0.01_T200.json     实验元数据

作者 2026-09-17 追加指令：「在每一步的结果上绘制误差棒（参考 topsis.pdf 的 Fig.4）」。
    误差棒所需的逐点离散度来自本脚本已有的 per-run 曲线矩阵 PER（RUNS × (T+1)），
    原先只用于终态 SE，现一并落盘为 band_*.csv（**纯追加，不改动任何既有产物**）。

运行：D:/Python/Python310/python.exe code/run_sir_diffseeds_beta001_T200.py
"""
import os
import sys
import json
import glob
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


# ================================================================ Top-10 与差异节点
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
DIFF = {b: (sorted(set(TOPK["OURS"]) - set(TOPK[b])),
            sorted(set(TOPK[b]) - set(TOPK["OURS"]))) for b in PAIRS}

print("=" * 90)
print("Top-10 集合与差异节点（表 2 得分 + 确定性断路规则；与 β 无关，故与上一版一致）")
print("OURS Top-10 :", " ".join(TOPK["OURS"]))
for b in PAIRS:
    ov = len(set(TOPK[b]) & set(TOPK["OURS"]))
    print("  %-8s 重合 %d/%d  源数 k=%d  本文独有 %-24s 基线独有 %s"
          % (b, ov, K, len(DIFF[b][0]), ",".join(DIFF[b][0]), ",".join(DIFF[b][1])))

# 与已有汇总文件交叉核对差异节点（差异节点只由表 2 排序 + 断路规则决定，**与 β 无关**，
# 故任意口径的 diffseeds 汇总都可作为参照）。
# 参照文件按优先级依次尝试：
#   ① 同目录同口径上次产出 —— 复跑确定性校验；
#   ② 同目录其他口径产出     —— 口径无关性校验；
#   ③ `.workbuddy/backup/**` 下的归档件 —— 交付树被清空后的兜底，避免校验被静默跳过。
_here = os.path.join(OUT, "diffseeds_%s_summary.csv" % TAG)
_BK = os.path.join(os.path.dirname(BASE), ".workbuddy", "backup")
_cands = []
if os.path.exists(_here):
    _cands.append((_here, "同口径上次产出（复跑确定性校验）"))
for _p in sorted(glob.glob(os.path.join(OUT, "diffseeds_beta*_T*_summary.csv"))):
    if os.path.abspath(_p) != os.path.abspath(_here):
        _cands.append((_p, "同目录其他口径产出（口径无关性校验）"))
for _p in sorted(glob.glob(os.path.join(_BK, "**", "diffseeds_beta*_T*_summary.csv"),
                          recursive=True)):
    _cands.append((_p, "归档件（口径无关性校验）"))
if not _cands:
    print("  [WARN] 未找到任何 diffseeds 汇总文件，差异节点交叉核对已跳过")
else:
    _old, _cmp = _cands[0]
    o = pd.read_csv(_old).set_index("baseline")
    # 参照文件可能是**上一版方法集**的产出（例如本轮把社区类基线换成加权参与系数），故只在两者共有
    # 的基线上逐项核对；参照文件缺少当前方法集里的某些基线时只提示，不算失败——
    # 否则方法集一变，整个交叉核对会因 KeyError 直接崩掉。
    _shared = [b for b in PAIRS if b in o.index]
    _miss = [b for b in PAIRS if b not in o.index]
    if _miss:
        print("  [NOTE] 参照汇总不含基线 %s（方法集已变更），这些组跳过交叉核对"
              % ",".join(_miss))
    ok = True
    for b in _shared:
        if int(o.loc[b, "seed_overlap"]) != len(set(TOPK[b]) & set(TOPK["OURS"])):
            ok = False
            print("  [WARN] %s 重合数与对照文件不一致" % b)
        if str(o.loc[b, "seeds_ours_only"]) != ",".join(DIFF[b][0]):
            ok = False
            print("  [WARN] %s 本文侧差异节点与对照文件不一致：%s vs %s"
                  % (b, o.loc[b, "seeds_ours_only"], ",".join(DIFF[b][0])))
        if str(o.loc[b, "seeds_base_only"]) != ",".join(DIFF[b][1]):
            ok = False
            print("  [WARN] %s 基线侧差异节点与对照文件不一致：%s vs %s"
                  % (b, o.loc[b, "seeds_base_only"], ",".join(DIFF[b][1])))
    print("  差异节点交叉核对（%s，覆盖 %d/%d 个基线）：%s"
          % (_cmp, len(_shared), len(PAIRS), "一致" if ok else "存在差异（见上）"))
    # 只打印文件名与位置标签，**不要打印完整路径**：交付树目录名以裸名出现在正文里
    # 会被 scan_tree_residue.py 判为「旧目录名残留」而报 ERROR。
    _loc = ("本目录" if os.path.dirname(os.path.abspath(_old)) == os.path.abspath(OUT)
            else "归档件")
    print("  参照文件（%s）：%s" % (_loc, os.path.basename(_old)))

# 单种子长时程口径的对照曲线（仅取均值，用于说明共有节点的权重）
CUR_SINGLE = os.path.join(OUT, "curves_%s.csv" % TAG)
single = pd.read_csv(CUR_SINGLE, index_col=0) if os.path.exists(CUR_SINGLE) else None
if single is not None:
    FULL_CURVE = {m: single.loc[TOPK[m]].mean(axis=0).values.astype(float)
                  for m in ["OURS"] + PAIRS}
    # 差异节点的单种子集成均值（= 各自单跑后取均值，供对照，非本节主口径）
    ENS = {b: (single.loc[DIFF[b][0]].mean(axis=0).values.astype(float),
               single.loc[DIFF[b][1]].mean(axis=0).values.astype(float)) for b in PAIRS}
else:
    FULL_CURVE, ENS = None, None
    print("  [NOTE] 未找到 curves_%s.csv，跳过单种子口径对照列" % TAG)

# ================================================================ 多源仿真
print("=" * 90)
tick(f"开始多源仿真：{len(PAIRS)} 组 × 双侧 × {RUNS} 次 × T={T}，beta={BETA}")
tt = np.arange(T + 1, dtype=float)
CURVES, PER = {}, {}
t0 = time.time()
for b in PAIRS:
    for side, codes in (("OURS", DIFF[b][0]), (b, DIFF[b][1])):
        m, per = run_group(codes)
        CURVES["%s|%s" % (b, side)] = m
        PER["%s|%s" % (b, side)] = per
    tick(f"    {b} 完成（两侧各 {len(DIFF[b][0])} 源）")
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
    co, cb = DIFF[b]
    yo, yb = CURVES["%s|OURS" % b], CURVES["%s|%s" % (b, b)]
    po, pb = PER["%s|OURS" % b], PER["%s|%s" % (b, b)]
    d = yb - yo
    row = {
        "baseline": b,
        "seed_overlap": len(set(TOPK[b]) & set(TOPK["OURS"])),
        "n_diff": len(co),
        "seeds_ours_only": ",".join(co),
        "seeds_base_only": ",".join(cb),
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
        # 对照：本体（多源同时感染）不成立时，把差异节点的单种子曲线取均值的结果
        "ens_end_ours": ENS[b][0][-1] if ENS else np.nan,
        "ens_end_base": ENS[b][1][-1] if ENS else np.nan,
        # 对照：不剔除共有节点、直接用 Top-10 全集（单种子口径）
        "full_end_ours": FULL_CURVE["OURS"][-1] if FULL_CURVE else np.nan,
        "full_end_base": FULL_CURVE[b][-1] if FULL_CURVE else np.nan,
    }
    rows.append(row)

summ = pd.DataFrame(rows)

print("\n%-9s %4s %5s %10s %10s %9s %8s %6s %9s" %
      ("baseline", "重合", "k", "终态(本文)", "终态(基线)", "Δ终态", "2*SE", "t50", "max|Δρ|"))
for r in rows:
    se = 2 * np.hypot(r["se_ours"], r["se_base"])
    print("%-9s %2d/%d %5d %10.4f %10.4f %+9.4f %8.4f %6s %9.5f"
          % (r["baseline"], r["seed_overlap"], K, r["n_diff"], r["end_ours"], r["end_base"],
             r["delta_end"], se, "%d/%d" % (r["t50_ours"], r["t50_base"]), r["max_abs_delta"]))

ends = [r["end_ours"] for r in rows] + [r["end_base"] for r in rows]
print("\n%d 条差异种子曲线终态区间：%.4f–%.4f（跨度 %.4f，折合 %.1f 个层拷贝节点）"
      % (len(ends), min(ends), max(ends), max(ends) - min(ends), (max(ends) - min(ends)) * N))
print("差异种子曲线平均终态：%.4f；全部 267 个单种子曲线的平均终态：%.4f"
      % (float(np.mean(ends)), float(single.iloc[:, -1].mean()) if single is not None else float("nan")))
print("Δ终态 > 0 的组数：%d，< 0 的组数：%d"
      % (sum(1 for r in rows if r["delta_end"] > 0), sum(1 for r in rows if r["delta_end"] < 0)))
n_exceed = sum(1 for r in rows
               if abs(r["delta_end"]) > 2 * np.hypot(r["se_ours"], r["se_base"]))
print("|Δ终态| 超过 2×SE（双侧合成）的组数：%d/%d" % (n_exceed, len(rows)))
print("多源曲线的停稳步数（达到自身终态 99%%）中位数：%.0f，最大：%d"
      % (np.median([r["settle99_ours"] for r in rows] + [r["settle99_base"] for r in rows]),
         max([r["settle99_ours"] for r in rows] + [r["settle99_base"] for r in rows])))
if ENS:
    print("\n对照①（差异节点的单种子集成均值）终态：%s"
          % "  ".join("%s %.4f/%.4f" % (r["baseline"], r["ens_end_ours"], r["ens_end_base"])
                      for r in rows))
if FULL_CURVE:
    print("对照②（不剔除共有节点、Top-10 全集单种子均值）终态：%s"
          % "  ".join("%s %.4f/%.4f" % (r["baseline"], r["full_end_ours"], r["full_end_base"])
                      for r in rows))

# ================================================================ 落盘
cdf = pd.DataFrame(CURVES).T
cdf.columns = ["t%d" % t for t in range(T + 1)]
cdf = cdf.reindex(["%s|%s" % (b, s) for b in PAIRS for s in ("OURS", b)])
cdf.to_csv(os.path.join(OUT, "curves_diffseeds_%s.csv" % TAG), encoding="utf-8-sig")
summ.to_csv(os.path.join(OUT, "diffseeds_%s_summary.csv" % TAG),
            index=False, encoding="utf-8-sig", float_format="%.6f")

# ---- 逐时间步离散度（误差棒数据；纯追加，不影响上面任何既有产物） ----
# 供 plot_sir_pairwise_errbar.py 直接读取：每条曲线一行均值 + 一行 sd + 一行 se，
# 另附 mean±sd / mean±se 的上下界，画图时无需再做算术。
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
bdf.to_csv(os.path.join(OUT, "band_diffseeds_%s.csv" % TAG), encoding="utf-8-sig")
print("\n逐时间步离散度已落盘：band_diffseeds_%s.csv（%d 行 × %d 列；sd 为重复间标准差，"
      "se = sd/sqrt(%d)）" % (TAG, bdf.shape[0], bdf.shape[1], RUNS))
_sd_end = np.array([PER[k][:, -1].std(ddof=1) for k in _order])
print("终态 sd 区间：%.4f–%.4f（中位 %.4f）→ 终态 se 区间：%.4f–%.4f"
      % (_sd_end.min(), _sd_end.max(), float(np.median(_sd_end)),
         _sd_end.min() / np.sqrt(RUNS), _sd_end.max() / np.sqrt(RUNS)))
_peak = []
for k in _order:
    s = PER[k].std(axis=0, ddof=1)
    _peak.append(float(s.max()))
_kmax = max(_order, key=lambda k: PER[k].std(axis=0, ddof=1).max())
print("逐步 sd 的峰值区间：%.4f–%.4f；全曲线最大 sd = %.4f（%s，t = %d）"
      % (min(_peak), max(_peak), max(_peak), _kmax,
         int(np.argmax(PER[_kmax].std(axis=0, ddof=1)))))

mean_curve = single.mean(axis=0).values if single is not None else None
meta = {
    "experiment": "§5.4.2 差异种子多源 SIR 对比",
    "beta": BETA, "T": T, "runs": RUNS, "seed": SEED, "gamma0": GAMMA0, "lam": LAM,
    "rho_A": RHO_A, "beta_c": BETA_C, "beta_over_beta_c": BETA / BETA_C,
    "n_nodes_supra": N, "n_edges": int(len(U)), "n_china": len(china_nodes),
    "rule": "差异节点 = 两方法 Top-10 的对称差；各自全部作为 t=0 初始感染源（多源同时感染）",
    "topk_rule": "方法秩升序，并列时按机场四字码字母序升序",
    "n_diff_per_pair": {b: len(DIFF[b][0]) for b in PAIRS},
    "settle99_median": float(np.median([r["settle99_ours"] for r in rows] +
                                       [r["settle99_base"] for r in rows])),
    "errbar_file": "band_diffseeds_%s.csv" % TAG,
    "errbar_def": "每条曲线逐时间步给出 mean / sd（重复间标准差, ddof=1）/ se（sd/sqrt(RUNS)）"
                  "及 mean±sd、mean±se 上下界，供误差棒绘图",
    "ref_mean_curve_single": ({"t25": float(mean_curve[25]), "t200": float(mean_curve[-1])}
                              if mean_curve is not None else None),
    "note": "与 run_sir_diffseeds_beta010_T100.py 同建网、同动力学、同种子与重复次数、"
            "同差异节点规则；仅把 β 由 0.10 改为 0.01、T 由 100 改为 200。",
}
with open(os.path.join(OUT, "meta_diffseeds_%s.json" % TAG), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
tick("DONE")
