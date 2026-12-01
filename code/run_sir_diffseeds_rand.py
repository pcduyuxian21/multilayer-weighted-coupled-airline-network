# -*- coding: utf-8 -*-
"""
§5.4.2 专用实验（差异种子多源版）· **随机源不写死** —— β = 0.01、传播时间 t = 200
=====================================================================================
作者 2026-09-19 指令（本轮）：
    “重跑实验，保证传播的随机性，不写死。数据结果存储在路径
     E:\\WorkBuddy\\working\\paper\\paper_1\\paper_output_unified_noPC_MC 下。”

与上一版（run_sir_diffseeds_13m.py）的**唯一差别 = 随机源的产生方式**：

    上一版：SEED = 20260831（写死常量）→ 每次重跑逐字节相同。
    本  版：SEED_USED = np.random.SeedSequence().entropy
            —— 首次运行时由操作系统熵源现场生成，**没有任何写死的种子**；
               生成出来的熵值会**原样记录进 meta_*.json**，故该次运行事后仍可精确复现：
                   SIR_SEED=<meta 里的 seed_used> python run_sir_diffseeds_rand.py

★ 2026-09-19 增补：新增**锁定种子模式**（作者指令「锁定写死 round_860 的随机源种子，
  以便今后可以复现出 round_860 的结果」）。三种模式优先级：

    SIR_SEED  >  SIR_LOCK  >  熵源现场生成（默认，行为与之前完全一致）

    SIR_LOCK=1  读交付树的 seeds 锁文件 SEED_LOCK.json（路径见 LOCK_PATH），
                用其中写死的 seed 复现该轮；也可 SIR_LOCK=<锁文件绝对路径> 指定别的锁。
    锁定模式下 meta 会记 seed_mode = "locked" 与锁文件路径，供审计。

    建网（层构建 / 共址耦合 / 超图）、rho 判别轴、负载异质恢复率 gamma、seed_by_flow
    选层规则、SIR 更新规则、RUNS=40、时程 T=200、β=0.01、K=10、差异节点规则
    —— **全部逐字沿用上一版**，未做任何改动。

⚠ 随机数流架构提醒（与上一版相同，未变）：
    同一次实验内部，`rng` 是**跨组共用**的单条流，按 run_group 调用顺序依次消耗。
    因此组间存在随机数耦合：方法集或组的遍历顺序一变，其后各组拿到的随机实现会整体前移。
    这是"同一次实验内的可复现设计"，与"跨次实验不写死种子"是两件不同的事。

产出（默认落盘到交付树的新子目录，**不覆盖 results_sir_uniform/ 的任何既有文件**）：
    data/results_sir_sec542/
        curves_diffseeds_beta0.01_T200.csv        24 条多源曲线（12 组 × 2 侧）逐时间步累计感染比例
        band_diffseeds_beta0.01_T200.csv          逐时间步 mean / sd / se 及 ± 上下界（误差棒数据源）
        diffseeds_beta0.01_T200_summary.csv       每组派生指标（差异节点、源数、终态、SE、t50、面积…）
        meta_diffseeds_beta0.01_T200.json         实验元数据（含 seed_used）
        ensemble_delta_end.csv                    集成运行：N 个独立熵种子各自的 Δ终态
        ensemble_summary.json                     集成运行：Δ终态的跨种子均值/极差/符号翻转
        README_rand.md                            本子目录口径说明

运行：
    D:/Python/Python310/python.exe 实验材料/程序/run_sir_diffseeds_rand.py
    可用环境变量：
        SIR_SEED      指定种子（精确复现某一次运行）；不设则用熵源现场生成
        SIR_LOCK      锁定种子模式：=1 读交付树 SEED_LOCK.json，或给锁文件绝对路径
        SIR_LOCK_FILE 覆盖默认锁文件路径（仅 SIR_LOCK=1 时生效）
        SIR_OUT       覆盖输出目录
        SIR_ENSEMBLE  集成运行的独立种子个数（默认 10；设 0 可跳过）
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
ROOT = os.path.dirname(BASE)                       # = paper_output_unified_noPC_MC/
RES = os.path.join(BASE, "data", "results_real")
DELIVERY = os.path.join(BASE, "data")                                  # 结果数据根
OUT = os.environ.get("SIR_OUT") or os.path.join(DELIVERY, "results_sir_sec542")
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

BETA = 0.01
T = 200
RUNS = 40
GAMMA0, LAM = 0.1, 0.5
K = 10
TAG = "beta%.2f_T%d" % (BETA, T)
PAIRS = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "PC", "MVC", "DCC", "MC", "FTOPSIS"]
N_ENSEMBLE = int(os.environ.get("SIR_ENSEMBLE", "10"))


def tick(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ================================================================ 随机源（本版核心改动）
LOCK_PATH = (os.environ.get("SIR_LOCK_FILE")
             or os.path.join(DELIVERY, "results_sir_sec542", "SEED_LOCK.json"))
_REPLAY = os.environ.get("SIR_SEED")
_LOCK = os.environ.get("SIR_LOCK")
LOCK_INFO = None
LOCK_FILE_USED = None

if _REPLAY and _REPLAY.lower() not in ("none", "random", ""):
    _SS = np.random.SeedSequence(int(_REPLAY))
    SEED_MODE = "replay"
elif _LOCK and _LOCK.lower() not in ("0", "false", "no", ""):
    LOCK_FILE_USED = LOCK_PATH if _LOCK.lower() in ("1", "true", "yes", "on") else _LOCK
    with open(LOCK_FILE_USED, encoding="utf-8") as _f:
        LOCK_INFO = json.load(_f)
    _SS = np.random.SeedSequence(int(LOCK_INFO["seed"]))   # ← 写死的锁定种子
    SEED_MODE = "locked"
else:
    _SS = np.random.SeedSequence()          # ← 熵源现场生成，不写死
    SEED_MODE = "entropy"
SEED_USED = _SS.entropy
rng = np.random.default_rng(_SS)

tick("随机源已就绪：模式 = %s，本次种子 seed_used = %s" % (SEED_MODE, SEED_USED))
if LOCK_INFO is not None:
    tick("锁定种子来自 %s（round = %s，锁定于 %s）"
         % (LOCK_FILE_USED, LOCK_INFO.get("round"), LOCK_INFO.get("locked_at")))

# ================================================================ 建网（与上一版逐字一致）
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


def run_group(codes, rng):
    """把 codes 全部作为初始感染源，重复 RUNS 次；返回 (均值曲线, 每次重复的曲线矩阵)。

    与上一版的唯一差别：rng 改为**显式传参**（上一版读模块级全局 rng）。
    随机数的消耗顺序与上一版完全一致：外层 r → 内层 c（选层）→ sir_curve_multi。
    """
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


def run_experiment(rng):
    """跑完整一轮 12 基线 × 双侧实验，返回 (均值曲线字典, 逐次重复矩阵字典)。"""
    CURVES, PER = {}, {}
    for b in PAIRS:
        for side, codes in (("OURS", DIFF[b][0]), (b, DIFF[b][1])):
            m, per = run_group(codes, rng)
            CURVES["%s|%s" % (b, side)] = m
            PER["%s|%s" % (b, side)] = per
    return CURVES, PER


# ================================================================ Top-10 与差异节点
scores = pd.read_csv(os.path.join(RES, "scores_real_13m.csv"), index_col=0)
cfg = json.load(open(os.path.join(RES, "unified_baseline_config_13m.json"), encoding="utf-8"))
BASELINES = cfg["all_baselines"]
missing = [b for b in PAIRS if b not in BASELINES]
assert not missing, "配置文件中缺少对比基线：%s" % missing
for m in ["OURS"] + PAIRS:
    assert m in scores.columns, "scores_real_13m.csv 缺少方法列 %s" % m

rank_df = scores.rank(ascending=False, method="average").reindex(china_nodes)


def order_topk(m, k=K):
    """确定性断路：方法秩升序，并列时按机场四字码字母序升序（同 run_sir_uniform.py）。"""
    return (rank_df[[m]].assign(_code=rank_df.index)
            .sort_values([m, "_code"], kind="mergesort").head(k).index.tolist())


TOPK = {m: order_topk(m) for m in ["OURS"] + PAIRS}
DIFF = {b: (sorted(set(TOPK["OURS"]) - set(TOPK[b])),
            sorted(set(TOPK[b]) - set(TOPK["OURS"]))) for b in PAIRS}

print("=" * 90)
print("Top-10 集合与差异节点（表 2 得分 + 确定性断路规则；与 β、随机种子均无关）")
print("OURS Top-10 :", " ".join(TOPK["OURS"]))
for b in PAIRS:
    ov = len(set(TOPK[b]) & set(TOPK["OURS"]))
    print("  %-8s 重合 %d/%d  源数 k=%d  本文独有 %-24s 基线独有 %s"
          % (b, ov, K, len(DIFF[b][0]), ",".join(DIFF[b][0]), ",".join(DIFF[b][1])))

# 交叉核对差异节点：参照交付树 results_sir_uniform 的现行汇总（10 方法口径）。
# 差异节点只由表 2 排序 + 断路规则决定，**与 β、方法集、随机种子都无关**，
# 故两口径在共有的基线上必须逐项一致——这是一次真正的独立校验。
_REF = os.path.join(DELIVERY, "results_sir_uniform", "diffseeds_%s_summary.csv" % TAG)
if os.path.exists(_REF):
    o = pd.read_csv(_REF).set_index("baseline")
    _shared = [b for b in PAIRS if b in o.index]
    _miss = [b for b in PAIRS if b not in o.index]
    if _miss:
        print("  [NOTE] 参照汇总不含基线 %s（方法集已变更），这些组跳过交叉核对" % ",".join(_miss))
    ok = True
    for b in _shared:
        if int(o.loc[b, "seed_overlap"]) != len(set(TOPK[b]) & set(TOPK["OURS"])):
            ok = False
            print("  [WARN] %s 重合数与参照文件不一致" % b)
        if str(o.loc[b, "seeds_ours_only"]) != ",".join(DIFF[b][0]):
            ok = False
            print("  [WARN] %s 本文侧差异节点不一致：%s vs %s"
                  % (b, o.loc[b, "seeds_ours_only"], ",".join(DIFF[b][0])))
        if str(o.loc[b, "seeds_base_only"]) != ",".join(DIFF[b][1]):
            ok = False
            print("  [WARN] %s 基线侧差异节点不一致：%s vs %s"
                  % (b, o.loc[b, "seeds_base_only"], ",".join(DIFF[b][1])))
    print("  差异节点交叉核对（交付树现行汇总 results_sir_uniform/，覆盖 %d/%d 个基线）：%s"
          % (len(_shared), len(PAIRS), "一致" if ok else "存在差异（见上）"))
else:
    print("  [NOTE] 未找到参照汇总 %s，差异节点交叉核对跳过" % os.path.basename(_REF))

# 单种子长时程口径的对照曲线（仅取均值，用于说明共有节点的权重）
CUR_SINGLE = os.path.join(DELIVERY, "results_sir_uniform", "curves_%s.csv" % TAG)
single = pd.read_csv(CUR_SINGLE, index_col=0) if os.path.exists(CUR_SINGLE) else None
if single is not None:
    FULL_CURVE = {m: single.loc[TOPK[m]].mean(axis=0).values.astype(float)
                  for m in ["OURS"] + PAIRS}
    ENS = {b: (single.loc[DIFF[b][0]].mean(axis=0).values.astype(float),
               single.loc[DIFF[b][1]].mean(axis=0).values.astype(float)) for b in PAIRS}
else:
    FULL_CURVE, ENS = None, None
    print("  [NOTE] 未找到 curves_%s.csv，跳过单种子口径对照列" % TAG)

# ================================================================ 多源仿真（主运行）
print("=" * 90)
tick(f"开始多源仿真（主运行）：{len(PAIRS)} 组 × 双侧 × {RUNS} 次 × T={T}，beta={BETA}")
tt = np.arange(T + 1, dtype=float)
t0 = time.time()
CURVES, PER = run_experiment(rng)
tick(f"主运行完成，用时 {time.time() - t0:.0f}s")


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
        "ens_end_ours": ENS[b][0][-1] if ENS else np.nan,
        "ens_end_base": ENS[b][1][-1] if ENS else np.nan,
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
print("Δ终态 > 0 的组数：%d，< 0 的组数：%d"
      % (sum(1 for r in rows if r["delta_end"] > 0), sum(1 for r in rows if r["delta_end"] < 0)))
n_exceed = sum(1 for r in rows
               if abs(r["delta_end"]) > 2 * np.hypot(r["se_ours"], r["se_base"]))
print("|Δ终态| 超过 2×SE（双侧合成）的组数：%d/%d" % (n_exceed, len(rows)))
print("多源曲线的停稳步数（达到自身终态 99%%）中位数：%.0f，最大：%d"
      % (np.median([r["settle99_ours"] for r in rows] + [r["settle99_base"] for r in rows]),
         max([r["settle99_ours"] for r in rows] + [r["settle99_base"] for r in rows])))
print("Δ终态均值：%+.4f；|Δ终态| 均值：%.4f；合成 2×SE 均值：%.4f"
      % (float(np.mean([r["delta_end"] for r in rows])),
         float(np.mean([abs(r["delta_end"]) for r in rows])),
         float(np.mean([2 * np.hypot(r["se_ours"], r["se_base"]) for r in rows]))))

# ================================================================ 落盘（主运行）
cdf = pd.DataFrame(CURVES).T
cdf.columns = ["t%d" % t for t in range(T + 1)]
cdf = cdf.reindex(["%s|%s" % (b, s) for b in PAIRS for s in ("OURS", b)])
cdf.to_csv(os.path.join(OUT, "curves_diffseeds_%s.csv" % TAG), encoding="utf-8-sig")
summ.to_csv(os.path.join(OUT, "diffseeds_%s_summary.csv" % TAG),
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
bdf.to_csv(os.path.join(OUT, "band_diffseeds_%s.csv" % TAG), encoding="utf-8-sig")
print("\n逐时间步离散度已落盘：band_diffseeds_%s.csv（%d 行 × %d 列；sd 为重复间标准差，"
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

# ================================================================ 集成运行：量化"跑批之间"的波动
ens_records = []
ens_seeds = []
if N_ENSEMBLE > 0:
    print("\n" + "=" * 90)
    tick(f"开始集成运行：{N_ENSEMBLE} 个独立熵种子（每个种子跑完整一轮 {len(PAIRS)} 组 × 双侧 × {RUNS} 次）")
    for i in range(N_ENSEMBLE):
        ss_i = np.random.SeedSequence()          # 每个成员各自独立取熵
        rng_i = np.random.default_rng(ss_i)
        CUR_i, _ = run_experiment(rng_i)
        rec = {"member": i + 1, "seed_used": ss_i.entropy}
        for b in PAIRS:
            rec[b] = float(CUR_i["%s|%s" % (b, b)][-1] - CUR_i["%s|OURS" % b][-1])
        ens_records.append(rec)
        ens_seeds.append(ss_i.entropy)
        tick("    集成成员 %d/%d 完成（seed=%s）" % (i + 1, N_ENSEMBLE, ss_i.entropy))

    edf = pd.DataFrame(ens_records)
    edf.to_csv(os.path.join(OUT, "ensemble_delta_end.csv"),
               index=False, encoding="utf-8-sig", float_format="%.6f")

    ens_stat = {}
    print("\n%-9s %10s %10s %10s %10s %8s %8s" %
          ("baseline", "主运行Δ", "集成均值", "集成SD", "集成极差", "翻号", "超2SE批数"))
    for b in PAIRS:
        vals = edf[b].values.astype(float)
        main_d = float(summ.loc[summ.baseline == b, "delta_end"].iloc[0])
        se_pair = 2 * float(np.hypot(summ.loc[summ.baseline == b, "se_ours"].iloc[0],
                                     summ.loc[summ.baseline == b, "se_base"].iloc[0]))
        sign_flip = int(np.sum(np.sign(vals) != np.sign(main_d)))
        n_exc = int(np.sum(np.abs(vals) > se_pair))
        ens_stat[b] = {
            "main_run_delta_end": main_d,
            "ens_mean": float(vals.mean()), "ens_sd": float(vals.std(ddof=1)),
            "ens_min": float(vals.min()), "ens_max": float(vals.max()),
            "ens_range": float(vals.max() - vals.min()),
            "main_run_2se": se_pair,
            "range_over_2se": float((vals.max() - vals.min()) / se_pair),
            "sign_flips_vs_main": sign_flip, "n_members": len(vals),
            "n_members_exceeding_2se": n_exc,
        }
        print("%-9s %+10.4f %+10.4f %10.4f %10.4f %6d/%d %5d/%d"
              % (b, main_d, vals.mean(), vals.std(ddof=1), vals.max() - vals.min(),
                 sign_flip, len(vals), n_exc, len(vals)))

    _rng_ratio = np.array([ens_stat[b]["range_over_2se"] for b in PAIRS])
    _flip = sum(ens_stat[b]["sign_flips_vs_main"] for b in PAIRS)
    _exc = sum(ens_stat[b]["n_members_exceeding_2se"] for b in PAIRS)
    print("\n跨种子极差 / 组内 2SE：中位 %.3f，均值 %.3f（%d 组）"
          % (float(np.median(_rng_ratio)), float(np.mean(_rng_ratio)), len(PAIRS)))
    print("Δ终态符号相对主运行翻转：%d/%d 组次；集成成员中 |Δ|>2SE 的：%d/%d 组次"
          % (_flip, len(PAIRS) * N_ENSEMBLE, _exc, len(PAIRS) * N_ENSEMBLE))
    _ens_mean_all = float(np.mean([ens_stat[b]["ens_mean"] for b in PAIRS]))
    _main_mean_all = float(np.mean([ens_stat[b]["main_run_delta_end"] for b in PAIRS]))
    print("整体 Δ 均值：主运行 %+.4f，集成 %+.4f（差 %+.4f）"
          % (_main_mean_all, _ens_mean_all, _ens_mean_all - _main_mean_all))

    with open(os.path.join(OUT, "ensemble_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n_members": N_ENSEMBLE, "member_seeds": ens_seeds,
            "per_baseline": ens_stat,
            "range_over_2se_median": float(np.median(_rng_ratio)),
            "range_over_2se_mean": float(np.mean(_rng_ratio)),
            "sign_flips_total": _flip, "sign_flips_denominator": len(PAIRS) * N_ENSEMBLE,
            "members_exceeding_2se_total": _exc,
            "members_exceeding_2se_denominator": len(PAIRS) * N_ENSEMBLE,
            "ensemble_mean_of_delta_end": _ens_mean_all,
            "main_run_mean_of_delta_end": _main_mean_all,
            "note": "每个成员用独立熵种子跑完整一轮；成员之间除种子外无任何差异。"
                    "用于回答「每次实验结果是否会有变化」——有变化，且量级可与组内 2SE 相比。",
        }, f, ensure_ascii=False, indent=2)

# ================================================================ 元数据
meta = {
    "experiment": "§5.4.2 差异种子多源 SIR 对比（13 方法探索口径：12 个基线）",
    "randomness": {
        "seed_mode": SEED_MODE,
        "seed_used": SEED_USED,
        "hardcoded": SEED_MODE == "locked",
        "how": ("np.random.SeedSequence(int(SEED_LOCK.seed))（种子来自锁文件，已写死）"
                if SEED_MODE == "locked" else
                "np.random.SeedSequence(%s)（由操作系统熵源现场生成种子）" % SEED_USED
                if SEED_MODE == "entropy" else
                "np.random.SeedSequence(int(SIR_SEED))（命令行指定）"),
        "seed_lock_file": (os.path.relpath(LOCK_FILE_USED, ROOT).replace(os.sep, "/")
                           if LOCK_FILE_USED else None),
        "seed_lock_round": (LOCK_INFO.get("round") if LOCK_INFO else None),
        "replay_cmd": "SIR_SEED=%s python run_sir_diffseeds_rand.py" % SEED_USED,
        "locked_cmd": "SIR_LOCK=1 python run_sir_diffseeds_rand.py",
        "rng_architecture": "同一次实验内跨组共用单条流，按 run_group 顺序消耗（与上一版一致）",
        "ensemble_members": N_ENSEMBLE,
        "ensemble_seeds": ens_seeds,
    },
    "output_dir": "data/results_sir_sec542",
    "does_not_overwrite": "本目录为 §5.4.2 现行结果；results_sir_uniform/ 承载 §5.4.1 的 β 扫描，二者互不覆盖",
    "baselines": PAIRS, "n_baselines": len(PAIRS), "n_methods": len(PAIRS) + 1,
    "beta": BETA, "T": T, "runs": RUNS, "gamma0": GAMMA0, "lam": LAM,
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
    "note": "建网（层构建/共址耦合/超图）、动力学、RUNS、时程、差异节点规则均与"
            "run_sir_diffseeds_13m.py 逐字一致；唯一差别是随机种子由熵源现场生成而非写死，"
            "故每次重跑数字都会变，而 seed_used 已记录、该次运行可精确复现。",
}
with open(os.path.join(OUT, "meta_diffseeds_%s.json" % TAG), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

README = """# results_sir_diffseeds_rand —— §5.4.2 随机源放开版

## 这是什么
按作者 2026-09-19 指令重跑的 §5.4.2「差异种子多源 SIR」实验：
**随机种子不再写死**，每次运行由操作系统熵源现场生成，因此每次重跑的数字都会变。

## 与论文现行口径（results_sir_uniform/）的关系
本目录是**并列的新产出，未覆盖 results_sir_uniform/ 的任何既有文件**。
本目录口径为 13 方法（本文方法 + 12 个基线），含 EDCC / MVC / MC；
论文现行口径为 10 方法。两目录文件名相同但内容不同，取数时务必看清路径。

## 本次运行的随机源
- 模式：%(mode)s
- 本次种子 seed_used = %(seed)s
- 事后精确复现：`SIR_SEED=%(seed)s python run_sir_diffseeds_rand.py`
- 锁定模式复现（不做任何环境变量拼写，直接读锁文件）：
  `SIR_LOCK=1 python run_sir_diffseeds_rand.py`
  锁文件：`data/results_sir_sec542/SEED_LOCK.json`

## 文件
- `curves_diffseeds_%(tag)s.csv`  24 条多源曲线（12 组 × 双侧）逐时间步累计感染比例
- `band_diffseeds_%(tag)s.csv`    逐时间步 mean / sd / se 及 ± 上下界（误差棒数据源）
- `diffseeds_%(tag)s_summary.csv` 每组派生指标（差异节点、源数、终态、SE、t50、面积…）
- `meta_diffseeds_%(tag)s.json`   实验元数据（含 seed_used 与复现命令）
- `ensemble_delta_end.csv`        %(nens)d 个独立熵种子各自的 Δ终态（跑批间波动）
- `ensemble_summary.json`         Δ终态的跨种子均值 / 极差 / 符号翻转统计
- `figures/`                      误差棒图（12 单组 + 总览网格）

## 参数
β = %(beta)s，T = %(T)d，RUNS = %(runs)d，γ₀ = %(g0)s，λ = %(lam)s，
ρ(A) = %(rho).4f，β_c ≈ %(bc).5f（β 为其 %(ratio).1f 倍），超图 %(N)d 节点 / %(E)d 有向边。
""" % {"mode": SEED_MODE, "seed": SEED_USED, "tag": TAG, "nens": N_ENSEMBLE,
       "beta": BETA, "T": T, "runs": RUNS, "g0": GAMMA0, "lam": LAM,
       "rho": RHO_A, "bc": BETA_C, "ratio": BETA / BETA_C, "N": N, "E": len(U)}
with open(os.path.join(OUT, "README_rand.md"), "w", encoding="utf-8") as f:
    f.write(README)

print("\n落盘目录：%s" % OUT)
tick("DONE")
