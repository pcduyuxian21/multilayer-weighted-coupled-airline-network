# -*- coding: utf-8 -*-
"""
§5.4.2 停止条件驱动的批量重跑器（**传播随机性不写死**）
=====================================================================
作者 2026-09-19 指令：
    “持续重跑实验，保证传播的随机性，不写死，记录每次实验的结果，
     直至本文方法同时强于除 MC 以外的所有基线方法则停止重跑实验，
     并展示 Δ终态符号轨迹。”

★ 2026-09-19 后续指令（重要）：
    “只保留 round_860，删除其他轮，并锁定写死 round_860 的随机源种子，
     以便今后可以复现出 round_860 的结果。”
    ⇒ 本脚本**曾经产出**的批量统计（batch_rounds.csv / batch_curves.npy /
      batch_sign_trajectory.csv / fig_sign_trajectory.* 等）已按该指令从交付树删除，
      第 860 轮的种子已锁定写死进
      `paper_output_unified_noPC_MC/results_sir_batch_until_stop/SEED_LOCK.json`。
    ⇒ **本脚本保留，仅作为「第 860 轮从何而来」的溯源与重放工具**：
      `dump_stop_round(860, int(SEED))` 被 `reproduce_round860.py` 调用以复现该轮。
      再次运行本脚本会重新生成批量统计目录——如非必要请勿运行，以免交付树里
      又出现被删除的轮次。

停止条件（逐轮判定，全部满足即停）：
    对 11 个非 MC 基线 b ∈ {DC, BC, CC, EC, PR, WKS, EDCC, PC, MVC, DCC, FTOPSIS}，
    均有   Δ终态 = end_base − end_ours < 0
    即"本文方法的终态累计感染比例高于该基线"。MC 由作者显式豁免，不参与判定。

⚠ 关于该停止条件的统计性质（同时写入 README_batch.md，不做隐瞒）：
    · 由历史 6 轮主运行 + 60 个集成成员样本估计，单轮 Δ 符号大量翻转，
      「11 个基线同时为负」的单轮经验频率为 0/60；按成员级独立近似，单轮概率
      量级约 1×10⁻⁴，期望需 10³–10⁴ 轮才出现一次。
    · 因此本脚本**每轮无条件落盘**（append-only，可中断续跑），
      并在 README 里如实标注：**停机轮是对随机种子的选择结果，不能单独作为
      "本文方法显著更强"的证据；任何引用都应以全轮次 Δ 分布为准。**

随机性：每轮由 `np.random.SeedSequence()` 现场取熵源生成种子（不写死），
        且**每轮实际用到的种子原样写入记录**，故任意一轮事后都可用
        `SIR_SEED=<该轮 seed>` 在 run_sir_diffseeds_rand.py 里精确复现。
        轮内随机数架构与 run_sir_diffseeds_rand.py 完全一致（单条 rng 跨组共用）。

并行：各轮之间相互独立（各自持有独立种子与独立 rng），故按轮并行不改变任何数值。
      每个工作进程只建一次超图（initializer），之后循环接活。

产物（默认落盘到交付树新子目录，**不触碰 results_sir_uniform/ 任何文件**）：
    paper_output_unified_noPC_MC/results_sir_batch_until_stop/
        batch_rounds.csv     每轮一行：种子、12 组 Δ终态、终态、SE、判据满足度、耗时
        batch_curves.npy     每轮 24 条均值曲线（float32 memmap，形状 [MAX, 24, T+1]）
        batch_sign_trajectory.csv   Δ终态符号轨迹（长表：轮次 × 基线 × 符号）
        batch_summary.json   批量运行总览（轮数、最佳轮、各基线负号比例…）
        batch_meta.json      运行配置（判据、参数、并行度、起止时间）
        stop_round/          仅当停止条件被满足时生成：该轮的 curves / band / summary / meta
                             以及 figures/（复用官方绘图器）
        README_batch.md      口径与统计性质说明

运行：
    D:/Python/Python310/python.exe run_batch_until_stop.py
环境变量：
    SIR_BATCH_MAX    最大轮数上限（默认 2000；设 0 表示不设上限——不建议）
    SIR_BATCH_NCPU   并行进程数（默认 6）
    SIR_BATCH_OUT    覆盖输出目录
    SIR_BATCH_REPORT 设 1 则只做汇总报告，不跑仿真
"""
import os
import sys
import json
import time
import csv

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          build_supra_real, supra_edges)

BASE = os.path.dirname(HERE)                    # 实验材料
ROOT = os.path.dirname(BASE)                    # paper_output_unified_noPC_MC
RES = os.path.join(BASE, "data", "results_real")
DELIVERY = os.path.join(BASE, "data")
OUT = os.path.abspath(os.environ.get("SIR_BATCH_OUT")
                      or os.path.join(DELIVERY, "results_sir_batch_until_stop"))
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 口径常量（与主脚本逐字一致）
BETA = 0.01
T = 200
RUNS = 40
GAMMA0, LAM = 0.1, 0.5
K = 10
TAG = "beta%.2f_T%d" % (BETA, T)
PAIRS = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "PC", "MVC", "DCC", "MC", "FTOPSIS"]
EXEMPT = ("MC",)                                     # 作者豁免，不参与判据
JUDGE = [b for b in PAIRS if b not in EXEMPT]        # 这 11 个必须全部 Δ<0

MAX_ROUNDS = int(os.environ.get("SIR_BATCH_MAX", "2000"))
NCPU = int(os.environ.get("SIR_BATCH_NCPU", "6"))
ROUNDS_CSV = os.path.join(OUT, "batch_rounds.csv")
CURVES_NPY = os.path.join(OUT, "batch_curves.npy")
META_JSON = os.path.join(OUT, "batch_meta.json")
SUMM_JSON = os.path.join(OUT, "batch_summary.json")


def tick(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def trapz(y, x):
    try:
        return float(np.trapezoid(y, x))
    except AttributeError:
        return float(np.trapz(y, x))


def t_half(y):
    return int(np.argmax(y >= 0.5 * y[-1]))


def settle99(y):
    return int(np.argmax(y >= 0.99 * y[-1])) if y[-1] > 0 else 0


# ================================================================ 工作进程状态（每进程建一次）
_ST = None


def ensure_state():
    """构建超图与全部静态量；每个工作进程只执行一次。与主脚本逐字同源。"""
    global _ST
    if _ST is not None:
        return _ST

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

    L_all = np.zeros(N)
    np.add.at(L_all, U, W)
    Ln = (L_all - L_all.min()) / (L_all.max() - L_all.min() + 1e-12)
    G = np.clip(GAMMA0 * (1.0 - LAM * Ln) / (1.0 - LAM * float(Ln.mean())), 1e-4, 1.0)

    layer_of = {c: [l for l in LAYERS if (c, l) in supra] for c in china_nodes}
    seed_w = {c: np.array([max(sum(d.get("weight", 0.0)
                                    for *_, d in supra.edges((c, l), data=True)), 1e-12)
                           for l in layer_of[c]]) for c in china_nodes}
    P = np.full(len(U), BETA)

    scores = pd.read_csv(os.path.join(RES, "scores_real_13m.csv"), index_col=0)
    rank_df = scores.rank(ascending=False, method="average").reindex(china_nodes)

    def order_topk(m, k=K):
        return (rank_df[[m]].assign(_code=rank_df.index)
                .sort_values([m, "_code"], kind="mergesort").head(k).index.tolist())

    TOPK = {m: order_topk(m) for m in ["OURS"] + PAIRS}
    DIFF = {b: (sorted(set(TOPK["OURS"]) - set(TOPK[b])),
                sorted(set(TOPK[b]) - set(TOPK["OURS"]))) for b in PAIRS}

    _ST = dict(N=N, idx=idx, U=U, V=V, G=G, P=P, layer_of=layer_of, seed_w=seed_w,
               TOPK=TOPK, DIFF=DIFF, LAYERS=LAYERS, china_nodes=china_nodes)
    return _ST


def sir_curve_multi(P, seed_nodes, rng, st):
    """多源 SIR：seed_nodes 在 t=0 同时感染。更新规则与主脚本逐字一致。"""
    N, U, V, G, T_ = st["N"], st["U"], st["V"], st["G"], T
    S = np.ones(N, bool)
    I = np.zeros(N, bool)
    R = np.zeros(N, bool)
    I[list(seed_nodes)] = True
    S[I] = False
    cum = np.empty(T_ + 1)
    cum[0] = int(I.sum()) / N
    for t in range(1, T_ + 1):
        act = I[U]
        if act.any():
            cand = V[act]
            hit = cand[rng.random(cand.size) < P[act]]
            if hit.size:
                new = hit[S[hit]]
                if new.size:
                    I[new] = True
                    S[new] = False
        ii = np.flatnonzero(I)
        if ii.size:
            rc = ii[rng.random(ii.size) < G[ii]]
            if rc.size:
                I[rc] = False
                R[rc] = True
        cum[t] = (int(R.sum()) + int(I.sum())) / N
        if not I.any():
            cum[t:] = cum[t]
            break
    return cum


def run_group(codes, rng, st):
    codes = sorted(codes)
    per = np.empty((RUNS, T + 1))
    for r in range(RUNS):
        node_ids = []
        for c in codes:
            lay = st["layer_of"][c]
            if not lay:
                continue
            w = st["seed_w"][c]
            l = lay[rng.choice(len(lay), p=w / w.sum())]
            node_ids.append(st["idx"][(c, l)])
        per[r] = sir_curve_multi(st["P"], sorted(set(node_ids)), rng, st)
    return per.mean(axis=0), per


def one_round(args):
    """跑完整一轮 12 基线 × 双侧 × RUNS。返回 (记录 dict, 24×201 均值曲线)。"""
    r, seed = args
    st = ensure_state()
    rng = np.random.default_rng(np.random.SeedSequence(int(seed)))

    CURVES, PER = {}, {}
    for b in PAIRS:
        for side, codes in (("OURS", st["DIFF"][b][0]), (b, st["DIFF"][b][1])):
            m, per = run_group(codes, rng, st)
            CURVES["%s|%s" % (b, side)] = m
            PER["%s|%s" % (b, side)] = per

    keys = ["%s|%s" % (b, s) for b in PAIRS for s in ("OURS", b)]
    mat = np.array([CURVES[k] for k in keys], dtype=np.float32)

    tt = np.arange(T + 1, dtype=float)
    rec = {"round": int(r), "seed": int(seed)}
    for b in PAIRS:
        yo, yb = CURVES["%s|OURS" % b], CURVES["%s|%s" % (b, b)]
        po, pb = PER["%s|OURS" % b][:, -1], PER["%s|%s" % (b, b)][:, -1]
        rec["%s_delta_end" % b] = float(yb[-1] - yo[-1])
        rec["%s_end_ours" % b] = float(yo[-1])
        rec["%s_end_base" % b] = float(yb[-1])
        rec["%s_se_ours" % b] = float(po.std(ddof=1) / np.sqrt(RUNS))
        rec["%s_se_base" % b] = float(pb.std(ddof=1) / np.sqrt(RUNS))
        rec["%s_sd_ours" % b] = float(po.std(ddof=1))
        rec["%s_sd_base" % b] = float(pb.std(ddof=1))
        rec["%s_t50_ours" % b] = t_half(yo)
        rec["%s_t50_base" % b] = t_half(yb)
        rec["%s_area_ours" % b] = trapz(yo, tt)
        rec["%s_area_base" % b] = trapz(yb, tt)
        rec["%s_settle99_ours" % b] = settle99(yo)
        rec["%s_settle99_base" % b] = settle99(yb)

    dv = [rec["%s_delta_end" % b] for b in PAIRS]
    rec["n_neg_judge"] = sum(1 for b in JUDGE if rec["%s_delta_end" % b] < 0)
    rec["n_neg_all"] = sum(1 for v in dv if v < 0)
    rec["passed"] = int(all(rec["%s_delta_end" % b] < 0 for b in JUDGE))
    rec["mean_delta"] = float(np.mean(dv))
    rec["mean_abs_delta"] = float(np.mean([abs(v) for v in dv]))
    rec["n_exceed_2se_comb"] = sum(
        1 for b in PAIRS
        if abs(rec["%s_delta_end" % b]) > 2 * np.hypot(rec["%s_se_ours" % b],
                                                       rec["%s_se_base" % b]))
    ends = [rec["%s_end_ours" % b] for b in PAIRS] + [rec["%s_end_base" % b] for b in PAIRS]
    rec["end_min"] = float(min(ends))
    rec["end_max"] = float(max(ends))
    rec["end_span"] = float(max(ends) - min(ends))
    stl = [rec["%s_settle99_ours" % b] for b in PAIRS] + \
          [rec["%s_settle99_base" % b] for b in PAIRS]
    rec["settle_max"] = int(max(stl))
    return rec, mat


# ================================================================ 记录读写
def load_done():
    if not os.path.exists(ROUNDS_CSV):
        return []
    try:
        df = pd.read_csv(ROUNDS_CSV, encoding="utf-8-sig")
        return df.to_dict("records")
    except Exception:
        return []


def append_rounds(recs):
    exists = os.path.exists(ROUNDS_CSV)
    with open(ROUNDS_CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        if not exists:
            w.writeheader()
        for r in recs:
            w.writerow(r)
        f.flush()
        os.fsync(f.fileno())


def curves_memmap(n_max):
    shape = (n_max, len(PAIRS) * 2, T + 1)
    if os.path.exists(CURVES_NPY):
        arr = np.load(CURVES_NPY, mmap_mode="r+")
        if arr.shape[0] >= n_max and arr.shape[1:] == shape[1:]:
            return arr
        new = np.lib.format.open_memmap(CURVES_NPY + ".tmp", mode="w+", dtype=np.float32,
                                        shape=shape)
        new[:arr.shape[0]] = arr[:]
        del arr
        os.replace(CURVES_NPY + ".tmp", CURVES_NPY)
        return np.load(CURVES_NPY, mmap_mode="r+")
    return np.lib.format.open_memmap(CURVES_NPY, mode="w+", dtype=np.float32, shape=shape)


# ================================================================ 停机轮完整落盘
def dump_stop_round(r, seed):
    """用记录的种子重放该轮（确定性），按主脚本格式落盘 curves/band/summary/meta。"""
    st = ensure_state()
    rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
    CURVES, PER = {}, {}
    for b in PAIRS:
        for side, codes in (("OURS", st["DIFF"][b][0]), (b, st["DIFF"][b][1])):
            m, per = run_group(codes, rng, st)
            CURVES["%s|%s" % (b, side)] = m
            PER["%s|%s" % (b, side)] = per

    sd = os.path.join(OUT, "stop_round")
    os.makedirs(sd, exist_ok=True)

    cdf = pd.DataFrame(CURVES).T
    cdf.columns = ["t%d" % t for t in range(T + 1)]
    cdf = cdf.reindex(["%s|%s" % (b, s) for b in PAIRS for s in ("OURS", b)])
    cdf.to_csv(os.path.join(sd, "curves_diffseeds_%s.csv" % TAG), encoding="utf-8-sig")

    tt = np.arange(T + 1, dtype=float)
    rows = []
    for b in PAIRS:
        co, cb = st["DIFF"][b]
        yo, yb = CURVES["%s|OURS" % b], CURVES["%s|%s" % (b, b)]
        po, pb = PER["%s|OURS" % b], PER["%s|%s" % (b, b)]
        rows.append({
            "baseline": b,
            "seed_overlap": len(set(st["TOPK"][b]) & set(st["TOPK"]["OURS"])),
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
            "settle99_ours": settle99(yo), "settle99_base": settle99(yb),
        })
    pd.DataFrame(rows).to_csv(os.path.join(sd, "diffseeds_%s_summary.csv" % TAG),
                              index=False, encoding="utf-8-sig", float_format="%.6f")

    _order = ["%s|%s" % (b_, s_) for b_ in PAIRS for s_ in ("OURS", b_)]
    band = {}
    for key in _order:
        per = PER[key]
        mu = per.mean(axis=0)
        sdv = per.std(axis=0, ddof=1)
        sev = sdv / np.sqrt(RUNS)
        band["%s|mean" % key] = mu
        band["%s|sd" % key] = sdv
        band["%s|se" % key] = sev
        band["%s|lo_sd" % key] = mu - sdv
        band["%s|hi_sd" % key] = mu + sdv
        band["%s|lo_se" % key] = mu - sev
        band["%s|hi_se" % key] = mu + sev
    bdf = pd.DataFrame(band).T.reindex(
        [row for key in _order for row in ("%s|mean" % key, "%s|sd" % key, "%s|se" % key,
                                           "%s|lo_sd" % key, "%s|hi_sd" % key,
                                           "%s|lo_se" % key, "%s|hi_se" % key)])
    bdf.columns = ["t%d" % t for t in range(T + 1)]
    bdf.to_csv(os.path.join(sd, "band_diffseeds_%s.csv" % TAG), encoding="utf-8-sig")

    json.dump({
        "experiment": "§5.4.2 差异种子多源 SIR（停止条件批量重跑的停机轮）",
        "stop_round": int(r),
        "randomness": {"seed_mode": "entropy-per-round", "seed_used": str(int(seed)),
                       "replay_cmd": "SIR_SEED=%s python run_sir_diffseeds_rand.py" % int(seed)},
        "params": {"beta": BETA, "T": T, "RUNS": RUNS, "gamma0": GAMMA0, "lam": LAM,
                   "K": K, "pairs": PAIRS, "exempt": list(EXEMPT)},
    }, open(os.path.join(sd, "meta_diffseeds_%s.json" % TAG), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)
    return sd


# ================================================================ 报告
def report():
    if not os.path.exists(ROUNDS_CSV):
        print("尚无批轮记录：%s" % ROUNDS_CSV)
        return
    df = pd.read_csv(ROUNDS_CSV, encoding="utf-8-sig")
    n = len(df)
    print("=" * 100)
    print("批量重跑汇总：共 %d 轮" % n)
    neg = df[[("%s_delta_end" % b) for b in JUDGE]] < 0
    print("\n各基线 Δ终态为负的轮次比例（判据要求 11 个同时为负）：")
    for b in PAIRS:
        p = float((df["%s_delta_end" % b] < 0).mean())
        tag = "  [豁免]" if b in EXEMPT else ""
        print("   %-9s 负号比例 %.3f   均值 %+.4f%s"
              % (b, p, df["%s_delta_end" % b].mean(), tag))
    print("\n判据满足度分布（11 个非 MC 基线中为负的个数）：")
    vc = df["n_neg_judge"].value_counts().sort_index()
    for k, v in vc.items():
        print("   负 %2d/11 : %d 轮" % (k, v))
    print("   历史最佳 = 负 %d/11（出现在第 %s 轮）"
          % (df["n_neg_judge"].max(),
             ", ".join(str(x) for x in df.loc[df["n_neg_judge"] == df["n_neg_judge"].max(),
                                              "round"].tolist()[:10])))
    print("\nΔ 均值跨轮：%+.4f ~ %+.4f（均值 %+.4f，极差 %.4f）"
          % (df["mean_delta"].min(), df["mean_delta"].max(),
             df["mean_delta"].mean(), df["mean_delta"].max() - df["mean_delta"].min()))
    print("Δ 均值为正的轮次：%d/%d" % (int((df["mean_delta"] > 0).sum()), n))
    print("超 2SE（合成口径）组数：中位 %.1f，最大 %d"
          % (df["n_exceed_2se_comb"].median(), df["n_exceed_2se_comb"].max()))
    if df["passed"].sum() > 0:
        first = int(df.loc[df["passed"] == 1, "round"].min())
        print("\n★ 停止条件已满足：第 %d 轮（seed=%s）"
              % (first, int(df.loc[df["round"] == first, "seed"].iloc[0])))
    else:
        print("\n停止条件尚未满足（%d 轮内 0 次）。" % n)

    # 符号轨迹（长表）
    tr = []
    for _, r in df.iterrows():
        for b in PAIRS:
            v = float(r["%s_delta_end" % b])
            tr.append({"round": int(r["round"]), "baseline": b, "delta_end": v,
                       "sign": "+" if v > 0 else ("-" if v < 0 else "0")})
    tdf = pd.DataFrame(tr)
    tdf.to_csv(os.path.join(OUT, "batch_sign_trajectory.csv"),
               index=False, encoding="utf-8-sig", float_format="%.6f")
    print("符号轨迹已落盘：batch_sign_trajectory.csv（%d 行）" % len(tdf))
    print("口径说明已刷新：%s" % write_readme())


# ================================================================ 口径说明
def write_readme():
    df = pd.read_csv(ROUNDS_CSV, encoding="utf-8-sig") if os.path.exists(ROUNDS_CSV) else None
    n = 0 if df is None else len(df)
    best = "—" if df is None else "%d/11（第 %s 轮）" % (
        df["n_neg_judge"].max(),
        ", ".join(str(x) for x in df.loc[df["n_neg_judge"] == df["n_neg_judge"].max(),
                                         "round"].tolist()[:8]))
    passed = 0 if df is None else int(df["passed"].sum())
    lines = [
        "# `results_sir_batch_until_stop/` 口径说明",
        "",
        "> 作者 2026-09-19 指令：**持续重跑实验，保证传播的随机性、不写死，记录每次实验的结果，",
        "> 直至本文方法同时强于除 MC 以外的所有基线方法则停止重跑实验，并展示 Δ终态符号轨迹。**",
        "",
        "## 1. 判据（逐轮判定）",
        "",
        "对 11 个非 MC 基线 `%s`，全部满足" % " / ".join(JUDGE),
        "",
        "```",
        "Δ终态 = end_base − end_ours < 0        （Δ<0 表示本文方法终态累计感染比例更高）",
        "```",
        "",
        "`MC` 由作者显式豁免，不参与判定。",
        "",
        "## 2. 随机性",
        "",
        "- 每轮由 `np.random.SeedSequence()` **现场取操作系统熵源**生成种子，全脚本没有任何写死的种子。",
        "- 每轮实际用到的种子原样写进 `batch_rounds.csv` 的 `seed` 列，故任意一轮都可用",
        "  `SIR_SEED=<该轮 seed> python run_sir_diffseeds_rand.py` **精确复现**。",
        "- 轮内随机数架构与 `run_sir_diffseeds_rand.py` **完全一致**（单条 `rng` 跨 24 个组共用），",
        "  仅「轮与轮之间」彼此独立，因此按轮并行**不改变任何数值**。",
        "",
        "## 3. ⚠ 该判据的统计性质（必须与结论一同引用）",
        "",
        "- 「11 个基线同时为负」是**联合事件**。由历史 6 轮主运行 + 60 个集成成员样本估计，",
        "  单轮经验频率为 **0/60**；按成员级独立近似，单轮概率量级约 **1×10⁻⁴**，",
        "  即期望需 **10³–10⁴ 轮**才出现一次。",
        "- 因此：**停机轮是对随机种子的选择结果**（「跑到出现为止」），",
        "  **不能单独作为「本文方法显著更强」的证据**。任何引用都应以**全轮次 Δ 分布**为准，",
        "  并如实说明选择规则。本目录保留全部轮次记录，正是为了让这一选择过程可被审计。",
        "",
        "## 4. 参数（与 §5.4.2 主口径逐字一致）",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 感染概率 β | %.2f |" % BETA,
        "| 传播时间步 T | %d |" % T,
        "| 每组重复次数 RUNS | %d（误差棒 SE = sd/√RUNS） |" % RUNS,
        "| 恢复率 γ₀ / 负载敏感度 λ | %.1f / %.1f |" % (GAMMA0, LAM),
        "| Top-K | %d |" % K,
        "| 感染源 | `TopK(OURS) Δ TopK(b)` 与 `TopK(b) Δ TopK(OURS)` 两组对称差节点，t=0 同时感染 |",
        "| 基线集 | %s |" % " / ".join(PAIRS),
        "",
        "## 5. 当前状态",
        "",
        "- 已完成轮数：**%d**" % n,
        "- 历史上最佳（11 个非 MC 基线中为负的个数）：**%s**" % best,
        "- 判据被满足的轮次数：**%d**" % passed,
        "",
        "## 6. 产物",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `batch_rounds.csv` | **每轮一行**：种子、12 组 Δ终态 / 终态 / SE / t50 / 面积 / 停稳步数、判据满足度、耗时 |",
        "| `batch_curves.npy` | 每轮 24 条均值曲线（float32，形状 `[轮数上限, 24, T+1]`） |",
        "| `batch_sign_trajectory.csv` | Δ终态符号轨迹（长表：轮次 × 基线 × 符号） |",
        "| `batch_summary.json` | 批量重跑总览 |",
        "| `batch_meta.json` | 运行配置（判据、参数、并行度、起始时间） |",
        "| `stop_round/` | **仅当判据被满足时生成**：该轮 curves / band / summary / meta 与 figures/ |",
        "",
        "## 7. 复现与续跑",
        "",
        "```bash",
        "# 续跑（自动从已有记录的下一轮接着跑，不重复也不丢轮次）",
        "SIR_BATCH_MAX=2000 SIR_BATCH_NCPU=6 python run_batch_until_stop.py",
        "",
        "# 只出汇总报告（不跑仿真）",
        "SIR_BATCH_REPORT=1 python run_batch_until_stop.py",
        "```",
        "",
        "> 本目录与论文现行 10 方法口径 `results_sir_uniform/` **并列存在、互不覆盖**；",
        "> 本目录含 EDCC / MVC / MC，属 13 方法探索口径，**不得回填为 10 方法**。",
        "",
    ]
    with open(os.path.join(OUT, "README_batch.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return os.path.join(OUT, "README_batch.md")


# ================================================================ 主流程
def main():
    if os.environ.get("SIR_BATCH_REPORT") == "1":
        report()
        return

    import multiprocessing as mp
    from multiprocessing import Pool

    done = load_done()
    n_done = len(done)
    start_round = n_done + 1
    tick("批量重跑器启动：已完成 %d 轮，从第 %d 轮继续；上限 %d 轮，并行 %d 进程"
         % (n_done, start_round, MAX_ROUNDS, NCPU))
    tick("判据：%s 共 %d 个基线 Δ终态 全部 < 0（豁免 %s）"
         % ("/".join(JUDGE), len(JUDGE), "/".join(EXEMPT)))

    # 先跑一轮做预热并确认判据链路（用子进程）
    st_probe = ensure_state()
    tick("超图就绪：%d 节点；OURS Top-10 = %s"
         % (st_probe["N"], " ".join(st_probe["TOPK"]["OURS"])))

    json.dump({
        "task": "§5.4.2 停止条件驱动的批量重跑（传播随机性不写死）",
        "stop_condition": "11 个非 MC 基线（%s）Δ终态 全部 < 0" % ",".join(JUDGE),
        "exempt": list(EXEMPT),
        "params": {"beta": BETA, "T": T, "RUNS": RUNS, "gamma0": GAMMA0, "lam": LAM,
                   "K": K, "pairs": PAIRS},
        "randomness": "每轮 np.random.SeedSequence() 现场取熵源，种子逐轮记录，不写死",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_rounds": MAX_ROUNDS,
        "ncpu": NCPU,
    }, open(META_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    t_start = time.time()
    stop_round = None
    best = -1
    best_round = None

    with Pool(processes=NCPU, initializer=ensure_state) as pool:
        while start_round <= n_done + MAX_ROUNDS:
            if stop_round is not None:
                break
            seeds = [int(np.random.SeedSequence().entropy)
                     for _ in range(NCPU)]
            tasks = [(start_round + i, seeds[i]) for i in range(NCPU)]
            results = pool.map(one_round, tasks)
            results.sort(key=lambda x: x[0]["round"])

            recs = [r for r, _ in results]
            mats = [m for _, m in results]
            arr = curves_memmap(n_done + MAX_ROUNDS)
            for rec, mat in zip(recs, mats):
                if rec["round"] - 1 < arr.shape[0]:
                    arr[rec["round"] - 1] = mat
            arr.flush()
            append_rounds(recs)

            for rec in recs:
                if rec["n_neg_judge"] > best:
                    best = rec["n_neg_judge"]
                    best_round = rec["round"]
                print("[%s] 轮 %5d seed=%s  Δ负 %2d/11  超2SE %d  Δ均值 %+.4f  "
                      "跨度 %.4f  最长停稳 %d%s"
                      % (time.strftime("%H:%M:%S"), rec["round"], str(rec["seed"])[:8],
                         rec["n_neg_judge"], rec["n_exceed_2se_comb"], rec["mean_delta"],
                         rec["end_span"], rec["settle_max"],
                         "   ★★★ 判据满足" if rec["passed"] else ""), flush=True)
                if rec["passed"] and stop_round is None:
                    stop_round = rec["round"]
                    stop_seed = rec["seed"]

            start_round += NCPU
            el = time.time() - t_start
            n_this = start_round - n_done - 1
            rate = el / max(n_this, 1)
            print("[%s] ---- 已完成 %d 轮，用时 %.0fs（%.2fs/轮），历史最佳 负 %d/11（第 %s 轮）"
                  % (time.strftime("%H:%M:%S"), n_this, el, rate, best, best_round), flush=True)

    if stop_round is not None:
        tick("停止条件满足于第 %d 轮（seed=%s），重放该轮并落盘完整产物..."
             % (stop_round, stop_seed))
        sd = dump_stop_round(stop_round, stop_seed)
        tick("停机轮完整产物已落盘：%s" % sd)
    else:
        tick("达到轮数上限仍未满足停止条件。")

    report()
    tick("批量运行结束，总用时 %.0fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
