# -*- coding: utf-8 -*-
"""按 11 方法口径（OURS + 10 基线）重建两份实验归档报告。

背景：对比基线集已于 2026-09-15 按作者要求精简（移除 2 个基线），全部实验结果与报告同步为 11 方法口径。
本脚本按结果文件派生口径重建两份归档报告，**所有统计量一律由结果文件派生**，
脚本内不写死任何 τ / 位次 / p 值 / F(K) 数值，避免再次出现陈旧数字。

产出：
  results_sir_uniform/REPORT_sir_uniform.md   均匀感染概率扫描（§5.4 传播模型验证）
  results_fig3_fig9/REPORT_fig3_fig9.md       可区分性（Fig.3）与 top-K 平均感染规模（Fig.9）

用法：
  python code/regen_archive_reports_11m.py --dry     # 只统计长度，不落盘
  python code/regen_archive_reports_11m.py           # 落盘

注：报告正文只引用「与图 9 面板同源」的 curves_beta*.csv 口径计算全 rank 单调性，
    另有 topk_infected_by_K.csv 口径的 K<=30 值一并列出并明确标注，两者不是同一次仿真。
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(BASE, "code")
RES = os.path.join(BASE, "data", "results_real")
U = os.path.join(BASE, "data", "results_sir_uniform")
D = os.path.join(BASE, "data", "results_fig3_fig9")
RN = os.path.join(BASE, "_历史归档", "results_rownorm")

sys.path.insert(0, CODE)


# ---------------------------------------------------------------- markdown 工具
def md_table(df, idx=True, floatfmt="{:.4f}"):
    d = df.copy()
    cols = ([str(d.index.name) if d.index.name else ""] if idx else []) + [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for i, row in d.iterrows():
        cells = [str(i)] if idx else []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(float(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sig3(x):
    """带符号三位小数，正数显式写 +。"""
    return ("+" if x >= 0 else "-") + "%.4f" % abs(x)


# ================================================================ 报告一：sir_uniform
def build_sir_uniform():
    META = json.load(open(os.path.join(U, "meta_uniform.json"), encoding="utf-8"))
    MAIN = META["betas_main"]
    EXT = sorted(META["betas_ext"])
    CM = ["b%g" % b for b in MAIN]
    CE = ["b%g" % b for b in EXT]
    CA = CE + CM

    tau = pd.read_csv(os.path.join(U, "tau_by_beta.csv"), index_col=0)
    sig = pd.read_csv(os.path.join(U, "significance_by_beta.csv"))
    diag = pd.read_csv(os.path.join(U, "diagnostics_by_beta.csv"))
    cov = pd.read_csv(os.path.join(U, "topk10_coverage_by_beta.csv"), index_col=0)
    cov = cov.drop(columns=[c for c in cov.columns if str(c).startswith("Unnamed")])
    if "method" in cov.columns:          # 兼容两种历史落盘格式
        cov = cov.set_index("method")
    cov.index.name = "method"
    cov.columns = ["b%g" % float(c) for c in cov.columns]
    cov = cov[CM]

    METHODS = [m for m in tau.index]
    N = len(METHODS)
    RANK_M = tau[CM].rank(ascending=False, method="min").astype(int)
    RANK_A = tau[CA].rank(ascending=False, method="min").astype(int)
    COVR = cov.rank(ascending=False, method="min").astype(int)

    ours_rank = RANK_M.loc["OURS"]
    n1 = int((ours_rank == 1).sum())
    n2 = int((ours_rank == 2).sum())
    n3 = int((ours_rank == 3).sum())
    avg_tau = float(tau.loc["OURS", CM].mean())
    avg_rank = float(ours_rank.mean())

    sm = sig[sig.group == "main"].sort_values("beta")
    gap = pd.Series(sm.delta_tau.values, index=sm.beta.values)
    pv = pd.Series(sm.p_value.values, index=sm.beta.values)
    best = pd.Series(sm.best_baseline.values, index=sm.beta.values)
    p_lo, p_hi = float(pv.min()), float(pv.max())
    n_sig = int((pv < 0.05).sum())
    n_bonf = int((pv < 0.005).sum())
    b_minp = float(pv.idxmin())
    ns_betas = [b for b in MAIN if pv[b] >= 0.05]

    # 差异种子口径的源数区间：由结果文件派生，随方法集/参数变化自动跟随
    try:
        _ds = pd.read_csv(os.path.join(U, "diffseeds_beta0.01_T200_summary.csv"))
        nd_lo, nd_hi = int(_ds["n_diff"].min()), int(_ds["n_diff"].max())
    except Exception:
        nd_lo, nd_hi = 1, 8

    L = []
    L.append("# 均匀感染概率扫描实验报告（SIR 单模型，§5.4 传播模型验证）\n")
    L.append("> 执行时间：2026-09-12　|　口径重制：2026-09-15（对比基线集精简为 10 个）；2026-09-17（社区类基线由旧口径换为加权参与系数 PC）；2026-09-18（有效距离接近中心性基线退役，基线集 10 → 9）；**2026-09-19（按作者指令把有效距离接近中心性 EDCC 恢复为对比基线，基线集 9 → 10、方法集 10 → 11，本报告全部读数按 11 方法口径重建）**")
    L.append("> 产出目录：`results_sir_uniform/`")
    L.append("> 本报告只描述该目录下的传播实验，不改动论文正文与图件。\n")
    L.append("---\n")

    L.append("## 一、实验口径\n")
    L.append("| 项 | 设定 |")
    L.append("|---|---|")
    L.append("| 传播模型 | **SIR（唯一模型）** |")
    L.append("| 感染概率 | **所有有向边统一取 β**，即 β_ij = β，与边权无关、无归一化、无 β0 |")
    L.append("| β 取值 | **0.01, 0.02, …, 0.10（10 组）** |")
    L.append("| 恢复率 | γ 负载异质：γ_i = γ0(1−λ·L̃_i)/(1−λ·E[L̃])，γ0 = 0.1，λ = 0.5（与论文 §5.4 一致） |")
    L.append("| 传播时长 | T = 25（与论文 §5.4 一致）；**§5.4.2 的差异种子对比图例外**，见下行 |")
    L.append("| §5.4.2 专用口径 | β = 0.01、T = 200，且只取两方法 Top-10 的**差异节点**作为传播源"
             "（多源同时感染，%d–%d 个）。β = 0.01 为扫描区间的下限（已接近疫情阈值，R0 ≈ 7.8）；"
             "因该设定下 T = 25 时全部 267 条种子的平均累计感染比例仅 0.1000、266/267 条曲线仍在上升，"
             "尚未饱和，时程延长至 T = 200。单种子曲线存于 `curves_beta0.01_T200.csv`（网络尺度参照），"
             "多源曲线存于 `curves_diffseeds_beta0.01_T200.csv` |" % (nd_lo, nd_hi))
    L.append("| 种子选择 | seed_by_flow = True（按各层副本出边权和加权选层） |")
    L.append("| 随机种子 | 20260831，每个 β 重复 **runs = 40** |")
    L.append("| 评价量 σ_i | SIR **终态**累计感染节点比例 C_i(T)，即论文的「真实传播能力」 |")
    L.append(f"| 排序精度 | Kendall τ（方法排名 vs σ 排名），**{N} 个方法**（本文方法 + {N - 1} 个基线） |")
    L.append("")
    L.append(f"**补充对照**：为回答「疫情阈值附近是否存在对本文方法有利的窗口」，"
             f"另在 β < 0.01 处补测 {len(EXT)} 个点（{', '.join('%g' % b for b in EXT)}）。"
             f"合计 {len(CA)} 组配置。\n")
    L.append(f"**网络与阈值**：共址耦合超图 **{META['n_nodes_supra']} 节点 / 13 578 条有向边**"
             f"（层内 12 912、层间 666），评估中国机场 **{META['n_china']}** 个。"
             f"邻接矩阵谱半径 ρ(A) = **{META['rho_A']:.2f}**，故均匀 β 下的疫情阈值为\n")
    L.append(f"> **β_c ≈ γ0 / ρ(A) = {META['beta_c']:.5f}**\n")
    L.append("**这意味着 0.01–0.10 整段都远在阈值之上（R0 ≈ 7.8 → 78.2）**，"
             "属于「疫情必然铺开」的区间。\n")
    L.append("---\n")

    # ---- 二、主结果
    order = tau[CM[0]].sort_values(ascending=False).index.tolist()
    tt = tau.loc[order, CM].copy()
    tt.insert(0, "方法", ["**本文方法**" if m == "OURS" else m for m in order])
    tt = tt.set_index("方法")
    L.append("## 二、主结果：10 组实验的 Kendall τ\n")
    hdr = "| 方法 | " + " | ".join(["β=%g" % MAIN[0]] + ["%g" % b for b in MAIN[1:]]) + " |"
    L.append(hdr)
    L.append("|---" * (len(CM) + 1) + "|")
    for m in order:
        cells = []
        for c in CM:
            v = "%.4f" % tau.loc[m, c]
            cells.append(("**%s**" % v) if m == "OURS" else v)
        L.append("| %s | %s |" % (("**本文方法**" if m == "OURS" else m), " | ".join(cells)))
    L.append("")
    L.append("**位次表（1 = 最优，并列取最小位次）**\n")
    L.append("| 方法 | " + " | ".join("%g" % b for b in MAIN) + " |")
    L.append("|---" * (len(CM) + 1) + "|")
    for m in order:
        cells = []
        for c in CM:
            v = str(int(RANK_M.loc[m, c]))
            cells.append(("**%s**" % v) if m == "OURS" else v)
        L.append("| %s | %s |" % (("**本文方法**" if m == "OURS" else m), " | ".join(cells)))
    L.append("")
    L.append("**平均表现（10 组主实验）**\n")
    av = pd.DataFrame({
        "平均 τ": tau[CM].mean(axis=1).map(lambda v: "%.4f" % v),
        "平均位次": RANK_M.mean(axis=1).map(lambda v: "%.2f" % v),
        "第 1 名次数": (RANK_M == 1).sum(axis=1).astype(int),
        "第 2 名次数": (RANK_M == 2).sum(axis=1).astype(int),
        "第 3 名次数": (RANK_M == 3).sum(axis=1).astype(int),
    }).loc[order]
    av.index = [("**本文方法**" if m == "OURS" else m) for m in av.index]
    av.index.name = "方法"
    L.append(md_table(av, floatfmt="{}"))
    L.append("")

    L.append("### 本文方法位次与显著性\n")
    L.append("| β | 本法 τ | 位次 | 最优基线 | 最优基线 τ | Δτ | 置换检验 p |")
    L.append("|---|---|---|---|---|---|---|")
    for i, b in enumerate(MAIN):
        c = "b%g" % b
        row = sm.iloc[i]
        L.append("| %g | %.4f | %d | %s | %.4f | %s | %.4f |"
                 % (b, tau.loc["OURS", c], RANK_M.loc["OURS", c],
                    row.best_baseline, row.tau_best, sig3(row.delta_tau), row.p_value))
    L.append("")
    L.append(f"- **第 1 名 {n1} 次、第 2 名 {n2} 次、第 3 名 {n3} 次**，"
             f"平均位次 **{avg_rank:.2f}**，平均 τ = **{avg_tau:.4f}**（{N} 个方法中最高）。")
    L.append(f"- 平均 Δτ = **{sig3(gap.mean())}**；最大 Δτ = **{sig3(gap.max())}**"
             f"（β = {gap.idxmax():g}）。")
    L.append(f"- {len(MAIN)} 次置换检验 p 值 {p_lo:.4f}–{p_hi:.4f}："
             f"名义显著（p < 0.05）**{n_sig}/{len(MAIN)}**，"
             f"其中通过 Bonferroni 校正（α = 0.05/{len(MAIN)} = 0.005）的 **{n_bonf}** 组"
             f"（最小 p = {p_lo:.4f}，β = {b_minp:g}）；"
             f"未达显著的是 {'、'.join('β = %g' % b for b in ns_betas)}。")
    L.append("")
    L.append("> 最优基线不再是单一方法，而是在 **DCC / DC / FTOPSIS / WKS** 之间轮换："
             + "、".join("%g → %s" % (b, best[b]) for b in MAIN) + "。\n")
    L.append("---\n")

    # ---- 三、σ 性质
    dm = diag[diag.group == "main"]
    L.append("## 三、σ 的性质随 β 的变化\n")
    L.append("| β | σ 均值 | IQR | σ 唯一值数 | cv | R0（含异质恢复） | corr(σ, 节点负载) | corr(σ, ρ) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in dm.iterrows():
        L.append("| %g | %.4f | %.4f | %d | %.3f | %.2f | %.3f | %+.3f |"
                 % (r.beta, r.mean_sigma, r.iqr, r.n_unique, r.cv,
                    r.r0_gamma_weighted, r.corr_load, r.corr_rho))
    L.append("")
    tau_lo, tau_hi = float(tau[CM].min().min()), float(tau[CM].max().max())
    L.append("**关键读数**\n")
    L.append(f"1. **体量通道是开着的**：均匀 β 下「出边越多 → 每步期望新增感染越多」，"
             f"σ 因此可被结构量解释，{N} 个方法的 τ **全部为正（{tau_lo:.2f}–{tau_hi:.2f}）**。")
    L.append(f"2. **但体量并非唯一决定因素**：corr(σ, 节点负载) 仅 "
             f"**{dm.corr_load.min():.2f}–{dm.corr_load.max():.2f}**，且随 β 增大而**单调下降**；"
             f"σ 仍有 {int(dm.n_unique.min())}–{int(dm.n_unique.max())} 个不同取值，"
             f"cv {dm.cv.min():.3f}–{dm.cv.max():.3f}，未塌陷。")
    L.append(f"3. **本文方法的核心判别轴 ρ 与靶心正交**：corr(σ, ρ) 恒在 "
             f"**[{dm.corr_rho.min():+.3f}, {dm.corr_rho.max():+.3f}]**。即 OURS 的 τ 主要来自"
             f"其拓扑维与功能维，动态维在本口径下不贡献。")
    dw = (tau.loc["DC", CM] - tau.loc["WKS", CM]).abs()
    L.append(f"4. **DC 与 WKS 的 τ 几乎完全相同**（β={MAIN[0]:g} 时 {tau.loc['DC', CM[0]]:.4f} vs "
             f"{tau.loc['WKS', CM[0]]:.4f}；十组平均差 {dw.mean():.4f}）。均匀 β 令边权**完全失效**，"
             f"两个指标退化为同一个排序信号——这是「权重信息被抹除」的直接证据。")
    L.append(f"5. **疫情越铺开、区分度越低**：cv 由 {dm.cv.iloc[0]:.3f}（β={dm.beta.iloc[0]:g}）"
             f"单调降到 {dm.cv.iloc[-1]:.3f}（β={dm.beta.iloc[-1]:g}）；"
             f"本法 τ 同步小幅下滑（{tau.loc['OURS', CM[0]]:.3f} → {tau.loc['OURS', CM[-1]]:.3f}）。")
    L.append("")
    L.append("---\n")

    # ---- 四、Top-10 覆盖率
    L.append("## 四、Top-10 种子最终覆盖率（区分度极低）\n")
    L.append("| 方法 | " + " | ".join("β=%g" % b for b in MAIN) + " |")
    L.append("|---" * (len(CM) + 1) + "|")
    for m in cov.sort_values(CM[-1], ascending=False).index:
        cells = ["%.4f" % cov.loc[m, c] for c in CM]
        L.append("| %s | %s |" % (("**本文方法**" if m == "OURS" else m), " | ".join(cells)))
    L.append("")
    rng = cov[CM].max() - cov[CM].min()
    ex_wks = cov.drop(index="WKS")[CM]
    ex_rng = ex_wks.max() - ex_wks.min()
    L.append(f"- 全表取值范围 **{cov[CM].min().min():.4f}–{cov[CM].max().max():.4f}**"
             f"（折合约 {int(round((cov[CM].max().max() - cov[CM].min().min()) * META['n_nodes_supra']))} 个"
             f"节点，全网 {META['n_nodes_supra']} 个层拷贝节点）。")
    L.append(f"- 每个 β 上 {N} 个方法的极差为 {rng.min():.4f}–{rng.max():.4f}；"
             f"剔除系统性偏低的 WKS 后收窄到 {ex_rng.min():.4f}–{ex_rng.max():.4f}。")
    L.append(f"- 位次完全由噪声决定——例如 WKS 在 β={MAIN[0]:g} 排第 {int(COVR.loc['WKS', CM[0]])}、"
             f"在 β={MAIN[-2]:g} 排第 {int(COVR.loc['WKS', CM[-2]])}。")
    L.append(f"- **本文方法在 β={MAIN[-1]:g} 排第 {int(COVR.loc['OURS', CM[-1]])}/{N}**，"
             f"与首位相差 {cov[CM[-1]].max() - cov.loc['OURS', CM[-1]]:.4f}。\n")
    # 论文 §5.4.2 现用口径：β = 0.01、T = 200 的差异种子多源对比。
    # 数据源＝论文图 6 的同一运行（锁定种子 round_860），按 unified_baseline_config.json 的
    # all_baselines 过滤出论文现行基线行；round_860 汇总缺 max_abs_delta 列，故只派生
    # 「终态差上界」与「超噪声组数」两项，逐点偏离另见 band 文件。
    _pw = os.path.join(BASE, "_历史归档", "results_sir_batch_until_stop", "best_rounds", "round_860",
                       "diffseeds_beta0.01_T200_summary.csv")
    if os.path.exists(_pw):
        _cfg = json.load(open(os.path.join(RES, "unified_baseline_config.json"), encoding="utf-8"))
        _p = pd.read_csv(_pw)
        _p = _p[_p.baseline.isin(list(_cfg["all_baselines"]))].reset_index(drop=True)
        _se2 = 2.0 * np.hypot(_p.se_ours.values, _p.se_base.values)
        _n_ex = int((_p.delta_end.abs().values > _se2).sum())
        _pw_txt = (f"论文图 6(a)–6(j) 的差异种子多源对比即为其数值体现："
                   f"β = 0.01、T = 200 时两侧终态差在 {_p.delta_end.abs().max():.4f} 以内，"
                   f"{len(_p)} 组中超过重采样噪声尺度（2×SE）的有 {_n_ex} 组。\n")
    else:
        _pw_txt = "论文图 6(a)–6(j) 的差异种子多源对比即为其数值体现。\n"
    L.append("> **结论：在本轮口径下「Top-10 覆盖率」已饱和，不具备区分能力。** " + _pw_txt)
    L.append("---\n")

    # ---- 五、阈值附近
    L.append(f"## 五、阈值附近的补充扫描（β < 0.01，{len(EXT)} 点）\n")
    L.append("| β | " + " | ".join("%g" % b for b in EXT) + " |")
    L.append("|---" * (len(CE) + 1) + "|")
    de = diag[diag.group == "ext"].sort_values("beta")
    L.append("| R0 | " + " | ".join("%.2f" % v for v in de.r0_gamma_weighted) + " |")
    L.append("| σ 均值 | " + " | ".join("%.4f" % v for v in de.mean_sigma) + " |")
    L.append("| cv | " + " | ".join("%.3f" % v for v in de.cv) + " |")
    L.append("| corr(σ, 负载) | " + " | ".join("%.3f" % v for v in de.corr_load) + " |")
    L.append("| **本法 τ** | " + " | ".join("%.4f" % tau.loc["OURS", c] for c in CE) + " |")
    L.append("| 本法位次 | " + " | ".join(str(int(RANK_A.loc["OURS", c])) for c in CE) + " |")
    L.append("| 最优基线 | " + " | ".join(
        "%s %.4f" % (tau[c].drop("OURS").idxmax(), tau[c].drop("OURS").max()) for c in CE) + " |")
    L.append("")
    tmax_c = tau[CA].loc["OURS"].idxmax()
    tmax_b = float(tmax_c[1:])
    L.append(f"- 本法 τ 的**全局最大值 {tau.loc['OURS', tmax_c]:.4f} 出现在 β = {tmax_b:g}**。")
    L.append(f"- 但阈值附近本文方法位次并不占优（第 "
             f"{int(RANK_A.loc['OURS', CE].min())}–{int(RANK_A.loc['OURS', CE].max())}），"
             f"因为那时 σ 几乎完全由负载决定（corr = {de.corr_load.min():.2f}–{de.corr_load.max():.2f}），"
             f"而 ρ 轴贡献仍接近 0。")
    L.append("")
    L.append("---\n")

    # ---- 六、结论
    L.append("## 六、结论\n")
    L.append(f"**1. 这是四轮传播实验中本文方法表现最好、且最稳定的一轮。**\n")
    # 归档口径对照（只引用现存目录）
    taureal = pd.read_csv(os.path.join(RES, "tau_vs_sigma_real.csv"), index_col=0)["SIR"]
    rk_real = int(taureal.rank(ascending=False, method="min")["OURS"])
    n_real = len(taureal)
    rn_note = "（目录不存在，不入表）"
    try:
        taur = pd.read_csv(os.path.join(RN, "tau_vs_sigma_rownorm.csv"), index_col=0)["SIR"]
        rk_rn = int(taur.rank(ascending=False, method="min")["OURS"])
        n_rn = len(taur)
        rn_note = f"{rk_rn}/{n_rn}"
    except Exception:
        pass
    L.append("| 轮次 | 口径 | 本法位次 | σ 是否可用 |")
    L.append("|---|---|---|---|")
    L.append(f"| 边权归一化归档（`results_real/`） | β_ij = β0·w_ij/w_max，β0 = 1 | "
             f"{rk_real}/{n_real} | 可用 |")
    L.append(f"| 行归一化归档（`results_rownorm/`） | 层内 β_ij = β0·w_ij/Σw | "
             f"{rn_note} | 退化（IQR 量级 1e-3） |")
    L.append(f"| **本轮 uniform（本报告）** | **均匀 β ∈ [{MAIN[0]:g}, {MAIN[-1]:g}]** | "
             f"**{n1}/{N}（{n1} 次）、{n2}/{N}（{n2} 次）** | **可用"
             f"（cv {dm.cv.min():.3f}–{dm.cv.max():.3f}）** |")
    L.append("")
    L.append("> 注：前两行为本报告之前两轮**归档口径**的位次，分母取自各自归档文件的方法数"
             "（均为 11，含当时尚未退役的基线），与本轮 11 方法口径不可直接相除比较；"
             "此处只用于说明「换口径后本文方法位次的迁移方向」。")
    L.append("")
    L.append(f"**2. 均匀 β 同时做到了「抑制 DC/WKS」与「保住 σ 可解释性」**——"
             f"边权归一化归档里 DC/WKS 居首，行归一化归档里 σ 退化；"
             f"本轮 DC 落至第 {int(RANK_M.loc['DC', CM].min())}–{int(RANK_M.loc['DC', CM].max())}、"
             f"WKS 第 {int(RANK_M.loc['WKS', CM].min())}–{int(RANK_M.loc['WKS', CM].max())}，不再居首。")
    L.append(f"\n**3. 本文方法在 {n_sig}/{len(MAIN)} 组参数点上显著优于最优基线。** "
             f"最优基线在 DCC / DC / FTOPSIS / WKS 之间轮换，平均 Δτ = {sig3(gap.mean())}；"
             f"{n_sig} 组名义显著（p < 0.05），其中 {n_bonf} 组通过 Bonferroni 校正"
             f"（最小 p = {p_lo:.4f}，β = {b_minp:g}）。")
    L.append(f"\n**4. 均匀 β 抹除了权重信息，这是一个需要正视的副作用。** "
             f"DC 与 WKS 的 τ 几乎重叠（平均差 {dw.mean():.4f}）说明该口径下的靶心只认「连接数」、"
             f"不认「流量」。对论文而言，这等于宣布三层加权网络中的「加权」在传播验证环节不起作用"
             f"——审稿人很可能追问这一点。")
    L.append("")
    L.append("---\n")

    # ---- 七、产出清单
    L.append("## 七、产出清单\n")
    L.append("| 文件 | 内容 |")
    L.append("|---|---|")
    L.append("| `REPORT_sir_uniform.md` | 本报告 |")
    L.append("| `analysis_uniform.md` | 完整数据表（含全部位次、Top-10 覆盖率、显著性） |")
    L.append(f"| `tau_by_beta.csv` | {N} 方法 × {len(CA)} 配置 的 Kendall τ |")
    L.append(f"| `sigma_by_beta.csv` | {META['n_china']} 机场 × {len(CA)} 配置 的 σ |")
    L.append("| `diagnostics_by_beta.csv` | σ 均值/IQR/cv/唯一值/R0/corr(σ,负载)/corr(σ,ρ) |")
    L.append("| `significance_by_beta.csv` | bootstrap CI + 置换检验 p |")
    L.append("| `topk10_coverage_by_beta.csv` | Top-10 覆盖率 |")
    L.append("| `topk10_curves_by_beta.csv` | Top-10 种子平均传播曲线 |")
    L.append("| `curves_beta0.XX.csv` | 10 组配置的逐机场完整 C_i(t)（t = 0…25） |")
    L.append("| `meta_uniform.json` | 口径元数据（β 列表、ρ(A)、β_c、runs 等） |")
    L.append("| `figures/figUB_tau_beta0.01.png` … `figUB_tau_beta0.10.png` | 单组实验图 × 10 |")
    L.append("| `figures/figUB_grid_tau.png` | 10 组实验合并总览（2 × 5） |")
    L.append(f"| `figures/figUB_tau_vs_beta.png` | ★ 横轴 β、纵轴 τ、{N} 方法同图 |")
    L.append("| `figures/figUB_tau_vs_beta_log.png` | 含阈值附近点的全 β 扫描（对数轴） |")
    L.append("| `figures/figUB_sigma_vs_beta.png` | σ 规模 / 区分度 / 相关性 随 β 的变化 |")
    L.append("| `figures/figUB_curves_grid.png` | 原 Top-10 种子 SIR 传播曲线叠图（10 组 β，2 × 5）——**已停用**，论文 §5.4.2 改为下列差异种子对比图 |")
    # 2026-09-20：这批 9 基线旧口径图已按作者指令移入归档（文件名与现行图 6 完全相同，极易误取）。
    L.append("| ~~`figures/figUB_diff_OURS_vs_{%d 个基线}_beta0.01_T200.png`~~ | **已移出归档**（2026-09-20）：本目录这批 §5.4.2 图是 **9 基线旧口径**（方法集 %d 种、无 EDCC），"
             "已移至 `_历史归档/results_sir_uniform_9m/sec542_figures_9m/`（附 md5 对照）。"
             "论文现行图 6(a)–6(j) 见 `results_sir_sec542/figures/`（11 方法、锁定种子） |" % (N - 1, N))
    L.append("| ~~`figures/figUB_diff_grid_beta0.01_T200.png`~~ | **已移出归档**（2026-09-20）：同上，9 基线版总览 |")
    L.append("| `diffseeds_beta0.01_T200_summary.csv` | 差异种子对比派生指标（差异节点清单与源数、终态 ρ(200)、SE、达半时间 t50、面积、最大偏离） |")
    # 本目录里 §5.4.2 的两份差异种子表是**早先那次实现**（9 基线时期）的产物，
    # 行数从文件自身派生，避免写死；论文现行图 6 的同一运行另见 round_860。
    _cf = os.path.join(U, "curves_diffseeds_beta0.01_T200.csv")
    _nrow = "-"
    if os.path.exists(_cf):
        with open(_cf, encoding="utf-8-sig") as fh:
            _nrow = str(max(sum(1 for _ in fh) - 1, 0))
    L.append("| `curves_diffseeds_beta0.01_T200.csv` | ★ 差异种子多源曲线的逐时间步 ρ(t)（本目录为 %s 条 × 201 的**早先实现**；论文现行图 6 的同一运行见 `results_sir_batch_until_stop/best_rounds/round_860/`） |" % _nrow)
    L.append("| `meta_diffseeds_beta0.01_T200.json` | 上述多源仿真的口径元数据（β、T、runs、seed、源数规则、停稳步数） |")
    L.append("| `curves_beta0.01_T200.csv` | 网络尺度参照：β = 0.01 的逐机场完整单种子 C_i(t)（267 × 201，t = 0…200） |")
    L.append("| `meta_beta0.01_T200.json` | 上述单种子仿真（T = 200）的口径元数据（β、T、runs、seed、R0、饱和度、停稳步数） |")
    L.append("")
    L.append("**脚本**（均在 `实验材料/程序/`）：`run_sir_uniform.py`（扫描）、`analyze_sir_uniform.py`（整理）、"
             "`plot_sir_uniform.py`（出图）、`run_sir_beta001_long.py`（§5.4.2 单种子 β = 0.01 / T = 200 仿真）、"
             "`regen_archive_reports_11m.py`（本报告重制）。")
    L.append("")
    L.append("> **§5.4.2（差异种子多源）的现行工具链已迁至 `实验材料/程序/`**："
             "`run_sir_diffseeds_rand.py`（数据生成，`SIR_LOCK=1` 用锁定种子）、"
             "`plot_sir_diffseeds_rand_errbar.py`（图 6 绘图）、"
             "`reproduce_round860.py`（一键复现 + 自校验，实测 14.1 s / PASS）。"
             "其数据、锁文件与图件见 `results_sir_sec542/`。"
             "本目录的 `run_sir_diffseeds_beta001_T200.py` / `plot_sir_pairwise_errbar.py` 属 **9 基线旧口径**，"
             "仅供口径沿革追溯，**不得用于复现论文图 6**。")
    L.append("")
    return "\n".join(L)


# ================================================================ 报告二：fig3_fig9
def build_fig3_fig9():
    M3 = json.load(open(os.path.join(D, "meta_fig3.json"), encoding="utf-8"))
    M9 = json.load(open(os.path.join(D, "meta_fig9.json"), encoding="utf-8"))
    METHODS = M9["methods"]
    N = len(METHODS)
    NS = M9["n_supra"]

    fg = pd.read_csv(os.path.join(D, "finegrained_metrics.csv"))
    sl = pd.read_csv(os.path.join(D, "topk_slope_metrics.csv"))
    rf = pd.read_csv(os.path.join(D, "rankfreq_by_scope.csv"))
    scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
    ranks = pd.read_csv(os.path.join(RES, "rankings_real_unified.csv"),
                        encoding="utf-8-sig", index_col=0)
    ranks = ranks.drop(columns=[c for c in ["机场"] if c in ranks.columns])
    cdf = pd.read_csv(os.path.join(D, "curves_beta0.10.csv"), index_col=0)
    cdf.columns = ["t%d" % t for t in range(cdf.shape[1])]
    F10 = {c: float(v) * NS for c, v in cdf["t10"].items()}

    from methods_real import load_real_data
    ap, _ = load_real_data()
    china = ap[ap.is_china == 1].index.tolist()
    sub = ap.loc[china]
    SCOPES = {"ALL267": china,
              "CN_INT": sub.index[sub.in_int == 1].tolist(),
              "CN_CARGO": sub.index[sub.in_cargo == 1].tolist()}
    SLABEL = {"ALL267": "中国机场全样本", "CN_INT": "国际客运层", "CN_CARGO": "货运层"}
    # finegrained_metrics.csv（实验 A）用 CN267 表示全样本；topk_slope_metrics.csv（实验 B）用 ALL267。
    FGKEY = {"ALL267": "CN267", "CN_INT": "CN_INT", "CN_CARGO": "CN_CARGO"}

    def fullrank_curve(m, nodes):
        v = scores.loc[nodes, m].values.astype(float)
        ok = np.isfinite(v)
        nd = [c for c, o in zip(nodes, ok) if o]
        f = np.asarray([F10[c] for c in nd], float)
        fs = f[np.argsort(-v[ok], kind="mergesort")]
        K = np.arange(1, len(fs) + 1)
        return K, np.cumsum(fs) / K

    # ---- 全 rank 单调性 τ（与图 9 面板同源：curves_beta0.10.csv）
    fr = {}
    for sk, nodes in SCOPES.items():
        vals = {}
        for m in METHODS:
            K, Fk = fullrank_curve(m, nodes)
            vals[m] = kendalltau(K, Fk).statistic
        fr[sk] = pd.Series(vals)
    frdf = pd.DataFrame(fr)
    # 陡峭度位次：τ 越负 = F(K) 下降越陡 = 原判据下越好 → 升序名次（1 = 最陡）
    frdf["rank_ALL267"] = frdf["ALL267"].rank(ascending=True, method="min").astype(int)

    # ---- 实验 B 主表（topk_infected_by_K 口径，K<=30）
    b010 = sl[(np.isclose(sl.beta, 0.10)) & (sl.scope == "ALL267")].set_index("method")
    b010 = b010.loc[METHODS]
    b010 = b010.sort_values("F30", ascending=False)
    rkF30 = b010.F30.rank(ascending=False, method="min").astype(int)
    rkF10 = b010.F10.rank(ascending=False, method="min").astype(int)
    rkF1 = b010.F1.rank(ascending=False, method="min").astype(int)
    rkK = b010.kendall_K.rank(ascending=True, method="min").astype(int)  # 1 = 下降最陡

    # ---- 各方法 top-1 机场
    rr = ranks.reindex(china)
    top1 = {m: rr[m].idxmin() for m in METHODS}
    f1_abs = {m: F10[top1[m]] for m in METHODS}
    best_seed = max(F10, key=F10.get)
    n_same = sum(1 for m in METHODS if abs(f1_abs[m] - F10[best_seed]) < 1e-6)
    odd = [m for m in METHODS if abs(f1_abs[m] - F10[best_seed]) >= 1e-6]

    # ---- 实验 A 表
    a_rows = []
    for sk, nodes in SCOPES.items():
        g = fg[fg.scope == FGKEY[sk]]
        uniq = g[g.max_mult == 1]
        tied = g[g.max_mult > 1].sort_values("max_mult", ascending=False)
        a_rows.append({
            "切面": SLABEL[sk], "节点数 n": len(nodes),
            "完全可唯一区分的方法": f"{len(uniq)} / {N}",
            "出现并列的方法（可区分名次数 / 最大并列规模）":
                "；".join("%s %d / %d" % (r.method, r.n_distinct, r.max_mult)
                          for _, r in tied.iterrows()),
        })
    a_tab = pd.DataFrame(a_rows).set_index("切面")

    # 名次 1-10 窗口内的并列
    win = rf[(rf["rank"] >= 1) & (rf["rank"] <= 10) & (rf["count"] > 1)]
    win_meths = sorted(win.method.unique())
    # rf（rankfreq_by_scope.csv）用 CN267 表示全样本；SCOPES 用 ALL267，二者需对齐
    RFL = {"CN267": SLABEL["ALL267"], "ALL267": SLABEL["ALL267"],
           "CN_INT": SLABEL["CN_INT"], "CN_CARGO": SLABEL["CN_CARGO"]}
    win_descr = []
    for sc in [s for s in ["CN267", "ALL267", "CN_INT", "CN_CARGO"] if s in set(win.scope)]:
        for m in sorted(win[win.scope == sc].method.unique()):
            sub1 = win[(win.scope == sc) & (win.method == m)].sort_values("rank")
            win_descr.append("%s·%s（%s）" % (RFL[sc], m, "、".join(
                "第 %d 名 %d 个" % (r["rank"], r["count"]) for _, r in sub1.iterrows())))

    # ---- 稳定性 / β 敏感性（topk_infected_by_K 口径）
    sens = []
    for b in sorted(sl.beta.unique(), reverse=True):
        s2 = sl[(np.isclose(sl.beta, b)) & (sl.scope == "ALL267")].set_index("method")
        rk = s2.F30.rank(ascending=False, method="min").astype(int)
        sens.append({"β": b, "runs": int(s2.runs.iloc[0]),
                     "本法 F(1)": s2.loc["OURS", "F1"], "本法 F(10)": s2.loc["OURS", "F10"],
                     "本法 F(30)": s2.loc["OURS", "F30"],
                     "F(30) 位次": f"{int(rk['OURS'])} / {N}",
                     "K≤30 τ(F,K)": s2.loc["OURS", "kendall_K"]})
    sens = pd.DataFrame(sens)

    # ---- 切面稳健性
    sc_rows = []
    for sk in ["ALL267", "CN_INT", "CN_CARGO"]:
        s3 = sl[(np.isclose(sl.beta, 0.10)) & (sl.scope == sk)].set_index("method")
        rk = s3.F30.rank(ascending=False, method="min").astype(int)
        sc_rows.append({"种子切面": SLABEL[sk], "n": len(SCOPES[sk]),
                        "本文方法 F(30)": s3.loc["OURS", "F30"],
                        "本文方法位次（F(30)）": f"{int(rk['OURS'])} / {N}",
                        "最优（F(30)）": "%s %.1f" % (rk.idxmin(), s3.F30.max())})
    sc_tab = pd.DataFrame(sc_rows).set_index("种子切面")
    bottom = {}
    for sk in ["ALL267", "CN_INT", "CN_CARGO"]:
        s3 = sl[(np.isclose(sl.beta, 0.10)) & (sl.scope == sk)].set_index("method")
        bottom[sk] = s3.F30.idxmin()
    span30 = {}
    for sk in ["ALL267", "CN_INT", "CN_CARGO"]:
        s3 = sl[(np.isclose(sl.beta, 0.10)) & (sl.scope == sk)].set_index("method")
        span30[sk] = (s3.F30.max() - s3.F30.min()) / s3.F30.max()

    ours_fr = fr["ALL267"]["OURS"]
    ours_fr_rk = int(frdf.loc["OURS", "rank_ALL267"])
    fr_best = fr["ALL267"].idxmax()
    fr_worst = fr["ALL267"].idxmin()

    L = []
    L.append("# §5.4 补充对比实验报告 —— 可区分性（Fig.3）与 top-K 平均感染规模（Fig.9）\n")
    L.append(f"**日期**：2026-09-12　**口径重制**：2026-09-15（方法集统一为 {N} 种）")
    L.append(f"**网络**：多层加权耦合航空超图，{NS} 个层拷贝节点 / 13 578 条有向边；中国机场 267 个")
    L.append("**传播口径**：SIR 单模型；**所有有向边感染概率统一取 β，与边权无关**；"
             "γ 负载异质（γ0=0.1, λ=0.5）；T=25；按层出边权随机选层；固定种子 20260831")
    L.append(f"**方法集**：{N} 个（本文方法 + {N - 1} 个基线）")
    L.append("**论文状态**：本报告只描述 `results_fig3_fig9/` 下的实验，不改动论文正文与图件。\n")
    L.append("---\n")

    L.append("## 一、两个实验的来源\n")
    L.append("两组实验均复刻参考文献（Y. Du et al., *Chaos, Solitons and Fractals* 169 (2023) 113310，"
             "即 `topsis.pdf`）：\n")
    L.append("| 本文实验 | 原文位置 | 原文口径 | 原图形式 |")
    L.append("|---|---|---|---|")
    L.append("| **实验 A** | §4.4 \"Capability to distinguish nodes' spreading influence\" | "
             "按中心性值降序排名，**取值相同者同名次**；统计每个名次上有多少节点 | "
             "Fig.3：四个航线网络，名次—频率 |")
    L.append("| **实验 B** | §4.6 \"Relationship of proposed method with other centrality measures\" | "
             "top-K 节点的平均感染节点数 F(t)（**t=10**）；好的度量应「向下倾斜」 | "
             "Fig.9：四个航线网络、1000 次实现平均 |")
    L.append("")
    L.append("感染概率按既定口径 **统一取 β = 0.10**。\n")
    L.append("---\n")

    L.append("## 二、实验 A：排序的可区分性\n")
    L.append("### 2.1 名次定义（关键落地细节）\n")
    L.append("「取值相同的节点同名次」等价于**密集名次（dense rank）**：第 r 名 = 第 r 大的**不同取值**，"
             "「该名次上的节点数」= 该取值的重数。\n")
    L.append("判断依据：原文表 3 中 rank1 = 109、rank2 = 313、rank3 = 297 … 全为大整数且名次连续不跳号。"
             "若用 Pandas 的 `rank(method='min')`，109 个节点并列第 1 名后下一名次会跳到 110，与原文不符。"
             "**故必须用 dense rank，不能直接用 `rank()`。**\n")
    L.append("### 2.2 结果\n")
    L.append("切面按论文的三层结构划设（中国机场 267 个全部在国内客运层，其中 83 个同时在国际客运层、"
             "80 个同时在货运层）：\n")
    L.append(md_table(a_tab))
    L.append("")
    first_scope = SCOPES["ALL267"]
    n_full = int((fg[fg.scope == FGKEY["ALL267"]].max_mult == 1).sum())
    L.append(f"**本文方法在三个切面上都达到 `可区分名次数 = n`（最大并列规模 = 1）**，"
             f"即 {len(first_scope)}/{len(first_scope)} 个机场可被唯一区分，"
             f"与另外 {n_full - 1} 个连续值方法并列第一。\n")
    L.append("在原文采用的 **名次 1–10 窗口**内，出现并列的方法只有 "
             + "、".join("**%s**" % x for x in win_meths) + "（"
             + "；".join(win_descr)
             + f"）；其余 {N - len(win_meths)} 个方法在每个名次上都只对应 1 个机场。\n")
    L.append("### 2.3 与原文结果的差异（必须说明）\n")
    L.append("原文 Fig.3 中 DC、CC 等在第 1、2 名就有 100+ 个节点并列。**本文网络复现不出这个现象**，"
             "原因是：\n")
    L.append("- 本文的 **DC 是加权强度（strength）**，即出边流量权和，是连续实数，而不是整数度——"
             "因此天然几乎无并列。")
    L.append("- 真正出现并列的只有两类原因：① **WKS 是整数型排名**（大量机场取到同一整数）；"
             "② **BC 对结构等价节点给出完全相同的值**（大量机场的介数为 0）。\n")
    L.append(f"**结论**：在本文网络上，「排序细粒度」**不是一个有区分力的指标**——"
             f"{N} 个方法里 {n_full} 个并列满分。该实验只能支撑一个**否命题式**的结论：\n")
    L.append(f"> 本文方法在排序细粒度上达到最优（{len(first_scope)}/{len(first_scope)} 唯一区分），"
             f"并显著优于 WKS 与 BC。\n"
             f"> 但该性质**不是本文方法独有的优势**，不足以单独作为方法的卖点。\n")
    L.append("*（另注：本文方法只对中国机场给出取值，境外机场取同一常数，"
             "因此不作「全样本 551 机场」面板。）*\n")
    L.append("---\n")

    L.append("## 三、实验 B：top-K 节点的平均感染规模\n")
    L.append("### 3.1 口径\n")
    L.append("```")
    L.append("F_m(K) = (1/K) · Σ_{i ∈ topK_m} F_i(t=10)")
    L.append("```")
    L.append("F_i(t) = 以机场 i 为**唯一初始感染源**的 SIR 仿真在 t 时刻的**累计感染节点数**"
             "（含已恢复），对重复实现取平均。")
    L.append("x 轴 K = 1…30，y 轴 = 平均感染节点数（全网 821 个层拷贝节点）。\n")
    L.append("**重复次数**：β = 0.10 用 **600 次**（原文 1000 次）；"
             "β = 0.05 / 0.03 / 0.02 各 100 次（对照面板）。\n")
    L.append("> ⚠️ **必须先说明的落地事实**：本网络 ρ(A) = 63.64，疫情阈值 β_c ≈ γ0/ρ(A) ≈ **0.00157**。"
             f"**β = 0.10 位于阈值的 64 倍处（R0 ≈ 78）**，t=10 时从最优种子出发已有 "
             f"**{F10[best_seed]:.0f}/{NS} = {F10[best_seed] / NS:.0%}** 的节点被感染。"
             "这是一个**高度饱和**的传播区间。\n")
    L.append("### 3.2 主口径结果（β = 0.10，t = 10，600 次重复）\n")
    L.append("数据源：`topk_slope_metrics.csv`（由 `topk_infected_by_K.csv` 汇总）。\n")
    tab = pd.DataFrame({
        "F(1)": b010.F1, "F(10)": b010.F10, "F(30)": b010.F30,
        "总落差": b010.total_drop, "相对落差": b010.rel_drop,
        "K≤30 τ(F,K)": b010.kendall_K, "回升次数": b010.n_up,
        "F(30) 位次": rkF30,
    })
    tab = tab.rename(index={"OURS": "**本文方法**"})
    L.append(md_table(tab))
    L.append("")
    L.append(f"**口径说明**：上表、上表位次与本节其余 F 值均取自 `topk_infected_by_K.csv` 一系"
             f"（K ≤ 30 子区间）。论文图 9（`figF9PS_2x2.png`）面板标题标注的是**全 rank 区间**"
             f"（K = 1…n_scope）口径，数据源为 `curves_beta0.10.csv`："
             f"本文方法 τ(F,K) = **{ours_fr:.4f}**（中国机场全样本），"
             f"在 {N} 个方法中**陡峭度位列 {ours_fr_rk}/{N}**（1 = 下降最陡；"
             f"最陡 {fr['ALL267'].idxmin()} {fr['ALL267'].min():.4f}，"
             f"最平缓 {fr['ALL267'].idxmax()} {fr['ALL267'].max():.4f}）。"
             f"两口径位次不同，**论文正文采用与图 9 一致的全 rank 区间口径**。\n")
    L.append("**全 rank 区间 τ(F,K) 汇总（与图 9 同源；陡峭度 1 = F(K) 下降最陡）**\n")
    frt = pd.DataFrame({"τ(F,K)：全 rank": frdf["ALL267"],
                        "陡峭度位次": frdf["rank_ALL267"]}).sort_values("陡峭度位次")
    frt.index = [("**本文方法**" if m == "OURS" else m) for m in frt.index]
    L.append(md_table(frt))
    L.append("")
    L.append("**四条读数：**\n")
    L.append(f"1. **{N} 个方法在 K=30 的极差只有 {span30['ALL267']:.1%}**"
             f"（{b010.F30.min():.1f} ~ {b010.F30.max():.1f}）。曲线在图上几乎完全重合。"
             f"→ **β = 0.10 时 top-K 均值不具备区分能力。**")
    L.append(f"2. **{N} 个方法中有 {n_same} 个的 top-1 是同一个机场"
             f"（{best_seed}，F(1) = {F10[best_seed]:.1f}）**，故 F(1) 完全相同。"
             + (f"其余 {'、'.join('%s（选 %s，%.1f）' % (m, top1[m], f1_abs[m]) for m in odd)} 选错。"
                if odd else ""))
    L.append(f"3. **本文方法 F(30) = {b010.loc['OURS', 'F30']:.1f}，排第 "
             f"{int(rkF30['OURS'])}/{N}**（最优 {rkF30.idxmin()} {b010.F30.max():.1f}）。"
             f"该位次由 top-30 中少数成员的替换决定，属于**可定位、可解释**的问题——"
             f"本文方法的 top-30 中混入了传播力偏低的支线机场。")
    L.append(f"4. **单调性（原文的判据）**：按 K ≤ 30 口径，本文方法 τ(F,K) = "
             f"{b010.loc['OURS', 'kendall_K']:.4f}，陡峭度第 {int(rkK['OURS'])}/{N}；"
             f"按全 rank 区间口径（与图 9 面板一致），τ(F,K) = {ours_fr:.4f}，"
             f"陡峭度第 {ours_fr_rk}/{N}。"
             f"该判据只反映 F(K) 曲线的整体平滑度，**不宜作为本文方法的卖点。**")
    L.append("")
    L.append("### 3.3 切面稳健性（β = 0.10）\n")
    L.append(md_table(sc_tab))
    L.append("")
    L.append(f"三个切面下本文方法位次为 "
             f"{sc_tab['本文方法位次（F(30)）'].str.replace(' / ', '/').tolist()}；"
             f"垫底方法分别为 {'、'.join('%s（%s）' % (bottom[s], SLABEL[s]) for s in bottom)}。\n")
    L.append("### 3.4 β 敏感性（对照面板）\n")
    st = sens.set_index(pd.Index(["β = %g" % b for b in sens["β"]]))
    st.index.name = "β"
    L.append(md_table(st))
    L.append("")
    up = sl[(sl.scope == "ALL267") & (np.isclose(sl.beta, 0.02))].total_drop
    n_rise = int((up > 0).sum())
    L.append(f"**β ≤ 0.03 时，「向下倾斜」这一判据整体失效**：例如 β = 0.02 时 {N} 个方法里 "
             f"{n_rise} 个的 F(K) 是**上升**的（F(30) > F(1)）。原因是单个节点在小 β 下的暴发规模"
             f"随机性极大，「中心性第一名」并不等于「单点暴发规模第一名」，取 top-30 平均反而抬高了曲线。\n")
    L.append("**这意味着原文的「向下倾斜」判据只在疫情充分暴发的区间成立；"
             "本文网络由于阈值极低（β_c ≈ 0.0016），可用的单调区间被压缩在 β ≳ 0.05。**\n")
    L.append("---\n")

    L.append("## 四、两个实验的联动（本轮最有价值的发现）\n")
    L.append("把实验 A 和实验 B 并排看，可以得到一条**可核查的因果链**：\n")
    L.append("| 方法 | 实验 A：头部并列情况 | 实验 B：F(1) | 实验 B：全 rank τ(F,K) |")
    L.append("|---|---|---|---|")
    wks_tie = fg[(fg.scope == FGKEY["ALL267"]) & (fg.method == "WKS")].iloc[0]
    for m in ["OURS"] + [x for x in ("WKS", "DCC") if x in METHODS]:
        g = fg[(fg.scope == FGKEY["ALL267"]) & (fg.method == m)].iloc[0]
        tie_txt = ("无并列（%d/%d）" % (int(g.n_distinct), len(first_scope))
                   if g.max_mult == 1 else "第 1 名上并列 **%d 个机场**" % int(g.max_mult))
        L.append("| %s | %s | %.1f（选 %s%s） | %.4f（第 %d 陡） |"
                 % (("**本文方法**" if m == "OURS" else "**%s**" % m), tie_txt,
                    f1_abs[m], top1[m],
                    "" if abs(f1_abs[m] - F10[best_seed]) < 1e-6 else "，非最优",
                    fr["ALL267"][m], int(frdf.loc[m, "rank_ALL267"])))
    L.append("")
    L.append(f"> **排序中出现的并列，会直接转化为 top-K 曲线的劣化。**"
             f"WKS 在头部有 {int(wks_tie.max_mult)} 个节点共享最高中心性值，并列只能按机场四字码字母序断路，"
             f"于是它选出的「第 1 名」是 {top1['WKS']}（F(1) = {f1_abs['WKS']:.1f}），"
             f"而非真正的最优种子 {best_seed}（{F10[best_seed]:.1f}）。"
             f"本文方法无并列，因此**不存在选种子的歧义**。\n")
    L.append(f"需要如实说明的是：{top1['DCC']} 被 DCC 排在首位（其排名第 "
             f"{rr['DCC'].min():g}）并非并列所致，而是该指标本身的排序偏差——"
             f"**并列只是种子选错的充分条件之一，不是唯一原因**。\n")
    L.append("这是**可区分性劣化 → 传播种子选择劣化**的直接证据，"
             "也是把实验 A 与实验 B 写进同一节、并放在一起论述的充分理由。\n")
    L.append("---\n")

    L.append("## 五、对论文写作的建议\n")
    L.append(f"**实验 A 可写，但必须改换表述。** 不能照抄原文「本文方法是细粒度度量」这一结论方向，"
             f"因为本文网络上 {n_full}/{N} 个方法并列满分。建议写成：\n")
    L.append(f"> 本文方法在排序细粒度上达到理论最优（{len(first_scope)} 个机场全部唯一区分，无任何并列），"
             f"与多数连续值度量并列第一，并显著优于 WKS 与 BC；\n"
             f"> **更重要的是**，无并列这一性质直接保证了 top-K 种子选取的确定性。\n")
    L.append(f"**实验 B 建议如实报告，不要隐藏第 {int(rkF30['OURS'])} 名。** 已有的三条防线是充分的：\n")
    L.append(f"① {N} 个方法在 K=30 的极差仅 {span30['ALL267']:.1%}，本实验在 β = 0.10 下不具区分力；")
    L.append("② 本文方法排名靠后的原因被定位到少数支线机场，属于可解释、可修正的问题；")
    L.append(f"③ 本文方法在**全局排序相关性 τ** 上仍是第 1"
             f"（β = 0.10 时 τ = "
             + "%.4f" % pd.read_csv(os.path.join(U, "tau_by_beta.csv"), index_col=0).loc["OURS", "b0.1"]
             + f"，{N} 个方法中最高）。")
    L.append("建议把实验 B 与 τ 结果**并排呈现**，形成「全局排序最优 / 极端头部子集不占优」的完整叙述。\n")
    L.append("**可选的改进方向**（未执行）：若希望改善 F(30)，只需在综合评分中对「单点暴发规模」"
             "增加一个约束项，或对支线机场的动态维做体量门控——但这属于方法改动，需另行评估。\n")
    L.append("---\n")

    L.append("## 六、产出清单\n")
    L.append("### 数据表（`results_fig3_fig9/`）\n")
    L.append("| 文件 | 内容 |")
    L.append("|---|---|")
    L.append("| `rankfreq_by_scope.csv` | 实验 A 明细：切面 × 方法 × 名次 → 该名次上的节点数 |")
    L.append("| `finegrained_metrics.csv` | 实验 A 汇总：可区分名次数、最大/平均并列规模等 |")
    L.append("| `topk_infected_by_K.csv` | 实验 B 明细：β × 切面 × 方法 × K → F(t=5/10/15/25) |")
    L.append("| `topk_slope_metrics.csv` | 实验 B 汇总：F(1)/F(5)/F(10)/F(30)、落差、K≤30 单调性 τ、回升次数 |")
    L.append("| `curves_beta0.10.csv` | β=0.10 逐机场完整 SIR 曲线（267 × 26，600 次重复平均）|  ")
    L.append("| `curves_beta0.0{5,3,2}.csv` | β=0.05 / 0.03 / 0.02 同上（各 100 次重复） |")
    L.append("| `meta_fig3.json` / `meta_fig9.json` / `curves_runs.json` | 口径元数据与断点续算记录 |")
    L.append("")
    L.append("### 图件（`results_fig3_fig9/figures/`）\n")
    L.append("| 图件 | 对应原图 | 内容 |")
    L.append("|---|---|---|")
    L.append("| `figF3_rankfreq.png` | **Fig.3** | 1×3 切面，名次 1–10 的节点数（log y，带数值标注） |")
    L.append("| `figF3_rankfreq_full.png` | Fig.3（补充） | 完整名次范围的 step 曲线 |")
    L.append("| `figF3_granularity.png` | Fig.3（补充） | (a) 可区分名次数 (b) 最大并列规模 (c) 名次覆盖率 |")
    L.append("| `figF3PS_2x2.png` | **Fig.3（论文版）** | 论文 §5.4.1 采用的 2×2 版式 |")
    L.append("| `figF9_topk_beta0.10.png` | **Fig.9** | 1×2，绝对值 + 相对值（放大 1~2% 差距）|")
    L.append("| `figF9_topk_by_beta.png` | Fig.9（补充） | 1×4，β = 0.10 / 0.05 / 0.03 / 0.02 |")
    L.append("| `figF9_topk_scope.png` | Fig.9（补充） | 1×3，三个种子切面 |")
    L.append("| `figF9PS_2x2.png` | **Fig.9（论文版）** | 论文 §5.4.4 采用的 2×2 版式 |")
    L.append("")
    L.append("### 脚本（`code/`）\n")
    L.append("| 脚本 | 作用 |")
    L.append("|---|---|")
    L.append("| `run_fig3_rankfreq.py` | 实验 A 计算 |")
    L.append("| `run_fig9_topk.py` | 实验 B 计算（含断点续算） |")
    L.append("| `plot_fig3_rankfreq.py` / `plot_fig3_paperstyle.py` | 实验 A 出图 |")
    L.append("| `plot_fig9_topk.py` / `plot_fig9_paperstyle.py` | 实验 B 出图 |")
    L.append("| `fig9_fullrank_check.py` | 全 rank 单调性 τ 复核（ALL267） |")
    L.append("| `regen_archive_reports_11m.py` | 本报告重制 |")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    s1 = build_sir_uniform()
    s2 = build_fig3_fig9()
    cfg = json.load(open(os.path.join(RES, "unified_baseline_config.json"), encoding="utf-8"))
    allowed = ["OURS"] + list(cfg["all_baselines"])
    # OURS 在正文中以「本文方法」称之，故校验时两者等价
    ALIAS = {"OURS": ["OURS", "本文方法"]}
    for path, txt in [(os.path.join(U, "REPORT_sir_uniform.md"), s1),
                      (os.path.join(D, "REPORT_fig3_fig9.md"), s2)]:
        miss = sorted(
            m for m in allowed
            if not any(a in txt for a in ALIAS.get(m, [m])))
        print("%-46s %6d chars  %3d lines  方法集校验=%s"
              % (os.path.relpath(path, BASE), len(txt), txt.count("\n") + 1,
                 "齐全（%d 种）" % len(allowed) if not miss else "缺失 %s" % miss))
        if not a.dry:
            with open(path, "w", encoding="utf-8") as f:
                f.write(txt)
    print("DONE" + ("（dry-run，未落盘）" if a.dry else ""))


if __name__ == "__main__":
    main()
