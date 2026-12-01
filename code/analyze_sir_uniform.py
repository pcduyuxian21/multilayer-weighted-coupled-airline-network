# -*- coding: utf-8 -*-
"""整理"均匀感染概率扫描"结果 → analysis_uniform.md + Top-10 覆盖率表。"""
import os, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "results_sir_uniform")
tau = pd.read_csv(os.path.join(OUT, "tau_by_beta.csv"), index_col=0)
diag = pd.read_csv(os.path.join(OUT, "diagnostics_by_beta.csv"))
sig = pd.read_csv(os.path.join(OUT, "significance_by_beta.csv"))
kow = pd.read_csv(os.path.join(OUT, "topk10_curves_by_beta.csv"))
with open(os.path.join(OUT, "meta_uniform.json"), encoding="utf-8") as f:
    META = json.load(f)

MAIN = META["betas_main"]; EXT = META["betas_ext"]
COLS_MAIN = [f"b{b:g}" for b in MAIN]
COLS_ALL = [f"b{b:g}" for b in sorted(EXT + MAIN)]
METHODS = list(tau.index)
RANK = tau[COLS_ALL].rank(ascending=False, method="min").astype(int)


def md(df, idx=True, floatfmt="{:.4f}"):
    """手写 markdown 表（本机 pandas 无 tabulate）。"""
    d = df.copy()
    cols = ([d.index.name or ""] if idx else []) + [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for i, row in d.iterrows():
        cells = [str(i)] if idx else []
        for v in row:
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------- Top-10 最终覆盖率 ----------
cov = (kow[np.isclose(kow["t"], 25)].pivot_table(index="method", columns="beta",
                                                 values="ratio")
       .reindex(METHODS)[[b for b in MAIN]])
cov.to_csv(os.path.join(OUT, "topk10_coverage_by_beta.csv"), encoding="utf-8-sig",
           float_format="%.6f")
covr = cov.rank(ascending=False, method="min").astype(int)

ours_rank = RANK.loc["OURS", COLS_MAIN]
best_per_beta = {c: tau[c].drop("OURS").idxmax() for c in COLS_ALL}
gap = pd.Series({c: tau.loc["OURS", c] - tau[c].drop("OURS").max() for c in COLS_ALL})

L = []
L.append("# 均匀感染概率扫描实验结果分析\n")
L.append("> SIR 单模型；所有有向边的感染概率统一取 β（与边权无关）；"
         "γ 负载异质（γ0=0.1, λ=0.5）；T=25；seed_by_flow；种子 20260831；runs=40。"
         "σ 为终态累计感染比例。论文未做任何修改。\n")
L.append(f"**网络**：超图 {META['n_nodes_supra']} 节点；评估中国机场 {META['n_china']} 个；"
         f"ρ(A) = {META['rho_A']:.2f}；**疫情阈值 β_c ≈ γ0/ρ(A) = {META['beta_c']:.5f}**。\n")
L.append("---\n")

L.append("## 一、主结果：10 组指定实验的 Kendall τ\n")
L.append(md(tau[COLS_MAIN].round(4), floatfmt="{:.4f}"))
L.append("\n**位次表（1 = 最好）**\n")
L.append(md(RANK[COLS_MAIN], floatfmt="{}"))
L.append("")

L.append("## 二、本文方法位次汇总\n")
L.append(md(pd.DataFrame({"beta": MAIN,
                          "OURS tau": [tau.loc["OURS", c] for c in COLS_MAIN],
                          "OURS 位次": [RANK.loc["OURS", c] for c in COLS_MAIN],
                          "最优基线": [best_per_beta[c] for c in COLS_MAIN],
                          "最优基线 tau": [tau[c].drop("OURS").max() for c in COLS_MAIN],
                          "Δτ(OURS−最优基线)": [gap[c] for c in COLS_MAIN],
                          "置换检验 p": [sig[np.isclose(sig.beta, b) & (sig.group == "main")]
                                        .p_value.values[0] for b in MAIN]}), idx=False))
L.append(f"\n- 本文方法 **第 1 名 {int((RANK.loc['OURS', COLS_MAIN] == 1).sum())} 次**"
         f"、第 2 名 {int((RANK.loc['OURS', COLS_MAIN] == 2).sum())} 次；"
         f"平均位次 **{RANK.loc['OURS', COLS_MAIN].mean():.2f}**，"
         f"平均 τ = **{tau.loc['OURS', COLS_MAIN].mean():.4f}**。")
L.append(f"- 平均 Δτ = **{gap[COLS_MAIN].mean():+.4f}**；最大 Δτ = "
         f"**{gap[COLS_MAIN].max():+.4f}**（β={MAIN[int(np.argmax(gap[COLS_MAIN].values))]:.2f}）。")
_pm = [sig[np.isclose(sig.beta, b) & (sig.group == "main")].p_value.values[0] for b in MAIN]
_ns = sum(1 for p in _pm if p < 0.05)
_nb = sum(1 for p in _pm if p < 0.005)
_nsig_betas = [b for b, p in zip(MAIN, _pm) if p >= 0.05]
L.append(f"- 10 组置换检验 p 值 {min(_pm):.4f}–{max(_pm):.4f}："
         f"名义显著（p < 0.05）**{_ns}/10**，其中通过 Bonferroni 校正（α = 0.005）的 **{_nb}** 组"
         f"（最小 p = {min(_pm):.4f}，β = {MAIN[int(np.argmin(_pm))]:.2f}）；"
         f"未达显著的是 " + "、".join("β = %g" % b for b in _nsig_betas) + "。\n")

L.append("## 三、σ 的性质随 β 的变化\n")
L.append(md(diag[["group", "beta", "mean_sigma", "iqr", "n_unique", "cv",
                  "r0_gamma_weighted", "corr_load", "corr_rho"]], idx=False))
L.append("")

L.append("## 四、Top-10 种子最终覆盖率\n")
L.append(md(cov.round(4), floatfmt="{:.4f}"))
L.append("\n**覆盖率位次**\n")
L.append(md(covr, floatfmt="{}"))
# 论文 §5.4.2 现用口径（β = 0.01、T = 200、差异种子多源）：偏离幅度由汇总文件派生
_pw = os.path.join(OUT, "diffseeds_beta0.01_T200_summary.csv")
if os.path.exists(_pw):
    _p = pd.read_csv(_pw)
    _se2 = 2.0 * np.hypot(_p.se_ours.values, _p.se_base.values)
    _n_ex = int((_p.delta_end.abs().values > _se2).sum())
    _pw_txt = (f"（论文图 6(a)–6(j) 的差异种子多源对比即为其数值体现："
               f"β = 0.01、T = 200 时两侧终态差 {_p.delta_end.abs().max():.4f} 以内、"
               f"逐点最大偏离 {_p.max_abs_delta.min():.4f}–{_p.max_abs_delta.max():.4f}，"
               f"10 组中超过重采样噪声尺度的有 {_n_ex} 组）")
else:
    _pw_txt = "（论文图 6(a)–6(j) 的差异种子多源对比即为其数值体现）"
_cmax = cov[MAIN].max().max(); _cmin = cov[MAIN].min().min()
_crng = (cov[MAIN].max() - cov[MAIN].min())
_wks_r0 = int(covr.loc["WKS", MAIN[0]]); _wks_r9 = int(covr.loc["WKS", MAIN[-2]])
L.append(f"\n> **注意：本表区分度极低。** {len(METHODS)} 个方法在 10 组 β 上的**分组极差**为 "
         f"{_crng.min():.4f}–{_crng.max():.4f}（全表 {_cmin:.4f}–{_cmax:.4f}，"
         f"折合约 {int(round((_cmax - _cmin) * META['n_nodes_supra']))} 个节点差异中的 0–"
         f"{int(round(_crng.max() * META['n_nodes_supra']))} 个），位次基本由噪声决定——"
         f"例如 WKS 在 β={MAIN[0]:g} 排第 {_wks_r0}、β={MAIN[-2]:g} 排第 {_wks_r9}。"
         f"**「Top-10 覆盖率」在本轮口径下已饱和，"
         f"不具备区分能力**" + _pw_txt + "。\n")

L.append("## 五、阈值附近补充点（β < 0.01）\n")
L.append(md(tau[[f"b{b:g}" for b in sorted(EXT)]].round(4), floatfmt="{:.4f}"))
L.append("\n")

L.append("## 六、结论要点\n")
_tlo, _thi = tau[COLS_MAIN].min().min(), tau[COLS_MAIN].max().max()
_n1 = int((RANK.loc["OURS", COLS_MAIN] == 1).sum()); _n2 = int((RANK.loc["OURS", COLS_MAIN] == 2).sum())
_rho_lo, _rho_hi = diag[diag.group == "main"].corr_rho.min(), diag[diag.group == "main"].corr_rho.max()
_dw = (tau.loc["DC", COLS_MAIN] - tau.loc["WKS", COLS_MAIN]).abs().mean()
_cext = diag[diag.group == "ext"]
_rmax_c = tau.loc["OURS", [f"b{b:g}" for b in sorted(EXT)]].idxmax()
_rmax_b = float(_rmax_c[1:])
L.append(f"1. **与既有归档口径形成鲜明对照**：本轮 {len(METHODS)} 个方法的 τ **全部为正"
         f"（{_tlo:.2f}–{_thi:.2f}）**，而行归一化归档口径下 τ 塌落至 0.14–0.38、"
         "边权归一化归档口径下基线间 τ 差异极大。"
         "原因是均匀 β **保留了体量通道**（出边越多、每步期望新增感染越多），σ 因此是一个"
         "可被结构量解释的靶心。")
L.append(f"2. **DC 与 WKS 的 τ 几乎相同**（如 β={MAIN[0]:g}：{tau.loc['DC', COLS_MAIN[0]]:.4f} vs "
         f"{tau.loc['WKS', COLS_MAIN[0]]:.4f}；十组平均差 {_dw:.4f}）。"
         "因为均匀 β 下边权完全不起作用，两个指标退化为同一个排序信号（度/强度），"
         "**这是「边权信息被抹除」的直接证据**。")
L.append(f"3. **corr(σ, ρ) 恒为 ≈ 0（{_rho_lo:+.3f}…{_rho_hi:+.3f}）**，即 OURS 的核心判别轴与均匀 β 靶心"
         "**正交**；本文方法的 τ 主要来自其拓扑维与功能维，而非动态维。")
L.append(f"4. **本文方法在 10 组中 {_n1} 次位居第 1、{_n2} 次位居第 2**，"
         f"平均位次 {RANK.loc['OURS', COLS_MAIN].mean():.2f}。在均匀 β（等价于「无权扩散」）下"
         "本文方法仍能稳定占据首位，说明拓扑-功能-动态三维融合结构在无权扩散场景下同样有效。")
L.append(f"5. **部分参数点已达统计显著**：10 组置换检验中，名义显著（p < 0.05）的 {_ns} 组、"
         f"通过 Bonferroni 校正（α = 0.005）的 {_nb} 组（最小 p = {min(_pm):.4f}，"
         f"β = {MAIN[int(np.argmin(_pm))]:.2f}）；"
         f"未达显著的是 " + "、".join("β = %g" % b for b in _nsig_betas) + "。")
L.append(f"6. **阈值附近（β < β_c）区分度更高但绝对规模极小**：β={_cext.loc[_cext.cv.idxmax(), 'beta']:g} "
         f"时 cv 达 {_cext.cv.max():.3f}，但 σ 均值仅 "
         f"{_cext.loc[_cext.cv.idxmax(), 'mean_sigma']:.4f}"
         f"（约 {int(round(_cext.loc[_cext.cv.idxmax(), 'mean_sigma'] * META['n_nodes_supra']))} 个节点），"
         f"本法 τ 在补充点上的最大值 {tau.loc['OURS', _rmax_c]:.3f} 出现在 β={_rmax_b:g}。"
         f"随 β 增大、疫情铺开后 cv 单调下降（{diag[diag.group == 'main'].cv.iloc[0]:.2f} → "
         f"{diag[diag.group == 'main'].cv.iloc[-1]:.2f}），τ 整体同步小幅下滑。")
L.append("")

txt = "\n".join(L)
with open(os.path.join(OUT, "analysis_uniform.md"), "w", encoding="utf-8") as f:
    f.write(txt)
print("written analysis_uniform.md", len(txt))
print(ours_rank.to_dict())
print("max gap", gap[COLS_MAIN].max())
