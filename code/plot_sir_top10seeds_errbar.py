# -*- coding: utf-8 -*-
"""
§5.4.2 Top-10 全量种子多源 SIR 对比图 —— **逐步误差棒版**（β = 0.01，T = 200）
=====================================================================================
作者 2026-09-17 指令：
    “要求 top-10 节点全部作为感染源，感染概率为 0.01，传播时间步 t = 200，
     在每一步的结果上绘制误差棒（参考论文 extracted/topsis.pdf 中的 Fig.4）。”

参考对象（topsis.pdf Fig.4）：
    每格两条曲线（Proposed method 与对比方法），**每个时间步都画出上下误差棒**
    （均值 ± 离散度，误差棒带端帽），横轴 Time step，纵轴感染规模。

本脚本的做法：
    · 数据全部来自 run_sir_top10seeds_beta001_T200.py 的落盘结果，**本脚本不做任何仿真**；
    · 两侧各 10 个感染源（各方法自身 Top-10 全部节点）；
    · **误差棒取重复均值的标准误，即 ±1 SE（= 逐点 SD / sqrt(RUNS)，RUNS = 40）**；
      另输出 ±1 SD（重复间标准差，ddof = 1）变体供对照；
    · 误差棒画在每个时间步上：主图每 5 步一根（41 根，兼顾可读性），
      另出 ERRSTEP = 1 的全分辨率总览（201 根，严格逐点）；
    · 输出文件名用 figUB_top10err_*，与论文正文已嵌入的 figUB_diff_* 及上一版
      figUB_differr_* 系列**完全区分**，不会覆盖任何既有图件。

★ 2026-09-18（作者第三轮指令）口径变更：
    ① **删除 EDCC（有效距离接近中心性）对比基线**：PAIRS 由 10 个基线减为 9 个；
    ② **误差棒主口径由 ±1 SD 改为 ±1 SE**，与 §5.4.2 正式出图脚本
       plot_sir_pairwise_errbar.py 保持一致；±1 SD 降为对照变体
       （总览文件名 figUB_top10err_se_grid_* → figUB_top10err_sd_grid_*）。
    数据源 band_*.csv 中 mean/sd/se 三行原本就已落盘，故为纯绘图口径变更，不重跑仿真。

数据来源（本脚本只读取）：
    band_top10seeds_beta0.01_T200.csv        18 条曲线的逐时间步 mean / sd / se 及 ± 上下界
    top10seeds_beta0.01_T200_summary.csv     各组派生指标（源集、终态、t50、面积…）
    meta_top10seeds_beta0.01_T200.json       实验元数据 + 噪声自检
所有标注数字均在运行时派生，脚本内不写死结论数值。

产出（results_sir_uniform/figures/）：
    figUB_top10err_OURS_vs_{BASE}_beta0.01_T200.png   9 张（±SE，每 5 步一根）
    figUB_top10err_grid_beta0.01_T200.png             ±SE 总览（2 × 5，每 5 步一根）
    figUB_top10err_step1_grid_beta0.01_T200.png       ±SE 全分辨率总览（每 1 步一根）
    figUB_top10err_sd_grid_beta0.01_T200.png          ±SD 对照总览（2 × 5，每 5 步一根）

运行：D:/Python/Python310/python.exe code/plot_sir_top10seeds_errbar.py
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "results_sir_uniform")
# 作者 2026-09-17 指令：两套口径的实验结果图需分别落盘到 results_sir_uniform/figures/
# 下的两个独立子文件夹，故支持用环境变量 FIG_DIR 覆盖输出目录。
# 未设置 FIG_DIR 时行为与从前逐字一致（仍写入 results_sir_uniform/figures/）。
FIG = os.path.abspath(os.environ.get("FIG_DIR") or os.path.join(OUT, "figures"))
os.makedirs(FIG, exist_ok=True)

BETA = 0.01
T_RUN = 200
K = 10
XSTEP = 50
MKSTEP = 20                 # 均值线的标记间隔
ERRSTEP_MAIN = 5            # 主图误差棒间隔（41 根）
ERRSTEP_FULL = 1            # 全分辨率变体（201 根）
TAG = "beta%.2f_T%d" % (BETA, T_RUN)
PAIRS = ["DC", "BC", "CC", "EC", "PR", "WKS", "DCC", "PC", "FTOPSIS"]

C_OURS = "#C0392B"
STYLE = {
    "OURS":    (C_OURS,    "*"),
    "DC":      ("#1F6F3F", "s"),
    "BC":      ("#E67E22", "o"),
    "CC":      ("#8E44AD", "^"),
    "EC":      ("#16A085", "v"),
    "PR":      ("#2980B9", "D"),
    "WKS":     ("#F1C40F", "P"),
    "FTOPSIS": ("#7F8C8D", "<"),
    "PC":      ("#9B59B6", "p"),
    "DCC":     ("#D35400", "h"),
}
FULL = {"OURS": "本文方法", "DC": "度中心性", "BC": "介数中心性", "CC": "接近中心性",
        "EC": "特征向量中心性", "PR": "PageRank", "WKS": "加权 K-shell",
        "DCC": "度-聚类系数融合中心性",
        "PC": "加权参与系数", "FTOPSIS": "FMEA-TOPSIS"}


def trapz(y, x):
    try:
        return float(np.trapezoid(y, x))
    except AttributeError:
        return float(np.trapz(y, x))


# ------------------------------------------------------------------ 数据
band = pd.read_csv(os.path.join(OUT, "band_top10seeds_%s.csv" % TAG), index_col=0)
summ = pd.read_csv(os.path.join(OUT, "top10seeds_%s_summary.csv" % TAG)).set_index("baseline")
meta = json.load(open(os.path.join(OUT, "meta_top10seeds_%s.json" % TAG), encoding="utf-8"))
T = band.shape[1] - 1
assert T == T_RUN, "曲线时程 %d 与设定 %d 不一致" % (T, T_RUN)
tt = np.arange(T + 1, dtype=float)
RUNS = int(meta["runs"])
N_SUPRA = int(meta["n_nodes_supra"])
NSRC = int(meta["n_src"])


def series(b, side, kind):
    key = "%s|%s|%s" % (b, side, kind)
    assert key in band.index, "band 文件缺少行 %s" % key
    return band.loc[key].values.astype(float)


MEAN = {(b, s): series(b, s, "mean") for b in PAIRS for s in ("OURS", b)}
SD = {(b, s): series(b, s, "sd") for b in PAIRS for s in ("OURS", b)}
SE = {(b, s): series(b, s, "se") for b in PAIRS for s in ("OURS", b)}

# 与 curves_*.csv 交叉核对：band 的 mean 必须与曲线逐点一致
cur = pd.read_csv(os.path.join(OUT, "curves_top10seeds_%s.csv" % TAG), index_col=0)
for b in PAIRS:
    for side in ("OURS", b):
        a = cur.loc["%s|%s" % (b, side)].values.astype(float)
        assert np.allclose(a, MEAN[(b, side)], atol=1e-12), "band 与 curves 不一致：%s|%s" % (b, side)

_ymax = max((MEAN[k] + SD[k]).max() for k in MEAN)
YLIM_TOP = float(min(1.0, _ymax + 0.04))

print("=" * 100)
print("β = %.2f  T = %d  RUNS = %d  感染源 = 各方法 Top-10 全部 %d 个节点（两侧各 %d 源）"
      % (BETA, T, RUNS, NSRC, NSRC))
print("N = %d 层拷贝节点，rho(A) = %.2f，beta_c ≈ %.4f（β 为其 %.1f 倍）"
      % (N_SUPRA, float(meta["rho_A"]), float(meta["beta_c"]), float(meta["beta_over_beta_c"])))
print("误差棒定义：均值 ± 1 SE（重复均值的标准误 = SD/sqrt(%d)）；另输出 ±1 SD（ddof = 1）变体" % RUNS)
print("=" * 100)
print("%-9s %5s %6s %10s %10s %10s %9s %9s"
      % ("baseline", "重合", "同源集", "终态(本文)", "终态(基线)", "Δ终态",
         "终态SD(本)", "2xSE(合成)"))
for b in PAIRS:
    r = summ.loc[b]
    se2 = 2.0 * float(np.hypot(r["se_ours"], r["se_base"]))
    print("%-9s %3d/%d %6s %10.4f %10.4f %+10.4f %9.4f %9.4f"
          % (b, int(r["seed_overlap"]), K, "是" if bool(r["same_source_set"]) else "否",
             r["end_ours"], r["end_base"], r["delta_end"], SD[(b, b)][-1], se2))

_all_sd = np.concatenate([SD[k] for k in SD])
_all_se = np.concatenate([SE[k] for k in SE])
_i = int(np.argmax([SD[k].max() for k in SD]))
_b = list(SD.keys())[_i]
_b_lbl = "%s|%s" % _b
print("-" * 100)
print("全部 %d 条曲线的逐点 SD：%.4f–%.4f（中位 %.4f）；全曲线最大 SD 出现在 %s 的 t = %d"
      % (len(SD), float(_all_sd.min()), float(_all_sd.max()), float(np.median(_all_sd)),
         _b_lbl, int(np.argmax(SD[_b]))))
print("全部 %d 条曲线的逐点 SE：%.4f–%.4f（中位 %.4f）；= SD / sqrt(%d) = SD / %.2f"
      % (len(SE), float(_all_se.min()), float(_all_se.max()), float(np.median(_all_se)),
         RUNS, np.sqrt(RUNS)))
print("峰值 SD 区间：%.4f–%.4f（各曲线自身逐点最大）"
      % (min(SD[k].max() for k in SD), max(SD[k].max() for k in SD)))
print("终态 SD：本文侧 %.4f–%.4f，基线侧 %.4f–%.4f"
      % (min(SD[(b, "OURS")][-1] for b in PAIRS), max(SD[(b, "OURS")][-1] for b in PAIRS),
         min(SD[(b, b)][-1] for b in PAIRS), max(SD[(b, b)][-1] for b in PAIRS)))
_conf = np.array([2.0 * SE[(b, "OURS")][-1] for b in PAIRS] +
                 [2.0 * SE[(b, b)][-1] for b in PAIRS])
print("终态 ±2SE 半宽：%.4f–%.4f（中位 %.4f）" % (_conf.min(), _conf.max(), float(np.median(_conf))))
print("y 轴上限取 %.4f（容纳 最大(均值+SD) = %.4f）" % (YLIM_TOP, _ymax))
_nc = meta.get("null_check_same_source_set", {})
for k, v in _nc.items():
    print("噪声自检①  %-12s Δρ(终态) = %+.4f，2×SE = %.4f，|Δ|/2SE = %.2f"
          % (k, v["delta_end"], v["two_se"], v["ratio_abs_over_2se"]))
_oc = meta.get("null_check_ours_side", {})
if _oc:
    print("噪声自检②  本文侧 10 次同源集实现终态 %.4f–%.4f（SD %.4f）；"
          "汇总 %d 次重复：均值 %.4f，SE %.4f"
          % (_oc["end_min"], _oc["end_max"], _oc["end_sd"], _oc["pooled_n"],
             _oc["pooled_end_mean"], _oc["pooled_end_se"]))


# ------------------------------------------------------------------ 单面板
def draw_panel(ax, b, err_kind, err_step, lw_ours=3.0, lw_base=2.0,
               ms=8.5, fs_label=9.5, fs_tick=8.5, fs_leg=8.2,
               shade=True, annotate=None, leg_anchor=(0.99, 0.40)):
    """误差棒面板：均值线 + 每 err_step 步一根带端帽的误差棒。"""
    cb, mk = STYLE[b]
    err = SD if err_kind == "sd" else SE
    eo, eb = err[(b, "OURS")], err[(b, b)]
    yo, yb = MEAN[(b, "OURS")], MEAN[(b, b)]
    sel = np.arange(0, T + 1, err_step)
    if sel[-1] != T:
        sel = np.append(sel, T)

    if shade:
        ax.fill_between(tt, yo, yb, color=cb, alpha=0.15, zorder=1, linewidth=0)
    ax.errorbar(tt[sel], yo[sel], yerr=eo[sel], fmt="none", ecolor=C_OURS,
                elinewidth=0.85, capsize=2.2, capthick=0.85, alpha=0.9, zorder=7)
    ax.errorbar(tt[sel], yb[sel], yerr=eb[sel], fmt="none", ecolor=cb,
                elinewidth=0.85, capsize=2.2, capthick=0.85, alpha=0.9, zorder=6)
    ax.plot(tt, yo, "-", color=C_OURS, lw=lw_ours, marker="*", markevery=MKSTEP,
            ms=ms, markeredgecolor="white", markeredgewidth=0.8, zorder=10,
            label="本文方法 Top-10（%d 源，±1 %s）" % (NSRC, err_kind.upper()))
    ax.plot(tt, yb, "--", color=cb, lw=lw_base, marker=mk, markevery=MKSTEP,
            ms=ms * 0.65, markeredgecolor="#333333" if b == "WKS" else "white",
            markeredgewidth=0.7, zorder=9,
            label="%s Top-10（%d 源，±1 %s）" % (b, NSRC, err_kind.upper()))
    ax.set_xlim(-8.0, T + 8.0)
    ax.set_ylim(0.0, YLIM_TOP)
    ax.set_xticks(np.arange(0, T + 1, XSTEP))
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=fs_tick)
    ax.set_xlabel("传播时间步 t", fontsize=fs_label)
    ax.set_ylabel("累计感染节点比例 ρ(t)", fontsize=fs_label)
    ax.legend(loc="lower right", bbox_to_anchor=leg_anchor, fontsize=fs_leg,
              frameon=True, framealpha=0.92, borderpad=0.35)
    if annotate is not None:
        ax.text(0.975, 0.055, annotate, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.6, color="#333333", linespacing=1.45,
                bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F7", ec="#BBBBBB", lw=0.6))


def note_text(b, err_kind):
    r = summ.loc[b]
    err = SD if err_kind == "sd" else SE
    same = "是（Top-10 完全相同）" if bool(r["same_source_set"]) else "否"
    return ("感染源：各方法 Top-10 全部节点（%d 源 vs %d 源；与本文重合 %d/%d，同源集 %s）\n"
            "本文：%s\n"
            "%s：%s\n"
            "终态 ρ(%d)：%.4f vs %.4f（Δ = %+.4f）\n"
            "终态 %s：%.4f vs %.4f\n"
            "达半时间 t50：%d vs %d 步　面积 ∫ρdt：%.2f vs %.2f"
            % (NSRC, NSRC, int(r["seed_overlap"]), K, same,
               str(r["seeds_ours"]).replace(",", "、"),
               b, str(r["seeds_base"]).replace(",", "、"),
               T, MEAN[(b, "OURS")][-1], MEAN[(b, b)][-1],
               MEAN[(b, b)][-1] - MEAN[(b, "OURS")][-1],
               err_kind.upper(), err[(b, "OURS")][-1], err[(b, b)][-1],
               int(r["t50_ours"]), int(r["t50_base"]),
               trapz(MEAN[(b, "OURS")], tt), trapz(MEAN[(b, b)], tt)))


# ---------------- 逐张出图（±SE，每 ERRSTEP_MAIN 步一根误差棒） ----------------
files = []
for i, b in enumerate(PAIRS, 1):
    fig = plt.figure(figsize=(7.6, 4.75))
    ax = fig.add_axes([0.098, 0.145, 0.878, 0.635])
    draw_panel(ax, b, "se", ERRSTEP_MAIN, annotate=note_text(b, "se"))
    fig.suptitle("图UB-TS%d  本文方法与 %s（%s）：Top-10 全量种子多源 SIR 传播曲线\n"
                 "逐步误差棒 ±1 SE（每 %d 步一根）；β = %.2f，T = %d"
                 % (i, b, FULL[b], ERRSTEP_MAIN, BETA, T), fontsize=10.2, y=0.985,
                 linespacing=1.5)
    fn = "figUB_top10err_OURS_vs_%s_%s.png" % (b, TAG)
    fig.savefig(os.path.join(FIG, fn), dpi=200)
    plt.close(fig)
    files.append(fn)
    print("[ok]", fn)


# ---------------- 总览（可指定误差棒间隔与误差类型） ----------------
def draw_grid(err_kind, err_step, fname, suptitle, ncol=5):
    nrow = int(np.ceil(len(PAIRS) / ncol))
    fig = plt.figure(figsize=(21.0, 4.6 * nrow))
    gs = fig.add_gridspec(nrow, ncol, wspace=0.26, hspace=0.50,
                          left=0.045, right=0.99, top=0.885, bottom=0.072)
    for idx, b in enumerate(PAIRS):
        r, c = divmod(idx, ncol)
        ax = fig.add_subplot(gs[r, c])
        draw_panel(ax, b, err_kind, err_step, lw_ours=2.7, lw_base=1.8, ms=6.5,
                   fs_label=8.8, fs_tick=7.5, fs_leg=7.4, leg_anchor=(0.99, 0.035))
        _err = (SD if err_kind == "sd" else SE)
        ax.set_title("(%s) 本文 Top-10 vs %s Top-10（各 %d 源，重合 %d/%d，同源集 %s）\n"
                     "Δρ(%d) = %+.4f｜终态 %s %.4f / %.4f"
                     % (chr(97 + idx), b, NSRC, int(summ.loc[b, "seed_overlap"]), K,
                        "是" if bool(summ.loc[b, "same_source_set"]) else "否",
                        T, float(summ.loc[b, "delta_end"]), err_kind.upper(),
                        _err[(b, "OURS")][-1], _err[(b, b)][-1]),
                     fontsize=8.2, linespacing=1.35)
        if r == nrow - 1:
            ax.set_xlabel("传播时间步 t", fontsize=8.6)
        if c == 0:
            ax.set_ylabel("累计感染节点比例 ρ(t)", fontsize=8.6)
        if idx == 0:
            h0, l0 = ax.get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.972), ncol=2,
               fontsize=11.5, frameon=True, framealpha=0.95, borderpad=0.4)
    fig.suptitle(suptitle, fontsize=12.6, y=0.997)
    fig.savefig(os.path.join(FIG, fname), dpi=170)
    plt.close(fig)
    print("[ok]", fname)


draw_grid("se", ERRSTEP_MAIN, "figUB_top10err_grid_%s.png" % TAG,
          "图UB-TSG  本文方法与 %d 个对比基线：Top-10 全量种子（各 %d 源）多源 SIR 传播曲线两两对比"
          "（逐步误差棒 ±1 SE，每 %d 步一根；β = %.2f，T = %d）"
          % (len(PAIRS), NSRC, ERRSTEP_MAIN, BETA, T))

draw_grid("se", ERRSTEP_FULL, "figUB_top10err_step1_grid_%s.png" % TAG,
          "图UB-TSG1  同上，全分辨率版：误差棒画在**每一个时间步**上（共 %d 根/曲线；"
          "±1 SE；β = %.2f，T = %d）" % (T + 1, BETA, T))

draw_grid("sd", ERRSTEP_MAIN, "figUB_top10err_sd_grid_%s.png" % TAG,
          "图UB-TSGS  同上，误差棒改为 ±1 SD（重复间标准差，ddof = 1；每 %d 步一根；"
          "β = %.2f，T = %d）" % (ERRSTEP_MAIN, BETA, T))

print("共输出 %d 张单组误差棒图 + 3 张总览（±SE 每 %d 步 / ±SE 每步 / ±SD 每 %d 步）"
      % (len(files), ERRSTEP_MAIN, ERRSTEP_MAIN))
