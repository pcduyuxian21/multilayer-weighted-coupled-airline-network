# -*- coding: utf-8 -*-
"""
§5.4.2 差异种子多源 SIR 对比图 · **随机源放开版** · 逐步误差棒（β = 0.01，T = 200）
=====================================================================================
作者 2026-09-19 指令（本轮）：
    “重跑实验，保证传播的随机性，不写死。数据结果存储在路径
     E:\\WorkBuddy\\working\\paper\\paper_1\\paper_output_unified_noPC_MC 下。”

本脚本口径：
    · 数据全部来自 `run_sir_diffseeds_rand.py` 的落盘结果，**本脚本不做任何仿真**；
    · 输出目录默认 = 交付树新子目录 paper_output_unified_noPC_MC/results_sir_diffseeds_rand/figures/，
      可用 SIR_OUT / FIG_DIR 覆盖。**不写入 results_sir_uniform/，不覆盖任何既有文件**；
    · 基线集 12 个（与本文方法合计 13 种），PAIRS 顺序与作者给出的顺序逐字一致；
    · **误差棒取重复均值的标准误，即 ±1 SE（= 逐点 SD / sqrt(RUNS)，RUNS = 40）**；
      另在控制台同时打印 ±1 SD 的逐点量级，便于核对两种离散度的差异；
    · 误差棒默认每 ERRSTEP = 5 步画一根；另输出每 1 步的全分辨率总览，供逐点核对。

与上一版（plot_sir_diffseeds_13m_errbar.py）的差别：**仅数据来源目录**
（探索树 results_sir_uniform → 交付树 results_sir_diffseeds_rand）与文档说明；
绘图逻辑、样式、子图字母序全部逐字未改。

数据来源（本脚本只读取）：
    band_diffseeds_beta0.01_T200.csv    24 条曲线的逐时间步 mean / sd / se 及 ± 上下界
    diffseeds_beta0.01_T200_summary.csv 各组派生指标（差异节点、终态、t50、面积…）
    meta_diffseeds_beta0.01_T200.json   实验元数据（含本次随机种子 seed_used）
所有标注数字均在运行时派生，脚本内不写死结论数值。

运行：D:/Python/Python310/python.exe plot_sir_diffseeds_rand_errbar.py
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
ROOT = os.path.dirname(BASE)                       # = paper_output_unified_noPC_MC/
OUT = os.path.abspath(os.environ.get("SIR_OUT")
                      or os.path.join(BASE, "data", "results_sir_sec542"))
RES = os.path.join(BASE, "data", "results_real")
FIG = os.path.abspath(os.environ.get("FIG_DIR") or os.path.join(OUT, "figures"))
os.makedirs(FIG, exist_ok=True)

BETA = 0.01
T_RUN = 200
K = 10
XSTEP = 50
MKSTEP = 20                 # 均值线的标记间隔
ERRSTEP_MAIN = 5            # 默认误差棒间隔（41 根）
ERRSTEP_FULL = 1            # 全分辨率变体（201 根）
ERR_KIND = "se"             # 误差棒主口径 = 重复均值的 ±1 标准误
TAG = "beta%.2f_T%d" % (BETA, T_RUN)
# 基线集：默认 12 个（探索口径）；可用 SIR_PAIRS 覆盖为论文口径的 9 个，
# 例如 SIR_PAIRS="DC,BC,CC,EC,PR,WKS,DCC,PC,FTOPSIS"（顺序 = §5.2 呈现顺序 = 图 6 子图字母序）。
# ★ 图 6 子图字母序（论文 §5.2 呈现顺序）：(a)DC (b)BC (c)CC (d)EC (e)PR (f)WKS
#   (g)EDCC (h)DCC (i)PC (j)FTOPSIS —— 与 _DEFAULT_PAIRS 仅在 PC / DCC 先后上不同。
FIG6_ORDER = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "DCC", "PC", "FTOPSIS"]
# 默认基线集 = 论文现行 10 个基线，顺序 = unified_baseline_config.json 的 all_baselines
# （运行组序；面板编号 图UB-D1..D10 由本表顺序决定，故默认运行即复现论文图 6）。
# 需要 13 方法探索口径时用 SIR_PAIRS 覆盖为 12 个。
_DEFAULT_PAIRS = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "PC", "DCC", "FTOPSIS"]
_env_pairs = os.environ.get("SIR_PAIRS", "").strip()
PAIRS = ([p.strip() for p in _env_pairs.split(",") if p.strip()]
         if _env_pairs else list(_DEFAULT_PAIRS))

C_OURS = "#C0392B"
STYLE = {
    "OURS":    (C_OURS,    "*"),
    "DC":      ("#1F6F3F", "s"),
    "BC":      ("#E67E22", "o"),
    "CC":      ("#8E44AD", "^"),
    "EC":      ("#16A085", "v"),
    "PR":      ("#2980B9", "D"),
    "WKS":     ("#F1C40F", "P"),
    "EDCC":    ("#7F8C8D", "X"),
    "PC":      ("#9B59B6", "p"),
    "MVC":     ("#0E6655", "d"),
    "DCC":     ("#D35400", "h"),
    "MC":      ("#B03A2E", ">"),
    "FTOPSIS": ("#34495E", "<"),
}
FULL = {"OURS": "本文方法", "DC": "度中心性", "BC": "介数中心性", "CC": "接近中心性",
        "EC": "特征向量中心性", "PR": "PageRank", "WKS": "加权 K-shell",
        "EDCC": "有效距离接近中心性", "PC": "加权参与系数", "MVC": "模块度活力",
        "DCC": "度-聚类系数融合中心性", "MC": "M-中心性", "FTOPSIS": "FMEA-TOPSIS"}
_unknown = [b for b in PAIRS if b not in STYLE]
assert not _unknown, "SIR_PAIRS 含未知基线：%s" % _unknown
assert set(_DEFAULT_PAIRS) == set(FIG6_ORDER), \
    "默认基线集必须与图 6 字母序方法集一致"


def trapz(y, x):
    try:
        return float(np.trapezoid(y, x))
    except AttributeError:
        return float(np.trapz(y, x))


# ------------------------------------------------------------------ 数据
band = pd.read_csv(os.path.join(OUT, "band_diffseeds_%s.csv" % TAG), index_col=0)
summ = pd.read_csv(os.path.join(OUT, "diffseeds_%s_summary.csv" % TAG)).set_index("baseline")
meta = json.load(open(os.path.join(OUT, "meta_diffseeds_%s.json" % TAG), encoding="utf-8"))
T = band.shape[1] - 1
assert T == T_RUN, "曲线时程 %d 与设定 %d 不一致" % (T, T_RUN)
tt = np.arange(T + 1, dtype=float)
RUNS = int(meta["runs"])
N_SUPRA = int(meta["n_nodes_supra"])
SEED_USED = meta.get("randomness", {}).get("seed_used", "?")


def series(b, side, kind):
    key = "%s|%s|%s" % (b, side, kind)
    assert key in band.index, "band 文件缺少行 %s" % key
    return band.loc[key].values.astype(float)


MEAN = {(b, s): series(b, s, "mean") for b in PAIRS for s in ("OURS", b)}
SD = {(b, s): series(b, s, "sd") for b in PAIRS for s in ("OURS", b)}
SE = {(b, s): series(b, s, "se") for b in PAIRS for s in ("OURS", b)}

# 与 summary 交叉核对：band 的 mean 必须与 curves_*.csv 的曲线逐点一致
cur = pd.read_csv(os.path.join(OUT, "curves_diffseeds_%s.csv" % TAG), index_col=0)
for b in PAIRS:
    for side in ("OURS", b):
        a = cur.loc["%s|%s" % (b, side)].values.astype(float)
        assert np.allclose(a, MEAN[(b, side)], atol=1e-12), "band 与 curves 不一致：%s|%s" % (b, side)

# y 轴上限：容纳 最大(均值 + 绘图口径的误差棒)
_ERRMAIN = SD if ERR_KIND == "sd" else SE
_ymax = max((MEAN[k] + _ERRMAIN[k]).max() for k in MEAN)
YLIM_TOP = float(min(1.0, _ymax + 0.04))

print("=" * 96)
print("β = %.2f  T = %d  RUNS = %d  逐步误差棒图（N = %d 层拷贝节点，rho(A) = %.2f，beta_c ≈ %.4f）"
      % (BETA, T, RUNS, N_SUPRA, float(meta["rho_A"]), float(meta["beta_c"])))
print("本次随机源：模式 = %s，seed_used = %s（非写死）"
      % (meta.get("randomness", {}).get("seed_mode", "?"), SEED_USED))
print("误差棒主口径：均值 ± 1 %s（%s；RUNS = %d 次重复）"
      % (ERR_KIND.upper(),
         "逐点重复间标准差" if ERR_KIND == "sd" else "逐点重复均值的标准误 = SD/sqrt(%d) = SD/%.2f"
         % (RUNS, np.sqrt(RUNS)), RUNS))
print("=" * 96)
print("%-9s %5s %10s %10s %10s %10s %10s %10s"
      % ("baseline", "k", "终态(本文)", "终态(基线)", "Δ终态",
         "终态SE(本)", "终态SE(基)", "2xSE(合成)"))
for b in PAIRS:
    r = summ.loc[b]
    se2 = 2.0 * float(np.hypot(r["se_ours"], r["se_base"]))
    print("%-9s %5d %10.4f %10.4f %+10.4f %10.4f %10.4f %10.4f"
          % (b, int(r["n_diff"]), r["end_ours"], r["end_base"], r["delta_end"],
             SE[(b, "OURS")][-1], SE[(b, b)][-1], se2))

_all_sd = np.concatenate([SD[k] for k in SD])
_all_se = np.concatenate([SE[k] for k in SE])
ncurve = len(SD)
_i = int(np.argmax([SD[k].max() for k in SD]))
_b = list(SD.keys())[_i]
print("-" * 96)
print("全部 %d 条曲线的逐点 SD：%.4f–%.4f（中位 %.4f）；全曲线最大 SD 出现在 %s 的 t = %d"
      % (ncurve, _all_sd.min(), _all_sd.max(), float(np.median(_all_sd)), _b,
         int(np.argmax(SD[_b]))))
print("全部 %d 条曲线的逐点 SE：%.4f–%.4f（中位 %.4f）；= SD / sqrt(%d) = SD / %.2f"
      % (ncurve, _all_se.min(), _all_se.max(), float(np.median(_all_se)), RUNS, np.sqrt(RUNS)))
print("峰值 SE 区间：%.4f–%.4f（各曲线自身逐点最大）"
      % (min(SE[k].max() for k in SE), max(SE[k].max() for k in SE)))
print("终态 SE：本文侧 %.4f–%.4f，基线侧 %.4f–%.4f"
      % (min(SE[(b, "OURS")][-1] for b in PAIRS), max(SE[(b, "OURS")][-1] for b in PAIRS),
         min(SE[(b, b)][-1] for b in PAIRS), max(SE[(b, b)][-1] for b in PAIRS)))
_conf = np.array([2.0 * SE[(b, "OURS")][-1] for b in PAIRS] +
                 [2.0 * SE[(b, b)][-1] for b in PAIRS])
print("终态 ±2SE 半宽：%.4f–%.4f（中位 %.4f）" % (_conf.min(), _conf.max(), float(np.median(_conf))))
print("y 轴上限取 %.4f（容纳 最大(均值 + 1 %s) = %.4f）" % (YLIM_TOP, ERR_KIND.upper(), _ymax))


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
            label="本文方法差异种子（%d 源，±1 %s）" % (int(summ.loc[b, "n_diff"]), err_kind.upper()))
    ax.plot(tt, yb, "--", color=cb, lw=lw_base, marker=mk, markevery=MKSTEP,
            ms=ms * 0.65, markeredgecolor="#333333" if b == "WKS" else "white",
            markeredgewidth=0.7, zorder=9,
            label="%s 差异种子（%d 源，±1 %s）"
                  % (b, int(summ.loc[b, "n_diff"]), err_kind.upper()))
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
    return ("差异种子 %d vs %d（Top-10 重合 %d/%d）\n"
            "本文：%s\n"
            "%s：%s\n"
            "终态 ρ(%d)：%.4f vs %.4f（Δ = %+.4f）\n"
            "终态 %s：%.4f vs %.4f\n"
            "达半时间 t50：%d vs %d 步　面积 ∫ρdt：%.2f vs %.2f"
            % (int(r["n_diff"]), int(r["n_diff"]), int(r["seed_overlap"]), K,
               str(r["seeds_ours_only"]).replace(",", "、"),
               b, str(r["seeds_base_only"]).replace(",", "、"),
               T, MEAN[(b, "OURS")][-1], MEAN[(b, b)][-1],
               MEAN[(b, b)][-1] - MEAN[(b, "OURS")][-1],
               err_kind.upper(), err[(b, "OURS")][-1], err[(b, b)][-1],
               int(r["t50_ours"]), int(r["t50_base"]),
               trapz(MEAN[(b, "OURS")], tt), trapz(MEAN[(b, b)], tt)))


# ---------------- 逐张出图（±1 SE，每 ERRSTEP_MAIN 步一根误差棒） ----------------
files = []
for i, b in enumerate(PAIRS, 1):
    fig = plt.figure(figsize=(7.6, 4.55))
    ax = fig.add_axes([0.098, 0.145, 0.878, 0.625])
    draw_panel(ax, b, ERR_KIND, ERRSTEP_MAIN, annotate=note_text(b, ERR_KIND))
    fig.suptitle("图UB-D%d  本文方法与 %s（%s）的差异种子多源 SIR 传播曲线\n"
                 "逐步误差棒 ±1 SE（每 %d 步一根）；β = %.2f，T = %d（随机种子 %s）"
                 % (i, b, FULL[b], ERRSTEP_MAIN, BETA, T, SEED_USED), fontsize=10.2, y=0.985,
                 linespacing=1.5)
    fn = "figUB_diff_OURS_vs_%s_%s.png" % (b, TAG)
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
        ax.set_title("(%s) 本文 vs %s　Δρ(%d) = %+.4f\n种子 %d vs %d｜终态 %s %.4f / %.4f"
                     % (chr(97 + idx), b, T, float(summ.loc[b, "delta_end"]),
                        int(summ.loc[b, "n_diff"]), int(summ.loc[b, "n_diff"]),
                        err_kind.upper(), _err[(b, "OURS")][-1], _err[(b, b)][-1]),
                     fontsize=8.4, linespacing=1.35)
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


draw_grid(ERR_KIND, ERRSTEP_MAIN, "figUB_diff_grid_%s.png" % TAG,
          "图UB-DG  本文方法与 %d 个对比基线的差异种子多源 SIR 传播曲线两两对比"
          "（逐步误差棒 ±1 SE，每 %d 步一根；β = %.2f，T = %d；随机种子 %s）"
          % (len(PAIRS), ERRSTEP_MAIN, BETA, T, SEED_USED), ncol=4)

draw_grid(ERR_KIND, ERRSTEP_FULL, "figUB_diff_step1_grid_%s.png" % TAG,
          "图UB-DG1  同上，全分辨率版：误差棒画在**每一个时间步**上（共 %d 根/曲线；"
          "±1 SE；β = %.2f，T = %d）" % (T + 1, BETA, T), ncol=4)

print("共输出 %d 张单组误差棒图（±1 SE）+ 2 张总览（每 %d 步 / 每步）"
      % (len(files), ERRSTEP_MAIN))
print("输出目录：%s" % FIG)
