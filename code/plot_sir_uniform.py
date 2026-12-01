# -*- coding: utf-8 -*-
"""
按论文 §5.4 既有实验图的形式，呈现"均匀感染概率扫描"实验结果。

产出（results_sir_uniform/figures/）：
  figUB_tau_betaX.XX.png      单组实验图（复刻论文图 4：各方法 Kendall tau 柱状图），共 10 张
  figUB_grid_tau.png          10 组实验合并总览（2 x 5 子图）
  figUB_tau_vs_beta.png       ★ 横轴 = 感染概率 beta，纵轴 = tau，各方法同图（用户指定）
  figUB_sigma_vs_beta.png     sigma 性质随 beta 的变化（规模 / 区分度 / 与负载和 rho 的相关性）
  figUB_curves_grid.png       Top-10 种子 SIR 传播曲线（复刻论文图 5b 形式），2 x 5

方法数由 tau_by_beta.csv 的行数决定（现为 10 个基线 + 本文方法 = 11 种；含有效距离接近中心性 EDCC）。
运行：D:/Python/Python310/python.exe code/plot_sir_uniform.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "results_sir_uniform")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

C_OURS = "#C0392B"
C_BASE = "#2E86AB"

tau = pd.read_csv(os.path.join(OUT, "tau_by_beta.csv"), index_col=0)
diag = pd.read_csv(os.path.join(OUT, "diagnostics_by_beta.csv"))
METHODS = list(tau.index)

import json
with open(os.path.join(OUT, "meta_uniform.json"), "r", encoding="utf-8") as f:
    META = json.load(f)

diag_main = diag[diag.group == "main"].sort_values("beta").reset_index(drop=True)
diag_all = diag.sort_values("beta").reset_index(drop=True)
BETAS = list(diag_main["beta"].values)          # 10 个用户指定的 beta
BETAS_EXT = list(diag[diag.group == "ext"].sort_values("beta")["beta"].values)
BETA_C = float(META["beta_c"])

SHOW = {"OURS": "本文方法", "DCC": "DCC", "CC": "CC", "EC": "EC", "DC": "DC",
        "WKS": "WKS", "BC": "BC", "PR": "PR",
        "PC": "PC", "FTOPSIS": "FTOPSIS"}
NM = len(METHODS)
PAL = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
BASE_COLORS = [PAL[i] for i in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 3, 5]]


def lbl(m):
    return SHOW.get(m, m)


def col(b):
    return f"b{b:g}"


def diag_row(b):
    return diag_all[np.isclose(diag_all.beta, b)].iloc[0]


# ================================================================ 单组实验图（论文图 4 形式）
def bar_axes(ax, b, compact=False):
    tv = tau[col(b)]
    o = list(tv.sort_values(ascending=False).index)
    ax.bar(range(len(o)), [tv[m] for m in o],
           color=[C_OURS if m == "OURS" else C_BASE for m in o],
           edgecolor="white", linewidth=0.6)
    ax.axhline(0, color="#555555", lw=0.7)
    ax.set_xticks(range(len(o)))
    ax.set_xticklabels([lbl(m) for m in o], rotation=90 if compact else 45,
                       ha="center" if compact else "right",
                       fontsize=6.0 if compact else 8.5)
    ys = tv.values
    lo, hi = min(0.0, ys.min()), max(0.05, ys.max())
    pad = 0.12 * (hi - lo)
    ax.set_ylim(lo - pad, hi + 1.6 * pad)
    for i, m in enumerate(o):
        v = tv[m]
        ax.text(i, v + (0.03 * (hi - lo) if v >= 0 else -0.055 * (hi - lo)),
                f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=5.6 if compact else 7.2, color="#333333")
    rw = diag_row(b)
    r = int(tv.rank(ascending=False)["OURS"])
    ax.set_title(f"β = {b:.2f}   攻击率 {rw.mean_sigma*100:.1f}%   R0 = {rw.r0_gamma_weighted:.1f}\n"
                 f"本文方法第 {r}/{NM} 名", fontsize=9.0)
    ax.grid(alpha=0.28, axis="y")
    ax.tick_params(axis="y", labelsize=7)


for b in BETAS:
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    bar_axes(ax, b)
    ax.set_ylabel("Kendall tau")
    fig.suptitle(f"图UB  各方法排序与 SIR 真实传播能力的 Kendall tau"
                 f"（均匀感染概率 β = {b:.2f}）", fontsize=11.5, y=1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"figUB_tau_beta{b:.2f}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
print("[ok] figUB_tau_beta*.png  (10)")

fig, axes = plt.subplots(2, 5, figsize=(20.5, 8.8))
for ax, b in zip(axes.ravel(), BETAS):
    bar_axes(ax, b, compact=True)
axes[0, 0].set_ylabel("Kendall tau")
axes[1, 0].set_ylabel("Kendall tau")
fig.suptitle(f"图UB-G  均匀感染概率扫描：10 组 SIR 实验中 {NM} 个方法的排序精度（复刻论文图 4 形式）",
             fontsize=13, y=1.005)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figUB_grid_tau.png"), dpi=180, bbox_inches="tight")
plt.close(fig)
print("[ok] figUB_grid_tau.png")

# ================================================================ ★ tau - beta 汇总图（主图）
xs = np.arange(len(BETAS))
fig, ax = plt.subplots(figsize=(12.4, 6.6))
ci = 0
for m in METHODS:
    ys = np.array([tau.loc[m, col(b)] for b in BETAS], dtype=float)
    if m == "OURS":
        ax.plot(xs, ys, "-o", color=C_OURS, lw=3.6, ms=9, zorder=10,
                label="本文方法 OURS", markeredgecolor="white", markeredgewidth=1.2)
    else:
        ax.plot(xs, ys, "-o", color=BASE_COLORS[ci % len(BASE_COLORS)], lw=1.4,
                alpha=0.95, ms=4.2, label=lbl(m))
        ci += 1
for xi, b in zip(xs, BETAS):
    r = int(tau[col(b)].rank(ascending=False)["OURS"])
    ax.annotate(str(r), (xi, tau.loc["OURS", col(b)]), textcoords="offset points",
                xytext=(0, 11), ha="center", fontsize=9.5,
                color=C_OURS if r > 1 else "#1E7A46", fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([f"{b:.2f}" for b in BETAS], fontsize=10)
ax.set_xlim(-0.6, len(BETAS) - 0.4)
ax.set_ylim(0.28, 0.70)
ax.set_xlabel("感染概率 β（所有节点统一取值）", fontsize=11.5)
ax.set_ylabel("Kendall tau（方法排序 vs SIR 真实传播能力）", fontsize=11.5)
ax.set_title(f"图UB-1  SIR 排序精度 τ 随感染概率 β 的变化（{NM} 个方法同图）\n"
             "红色数字 = 本文方法的位次（1 = 最优）", fontsize=12.5)
ax.grid(alpha=0.3)
ax.legend(ncol=7, fontsize=8.6, loc="lower center", bbox_to_anchor=(0.5, 0.01),
          frameon=False, columnspacing=1.1, handlelength=1.9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figUB_tau_vs_beta.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("[ok] figUB_tau_vs_beta.png")

# -------- 补充：含阈值附近点的对数轴全扫图 --------
fig, ax = plt.subplots(figsize=(12.0, 6.2))
ax.axvline(BETA_C, color="#7F8C8D", lw=1.1, ls="-.", zorder=1)
ax.text(BETA_C * 1.07, 0.265, "疫情阈值 bc", fontsize=8, color="#555555", rotation=90,
        va="bottom", ha="left")
xa = np.array(sorted(BETAS_EXT + BETAS))
ci = 0
for m in METHODS:
    ys = np.array([tau.loc[m, col(b)] for b in xa], dtype=float)
    if m == "OURS":
        ax.plot(xa, ys, "-o", color=C_OURS, lw=3.2, ms=7, zorder=10,
                label="本文方法 OURS", markeredgecolor="white", markeredgewidth=1.0)
    else:
        ax.plot(xa, ys, "-", color=BASE_COLORS[ci % len(BASE_COLORS)], lw=1.35,
                alpha=0.9, marker="o", ms=3.0, label=lbl(m))
        ci += 1
ax.set_xscale("log")
ax.set_xlabel("感染概率 β（对数轴；左侧 7 点为阈值附近的补充扫描）", fontsize=11)
ax.set_ylabel("Kendall tau", fontsize=11)
ax.set_ylim(0.25, 0.75)
ax.set_title("图UB-1b  全 β 扫描（含阈值附近补充点）", fontsize=12)
ax.grid(alpha=0.3, which="both")
ax.legend(ncol=7, fontsize=8.4, loc="lower center", bbox_to_anchor=(0.5, 0.01),
          frameon=False, columnspacing=1.1, handlelength=1.9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figUB_tau_vs_beta_log.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("[ok] figUB_tau_vs_beta_log.png")

# ================================================================ sigma 性质随 beta
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.2, 5.0))
a1.plot(diag_all["beta"], diag_all["mean_sigma"], "-o", color="#2E86AB", lw=2, ms=6,
        label="σ 均值（终态感染率 / 攻击率）")
a1.plot(diag_all["beta"], diag_all["cv"], "-s", color="#27AE60", lw=1.6, ms=5,
        label="σ 的变异系数 cv（区分度）")
a1.axvline(BETA_C, color="#7F8C8D", lw=1.0, ls="-.")
a1.text(BETA_C * 1.06, 0.02, "βc", fontsize=8, color="#555555")
a1.set_xscale("log")
a1.set_xlabel("感染概率 β"); a1.set_ylabel("数值")
a1.set_title("(a) 疫情规模与 σ 的区分度", fontsize=11)
a1.legend(fontsize=9); a1.grid(alpha=0.3, which="both")
a1b = a1.twinx()
a1b.plot(diag_all["beta"], diag_all["r0_gamma_weighted"], "--", color="#C0392B", lw=1.4,
         label="理论 R0（含异质恢复）")
a1b.axhline(1.0, color="#C0392B", lw=0.7, ls=":")
a1b.set_ylabel("理论 R0", color="#C0392B")
a1b.tick_params(axis="y", colors="#C0392B")
a1b.legend(fontsize=8.5, loc="center right")

w = 0.36
x = np.arange(len(diag_all))
a2.axhline(0, color="#888888", lw=0.8, ls="--")
a2.bar(x - w / 2, diag_all["corr_load"], w, color="#2E86AB", label="corr(σ, 节点负载)")
a2.bar(x + w / 2, diag_all["corr_rho"], w, color="#27AE60", label="corr(σ, ρ 负载-邻域比)")
a2.set_xticks(x)
a2.set_xticklabels([f"{b:g}" for b in diag_all["beta"]], fontsize=7,
                   rotation=90, ha="center")
a2.set_xlabel("感染概率 β"); a2.set_ylabel("Pearson 相关系数")
a2.set_ylim(-0.4, 1.08)
a2.set_title("(b) σ 的靶心由谁决定", fontsize=11)
a2.legend(fontsize=9, loc="upper left"); a2.grid(alpha=0.3, axis="y")
fig.suptitle("图UB-2  σ 的性质随感染概率 β 的变化（含阈值附近补充点）", fontsize=12.5, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figUB_sigma_vs_beta.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("[ok] figUB_sigma_vs_beta.png")

# ================================================================ Top-10 SIR 曲线（论文图 5b 形式）
kow = pd.read_csv(os.path.join(OUT, "topk10_curves_by_beta.csv"))
fig, axes = plt.subplots(2, 5, figsize=(21, 8.4), sharex=True)
for ax, b in zip(axes.ravel(), BETAS):
    sub = kow[np.isclose(kow.beta, b)]
    for m in METHODS:
        d = sub[sub.method == m].sort_values("t")
        ax.plot(d["t"], d["ratio"], lw=2.6 if m == "OURS" else 1.0,
                color=C_OURS if m == "OURS" else None,
                alpha=1.0 if m == "OURS" else 0.62,
                zorder=10 if m == "OURS" else 1)
    ax.set_title(f"β = {b:.2f}（攻击率 {diag_row(b).mean_sigma*100:.1f}%）", fontsize=10)
    ax.grid(alpha=0.28); ax.tick_params(labelsize=7.5)
axes[0, 0].set_ylabel("累计感染节点比例")
axes[1, 0].set_ylabel("累计感染节点比例")
for ax in axes[1]:
    ax.set_xlabel("传播时间步 t")
fig.legend(handles=[Line2D([], [], color=C_OURS, lw=3, label="本文方法 OURS"),
                    Line2D([], [], color="#999999", lw=1.2, label=f"其余 {NM-1} 个基线方法")],
           loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.015))
fig.suptitle("图UB-3  Top-10 种子 SIR 传播曲线（10 组感染概率；复刻论文图 5b 形式）",
             fontsize=13, y=1.005)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figUB_curves_grid.png"), dpi=170, bbox_inches="tight")
plt.close(fig)
print("[ok] figUB_curves_grid.png")

# ================================================================ 汇总表
tau.round(4).to_csv(os.path.join(OUT, "tau_by_beta_paper_style.csv"),
                    encoding="utf-8-sig", float_format="%.4f")
diag.round(4).to_csv(os.path.join(OUT, "diagnostics_by_beta_paper_style.csv"),
                     index=False, encoding="utf-8-sig", float_format="%.4f")
print("\n" + "=" * 78)
print(tau.round(4).to_string())
print("\n诊断：")
print(diag.round(4).to_string(index=False))
