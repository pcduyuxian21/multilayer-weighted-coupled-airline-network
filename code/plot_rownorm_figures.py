# -*- coding: utf-8 -*-
"""
行归一化传播口径对照实验 —— 图件绘制（不改动论文既有图件）
==========================================================
按论文既有图件样式复刻本次对照实验的结果：

  figRN1_tau_bars.png     复刻论文图 4  —— 新口径下 11 方法 Kendall τ 条形图（1×3）
  figRN2_tau_compare.png  对照核心图    —— 旧口径 vs 新口径 τ 双横条对照（1×3）
  figRN3_sigma_dist.png   区分度诊断    —— 旧/新口径 σ 分布对比（1×3）
  figRN4_beta0_scan.png   复刻论文图 12 —— τ 与位次随 β0 的变化（1×3，双 y 轴）

数据源（只读，不修改）：
  results_real/sigma_real.csv           旧口径 σ
  results_real/tau_vs_sigma_real.csv    旧口径 τ
  results_rownorm/sigma_rownorm.csv     新口径 σ
  results_rownorm/tau_vs_sigma_rownorm.csv 新口径 τ
  results_rownorm/beta0_scan_rownorm.csv   β0 扫描

运行：D:/Python/Python310/python.exe code/plot_rownorm_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
ROOT = os.path.join(BASE, "_历史归档", "results_rownorm")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

MODELS = ["SI", "SIR", "IC"]
C_OURS = "#c0392b"      # 本文方法（红）
C_BASE = "#2c5f8a"      # 基线（蓝）
C_OLD = "#9aa5b1"       # 旧口径（灰）
C_NEW = "#0f6fbe"       # 新口径（亮蓝）

# ------------------------------------------------------------------ 读数据
old_sig = pd.read_csv(os.path.join(RES, "sigma_real.csv"), encoding="utf-8-sig", index_col=0)[MODELS]
new_sig = pd.read_csv(os.path.join(ROOT, "sigma_rownorm.csv"), encoding="utf-8-sig", index_col=0)[MODELS]
tau_old = pd.read_csv(os.path.join(RES, "tau_vs_sigma_real.csv"), encoding="utf-8-sig", index_col=0)[MODELS]
tau_new = pd.read_csv(os.path.join(ROOT, "tau_vs_sigma_rownorm.csv"), encoding="utf-8-sig", index_col=0)[MODELS]

common = old_sig.index.intersection(new_sig.index)
old_sig, new_sig = old_sig.loc[common], new_sig.loc[common]
tau_old = tau_old.reindex(tau_new.index)

# 方法显示顺序：固定把本文方法放最前，其余按新口径 SI 的 τ 降序
others = [m for m in tau_new.index if m != "OURS"]
others = sorted(others, key=lambda m: -tau_new.loc[m, "SI"])
ORDER = ["OURS"] + others
print(f"方法顺序（{len(ORDER)} 种）: {ORDER}")

# ================================================================== 图 RN1
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
for ax, model in zip(axes, MODELS):
    order_m = sorted(tau_new.index, key=lambda m: -tau_new.loc[m, model])
    vals = [tau_new.loc[m, model] for m in order_m]
    cols = [C_OURS if m == "OURS" else C_BASE for m in order_m]
    bars = ax.bar(range(len(order_m)), vals, color=cols, width=0.72)
    ax.set_xticks(range(len(order_m)))
    ax.set_xticklabels(order_m, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Kendall τ")
    ax.set_title(f"({model}) 与 {model} 传播能力排序的相关性")
    ax.set_ylim(0, max(vals) * 1.16)   # 为柱顶旋转数值留白
    ax.grid(alpha=0.3, axis="y")
    # 柱顶标注 τ 数值（差异在 0.0x 量级，需直接读数）
    span = max(vals) - min(vals)
    for i, (m, v) in enumerate(zip(order_m, vals)):
        ax.text(i, v + span * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5,
                rotation=90, color=C_OURS if m == "OURS" else "#5b6770")
axes[0].legend(handles=[Patch(color=C_OURS, label="本文方法"),
                        Patch(color=C_BASE, label="对比基线")],
               fontsize=8.5, loc="upper right")
fig.suptitle(f"行归一化传播口径下各方法排序精度（beta0 = 1.0，{len(ORDER)} 方法）", fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "figRN1_tau_bars.png"), dpi=200, bbox_inches="tight")
plt.close()
print("已保存 figRN1_tau_bars.png")

# ================================================================== 图 RN2
fig, axes = plt.subplots(1, 3, figsize=(16.2, 6.2), sharey=True)
ypos = np.arange(len(ORDER))[::-1]          # 自上而下 = ORDER
h = 0.36
for ax, model in zip(axes, MODELS):
    v_old = [tau_old.loc[m, model] for m in ORDER]
    v_new = [tau_new.loc[m, model] for m in ORDER]
    ax.barh(ypos + h / 2, v_old, height=h, color=C_OLD, label="旧口径 beta = beta0·w/w_max")
    cols = [C_OURS if m == "OURS" else C_NEW for m in ORDER]
    ax.barh(ypos - h / 2, v_new, height=h, color=cols, label="新口径 beta = beta0·w/sum(w)（行归一）")
    # 杆间连线，强化"下降/上升"的视觉
    for y, a, b in zip(ypos, v_old, v_new):
        ax.plot([a, b], [y + h / 2, y - h / 2], color="#4a5560", lw=0.8, alpha=0.65, zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([("本文方法" if m == "OURS" else m) for m in ORDER], fontsize=9)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "本文方法":
            lab.set_color(C_OURS)
            lab.set_fontweight("bold")
    ax.set_xlabel("Kendall τ")
    ax.set_title(f"({model}) 与 {model} 传播能力的排序相关性")
    ax.grid(alpha=0.3, axis="x")
axes[0].legend(fontsize=8.5, loc="lower right")
fig.suptitle("传播口径改动前后各方法 Kendall τ 对照（旧口径 w/w_max → 新口径行归一化）",
             fontsize=12.5, y=0.99)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "figRN2_tau_compare.png"), dpi=200, bbox_inches="tight")
plt.close()
print("已保存 figRN2_tau_compare.png")

# ================================================================== 图 RN3
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
for ax, model in zip(axes, MODELS):
    a, b = old_sig[model], new_sig[model]
    lo = min(a.min(), b.min()); hi = max(a.max(), b.max())
    bins = np.linspace(lo, hi, 44)
    ax.hist(a, bins=bins, color=C_OLD, alpha=0.85, label="旧口径（w/w_max）", density=True)
    ax.hist(b, bins=bins, color=C_OURS, alpha=0.62, label="新口径（行归一化）", density=True)
    qa = a.quantile(.75) - a.quantile(.25)
    qb = b.quantile(.75) - b.quantile(.25)
    ax.text(0.03, 0.95,
            f"IQR/均值\n旧 {qa/a.mean():.3f}\n新 {qb/b.mean():.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c8cdd2", alpha=0.92))
    ax.set_xlabel("单种子最终感染比例 σ")
    ax.set_ylabel("概率密度")
    ax.set_title(f"({model}) σ 分布：旧口径 vs 新口径")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")
fig.suptitle("传播口径改动对 σ 区分度的影响（新口径 SI 分布高度集中 → τ 失去分辨力）",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "figRN3_sigma_dist.png"), dpi=200, bbox_inches="tight")
plt.close()
print("已保存 figRN3_sigma_dist.png")

# ================================================================== 图 RN4
scan = pd.read_csv(os.path.join(ROOT, "beta0_scan_rownorm.csv"), encoding="utf-8-sig")
fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
SERIES = [("tau_OURS", "本文方法", C_OURS, 2.6),
          ("tau_DC", "DC", "#2e7d32", 1.3),
          ("tau_WKS", "WKS", "#e08a1e", 1.3),
          ("tau_best_baseline", "最优基线", "#5b6770", 1.3)]
for ax, model in zip(axes, MODELS):
    sub = scan[scan.model == model].sort_values("beta0")
    xs = sub.beta0.values
    for key, lab, col, lw in SERIES:
        if key == "tau_best_baseline":
            ax.plot(xs, sub[key], "--", lw=lw, color=col, marker="^", ms=4, label=lab)
        else:
            ax.plot(xs, sub[key], "-", lw=lw, color=col,
                    marker="o" if key == "tau_OURS" else "s", ms=5 if key == "tau_OURS" else 4,
                    label=lab, zorder=5 if key == "tau_OURS" else 2)
    ax.set_xscale("log")
    ax.set_xlabel("beta0（对数轴）")
    ax.set_ylabel("Kendall τ")
    ax.set_title(f"({model}) τ 随 beta0 的变化")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(xs, sub["rank_OURS"], ":", color="#7b4fa0", lw=1.6, marker="v", ms=4)
    ax2.set_ylim(len(ORDER) + 0.5, 0.5)
    ax2.set_yticks(range(1, len(ORDER) + 1, 2))
    ax2.set_ylabel("本文方法 τ 位次（虚线，越小越优）", color="#7b4fa0", fontsize=9)
    ax2.tick_params(axis="y", colors="#7b4fa0", labelsize=8)
    h1, l1 = ax.get_legend_handles_labels()
    ax.legend(h1 + [plt.Line2D([], [], ls=":", color="#7b4fa0", marker="v", ms=4)],
              l1 + ["本文方法位次"], fontsize=8, loc="lower right")
_lo = float(min(scan[k].min() for k in ["tau_OURS", "tau_DC", "tau_WKS", "tau_best_baseline"]))
_hi = float(max(scan[k].max() for k in ["tau_OURS", "tau_DC", "tau_WKS", "tau_best_baseline"]))
fig.suptitle(f"行归一化口径下传播参数 beta0 敏感性（全区间 τ = {_lo:.2f}–{_hi:.2f}，无高区分度区间）",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "figRN4_beta0_scan.png"), dpi=200, bbox_inches="tight")
plt.close()
print("已保存 figRN4_beta0_scan.png")

# ------------------------------------------------------------------ 控制台摘要
print("\nτ 对照（新口径，按位次）：")
for model in MODELS:
    t = tau_new[model].sort_values(ascending=False)
    print(f"\n--- {model} ---")
    for i, (m, v) in enumerate(t.items(), 1):
        print(f"  #{i:<2} {m:<9} {v:.4f}   (旧 {tau_old.loc[m, model]:.4f})")
print("\nDONE. 图件目录：" + FIG)
