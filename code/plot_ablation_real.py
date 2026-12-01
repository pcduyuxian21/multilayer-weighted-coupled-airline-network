# -*- coding: utf-8 -*-
"""图 11（论文 §5.6 消融实验）· **现行 11 方法 / SIR σ 口径** 重绘器。

背景（2026-09-20 作者指令「按现行口径重绘，并同步修改论文内容」）
------------------------------------------------------------------
旧图 `fig5_ablation_real.png`（2026-09-09 10:44）由 `run_experiments_real.py` 的
旧段落产出，存在两处口径不一致：
  ① 只有 3 组（T / TF / TFD），**缺「TFD + 验证驱动 w3」这一组**，而论文表 5 是 4 组；
  ② 纵轴写「与 **SI** σ 的 Kendall τ」，而表 5 与正文用的是 **SIR** σ。
两处都会让读者按图无法复原表 5，故按现行口径重绘。

数据来源（本脚本只读，不做任何仿真）
------------------------------------
    results_sir_uniform/ablation_sir.csv   ← recompute_sir_benchmark.py 的产物
      config, tau, auc, rank
      tau = 与 SIR σ（table 3 的 BETA_MAIN 口径）的 Kendall τ
      auc = 通用 Top-35% 移除效率衰减曲线下面积（越小越优）

产出
----
    图/figures_real/fig5_ablation_real.png    1×2 面板：(a) 传播精度 τ；(b) 移除 AUC

运行：D:/Python/Python310/python.exe 实验材料/程序/plot_ablation_real.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
UNI = os.path.join(BASE, "data", "results_sir_uniform")
FIG = os.path.join(BASE, "figures", "png_real")
os.makedirs(FIG, exist_ok=True)

ab = pd.read_csv(os.path.join(UNI, "ablation_sir.csv"), encoding="utf-8-sig")
assert len(ab) == 4, "期望 4 组消融配置，实际 %d 组" % len(ab)


def split_label(cfg):
    """'TFD（完整三维，CRITIC-auto w3）' → ('TFD', '完整三维\\n(CRITIC-auto w3)')"""
    if "（" not in cfg:
        return cfg, ""
    head, tail = cfg.split("（", 1)
    tail = tail.rstrip("）")
    if "CRITIC-auto" in tail:
        tail = "完整三维\n(CRITIC-auto w3)"          # 括注压缩为一行，避免 x 轴标签互相压盖
    elif "验证驱动" in tail:
        tail = "完整三维\n(验证驱动 w3)"
    return head, tail


ab["head"] = [split_label(c)[0] for c in ab["config"]]
ab["tail"] = [split_label(c)[1] for c in ab["config"]]
ab["xlab"] = [("%s\n%s" % (h, t)) if t else h for h, t in zip(ab["head"], ab["tail"])]

C_TAU = "#2c5f8a"
C_AUC = "#c0392b"
C_HL = "#1e8449"          # 验证驱动那一组的高亮色

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3))
x = np.arange(len(ab))

# ---------------- (a) 传播精度 τ ----------------
ax = axes[0]
cols = [C_HL if "验证驱动" in c else C_TAU for c in ab["config"]]
b = ax.bar(x, ab["tau"].values, 0.58, color=cols, edgecolor="white")
for xi, v, r in zip(x, ab["tau"].values, ab["rank"].values):
    ax.text(xi, v + 0.006, "%.3f" % v, ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(xi, 0.012, "第 %d 名" % int(r), ha="center", va="bottom", fontsize=8.5, color="white")
ax.set_xticks(x)
ax.set_xticklabels(ab["xlab"], fontsize=9.2)
ax.set_ylabel("与 SIR σ 的 Kendall τ", fontsize=10)
ax.set_title("(a) 传播精度：Kendall τ（越大越优）", fontsize=10.5)
ax.set_ylim(0, float(ab["tau"].max()) * 1.24)
ax.grid(alpha=0.3, axis="y")
ax.axhline(float(ab["tau"].iloc[0]), color="#7f8c8d", ls=":", lw=1)
ax.text(-0.46, float(ab["tau"].iloc[0]) + 0.008, "T 基线", fontsize=8.2,
        color="#606060", ha="left", va="bottom")

# ---------------- (b) 移除 AUC ----------------
ax = axes[1]
cols = [C_HL if "验证驱动" in c else C_AUC for c in ab["config"]]
ax.bar(x, ab["auc"].values, 0.58, color=cols, edgecolor="white")
for xi, v in zip(x, ab["auc"].values):
    ax.text(xi, v + 0.0002, "%.4f" % v, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(ab["xlab"], fontsize=8.6)
ax.set_ylabel("移除效率衰减 AUC", fontsize=10)
ax.set_title("(b) 移除鲁棒性：AUC（越小越优）", fontsize=10.5)
ax.set_ylim(float(ab["auc"].min()) * 0.94, float(ab["auc"].max()) * 1.10)
ax.grid(alpha=0.3, axis="y")

fig.suptitle("消融实验：维度组合与三维权重策略的贡献（真实网络，SIR σ 口径）", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
outp = os.path.join(FIG, "fig5_ablation_real.png")
fig.savefig(outp, dpi=200)
plt.close(fig)

print("已写出 %s" % outp)
print("读数（运行期从 ablation_sir.csv 派生）：")
for _, r in ab.iterrows():
    print("   %-34s τ=%.4f  AUC=%.4f  第 %d 名" % (r["config"], r["tau"], r["auc"], r["rank"]))
print("τ 提升（TFD-验证驱动 vs TF）= %+.4f" % (ab["tau"].iloc[3] - ab["tau"].iloc[1]))
print("AUC 降幅（TFD-验证驱动 vs CRITIC-auto）= %+.4f" % (ab["auc"].iloc[3] - ab["auc"].iloc[2]))
