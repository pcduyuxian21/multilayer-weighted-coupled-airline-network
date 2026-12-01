# -*- coding: utf-8 -*-
"""
当前传播口径（行归一化）边感染概率 β_ij 的统计分布
==================================================
口径：
  层内航段 β_ij = β0·w_ij / Σ_k w_ik（分母仅层内出边权，β0 = 1.0）
  层间共址边 β_ij = β0·w_ij（不参与归一化）
对照：旧口径 β_ij = β0·w_ij / w_max（全超图最大边权）

产出（results_rownorm/）：
  edge_prob_quantiles_rownorm.csv   各口径 / 各类边的分位数与非均衡度统计
  edge_prob_nodes_rownorm.csv       节点级传播力画像（Σβ、β_max、出度）
  figures/figRN7_edge_prob_dist.png 边概率分布（2×3）
  figures/figRN8_node_prob_profile.png 节点传播力分布与洛伦兹曲线（1×3）

运行：D:/Python/Python310/python.exe code/analyze_edge_prob_dist.py
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          build_supra_real, supra_edges)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(BASE, "_历史归档", "results_rownorm")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BETA0 = 1.0
C_INTRA = "#0f6fbe"
C_INTER = "#e08a1e"
C_OLD = "#9aa5b1"

# ------------------------------------------------------------------ 1. 建网与概率
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
supra = build_supra_real(graphs, couple)
nodes, idx, U, V, W = supra_edges(supra)
N = len(nodes)
code_of = np.array([n[0] for n in nodes])
cn_mask = np.isin(code_of, china_nodes)
lyr = np.array([n[1] for n in nodes])
is_intra = lyr[U] == lyr[V]

# 新口径
d_out = np.zeros(N, dtype=float)
np.add.at(d_out, U[is_intra], W[is_intra])
d_out = np.maximum(d_out, 1e-12)
P_new = np.zeros_like(W)
good = is_intra & (d_out[U] > 1e-11)
P_new[good] = BETA0 * W[good] / d_out[U[good]]
P_new[~is_intra] = np.minimum(BETA0 * W[~is_intra], 1.0)
P_new = np.clip(P_new, 0.0, 1.0)

# 旧口径
w_max = float(W.max())
P_old = np.minimum(BETA0 * W / w_max, 1.0)

print(f"超图 {N} 节点；有向边 {len(U)}（层内 {int(is_intra.sum())}，层间 {int((~is_intra).sum())}）")
print(f"w_max = {w_max:.6g}")

# ------------------------------------------------------------------ 2. 分位统计
def qstats(x, name, scope):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    s = np.sort(x)
    n = len(s)
    q = lambda p: float(np.quantile(s, p))
    # 非均衡度：Gini（对 0 值稳健）
    if s.sum() > 0:
        gini = float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * s.sum()))
    else:
        gini = float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log10(s[s > 0])
    return {
        "口径": name, "边类": scope, "边数": n,
        "均值": x.mean(), "标准差": x.std(), "变异系数": x.std() / max(abs(x.mean()), 1e-12),
        "最小值": q(0), "P1": q(.01), "P5": q(.05), "P25": q(.25), "中位数": q(.50),
        "P75": q(.75), "P95": q(.95), "P99": q(.99), "最大值": q(1),
        "IQR": q(.75) - q(.25), "Gini": gini,
        "log10均值": float(lg.mean()) if lg.size else np.nan,
        "log10标准差(dB)": float(lg.std()) if lg.size else np.nan,
    }

rows = [
    qstats(P_new[is_intra], "新口径(行归一)", "层内航段"),
    qstats(P_new[~is_intra], "新口径(行归一)", "层间共址"),
    qstats(P_old[is_intra], "旧口径(w/w_max)", "层内航段"),
    qstats(P_old[~is_intra], "旧口径(w/w_max)", "层间共址"),
]
qt = pd.DataFrame(rows)
qt.to_csv(os.path.join(ROOT, "edge_prob_quantiles_rownorm.csv"), index=False,
          encoding="utf-8-sig", float_format="%.6g")

pd.set_option("display.width", 250)
print("\n分位统计：")
print(qt[["口径", "边类", "边数", "均值", "中位数", "P95", "最大值", "IQR", "Gini",
          "log10标准差(dB)"]].round(5).to_string(index=False))

# ------------------------------------------------------------------ 3. 节点级画像
sum_intra = np.zeros(N); np.add.at(sum_intra, U[is_intra], P_new[is_intra])
sum_inter = np.zeros(N); np.add.at(sum_inter, U[~is_intra], P_new[~is_intra])
deg_in = np.zeros(N); np.add.at(deg_in, U[is_intra], 1.0)
deg_in_old = np.zeros(N); np.add.at(deg_in_old, U[is_intra], 1.0)
bmax = np.zeros(N)
for j in np.where(is_intra)[0]:
    if P_new[j] > bmax[U[j]]:
        bmax[U[j]] = P_new[j]
wsum = np.zeros(N); np.add.at(wsum, U, W)          # 节点关联边权之和（负载）
wmax_out = np.zeros(N)
for j in range(len(U)):
    if W[j] > wmax_out[U[j]]:
        wmax_out[U[j]] = W[j]

node_df = pd.DataFrame({
    "node_layer": [f"{a}|{b}" for a, b in nodes],
    "airport": code_of,
    "is_china": cn_mask.astype(int),
    "intra_out_degree": deg_in,
    "sum_beta_intra": sum_intra,
    "sum_beta_inter": sum_inter,
    "sum_beta_total": sum_intra + sum_inter,
    "beta_max_intra": bmax,
    "load_w": wsum,
    "w_max_out": wmax_out,
})
node_df.to_csv(os.path.join(ROOT, "edge_prob_nodes_rownorm.csv"), index=False, encoding="utf-8-sig")

act = node_df[(node_df.sum_beta_intra > 0) | (node_df.sum_beta_inter > 0)]
print(f"\n节点传播力：层内 Σβ 均值 {act.sum_beta_intra[act.sum_beta_intra>0].mean():.6f}"
      f"（应恒为 1.0）；总 Σβ 均值 {act.sum_beta_total.mean():.4f}，"
      f"最大 {act.sum_beta_total.max():.4f}，极差 {act.sum_beta_total.max()/max(act.sum_beta_total[act.sum_beta_total>0].min(),1e-12):.1f} 倍")

# ------------------------------------------------------------------ 4. 图 RN7
fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.4))

# (a) 层内边 β 直方图（log10 x）
ax = axes[0, 0]
bins = np.logspace(np.log10(max(P_new[is_intra].min(), 1e-6)), 0, 60)
ax.hist(P_new[is_intra], bins=bins, color=C_INTRA, alpha=0.85)
ax.set_xscale("log")
ax.set_xlabel("层内航段感染概率 β_ij （log 轴）")
ax.set_ylabel("有向边数")
ax.set_title(f"(a) 层内航段 β 分布（{int(is_intra.sum())} 条）")
ax.grid(alpha=0.3)

# (b) 层间边 β 直方图
ax = axes[0, 1]
pi = P_new[~is_intra]
ax.hist(pi, bins=50, color=C_INTER, alpha=0.85)
ax.set_xlabel("层间共址边感染概率 β_ij = w_ij")
ax.set_ylabel("有向边数")
ax.set_title(f"(b) 层间共址边 β 分布（{int((~is_intra).sum())} 条）")
ax.grid(alpha=0.3)

# (c) CDF 对比（log x）
ax = axes[0, 2]
for arr, lab, col in [(P_new[is_intra], "新口径·层内", C_INTRA),
                      (P_new[~is_intra], "新口径·层间", C_INTER),
                      (P_old[is_intra], "旧口径·层内", C_OLD)]:
    a = np.sort(arr[np.isfinite(arr)])
    ax.plot(a, np.arange(1, len(a) + 1) / len(a), lw=2.0, color=col, label=lab)
ax.set_xscale("log")
ax.set_xlabel("β_ij （log 轴）")
ax.set_ylabel("累积占比 F(β)")
ax.set_title("(c) β 累积分布对比")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

# (d) 节点层内总传播力 Σβ（验证行归一）
ax = axes[1, 0]
si_ = sum_intra[deg_in > 0]
ax.hist(si_, bins=60, color=C_INTRA, alpha=0.85)
ax.axvline(1.0, color="#c0392b", ls="--", lw=1.6, label="理论值 Σβ = 1")
ax.set_xlabel("节点层内总传播力 Σ_j β_ij")
ax.set_ylabel("节点数")
ax.set_title(f"(d) 层内总传播力恒为 1（有效节点 {len(si_)} 个）")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

# (e) 节点最大单边概率 β_max vs 层内出度
ax = axes[1, 1]
m = deg_in > 0
ax.scatter(deg_in[m], bmax[m], s=9, alpha=0.45, color=C_INTRA)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("层内出度 d_out（log 轴）")
ax.set_ylabel("最大单边概率 β_max（log 轴）")
ax.set_title("(e) 出度越大，单条边分摊到的份额越小")
ax.grid(alpha=0.3)
# 参考线 β = 1/d
xs = np.array([1, 300]); ax.plot(xs, 1.0 / xs, color="#c0392b", ls="--", lw=1.2, label="β = 1/d_out（均匀份额）")
ax.legend(fontsize=8.5)

# (f) 节点层间 + 总传播力
ax = axes[1, 2]
ax.hist(sum_inter[sum_inter > 0], bins=50, color=C_INTER, alpha=0.75, label="层间 Σβ = Σw")
ax.hist(node_df.sum_beta_total[node_df.sum_beta_total > 0], bins=50,
        color="#7b4fa0", alpha=0.55, label="总 Σβ = 层内 + 层间")
ax.set_xlabel("节点出传播力之和 Σ_j β_ij")
ax.set_ylabel("节点数")
ax.set_title("(f) 层间与总传播力分布（总传播力极差 14.5 倍）")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

fig.suptitle("行归一化传播口径下感染概率 β_ij 的统计分布（β0 = 1.0，821 节点 / 13578 有向边）",
             fontsize=12.5, y=0.995)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "figRN7_edge_prob_dist.png"), dpi=200, bbox_inches="tight")
plt.close()
print("已保存 figRN7_edge_prob_dist.png")

# ------------------------------------------------------------------ 5. 图 RN8
fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

# (a) 传播力在节点间的集中度：洛伦兹曲线
ax = axes[0]
for v, lab, col in [(sum_intra, "层内 Σβ（每节点恒为 1）", C_INTRA),
                    (sum_inter, "层间 Σβ", C_INTER),
                    (sum_intra + sum_inter, "总 Σβ", "#7b4fa0")]:
    s = np.sort(v[v > 0])
    cum = np.cumsum(s) / s.sum()
    x = np.arange(1, len(s) + 1) / len(s)
    g = (2 * np.arange(1, len(s) + 1) - len(s) - 1).dot(s) / (len(s) * s.sum())
    ax.plot(x, cum, lw=2.0, color=col, label=f"{lab}（Gini {g:.3f}）")
ax.plot([0, 1], [0, 1], color="#666", ls="--", lw=1.0, label="完全均等")
ax.set_xlabel("节点累积占比（按传播力升序）")
ax.set_ylabel("传播力累积占比")
ax.set_title("(a) 传播力集中度（洛伦兹曲线）")
ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper left")

# (b) 新旧口径下节点总传播力对照
ax = axes[1]
old_tot = np.zeros(N)
np.add.at(old_tot, U, P_old)
m2 = (old_tot > 0) & (node_df.sum_beta_total > 0)
ax.scatter(old_tot[m2], node_df.sum_beta_total[m2], s=10, alpha=0.45, color=C_INTRA)
lim = [max(min(old_tot[m2].min(), node_df.sum_beta_total[m2].min()), 1e-6),
       max(old_tot[m2].max(), node_df.sum_beta_total[m2].max()) * 1.15]
ax.plot(lim, lim, color="#c0392b", ls="--", lw=1.2, label="等值线 y = x")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("旧口径节点总传播力 Σβ （log）")
ax.set_ylabel("新口径节点总传播力 Σβ （log）")
ax.set_title("(b) 口径改动前后节点总传播力对照")
ax.grid(alpha=0.3); ax.legend(fontsize=9)

# (c) 归一化前后节点传播力的分散度（箱线）
ax = axes[2]
data = [np.log10(old_tot[m2]), np.log10(node_df.sum_beta_total[m2])]
bp = ax.boxplot(data, patch_artist=True, widths=0.5)
ax.set_xticks([1, 2]); ax.set_xticklabels(["旧口径\nw/w_max", "新口径\n行归一"])
for patch, col in zip(bp["boxes"], [C_OLD, C_INTRA]):
    patch.set_facecolor(col); patch.set_alpha(0.8)
for med in bp["medians"]:
    med.set_color("#c0392b"); med.set_linewidth(2)
ax.set_ylabel("节点总传播力 log10(Σβ)")
ax.set_title("(c) 分散度：极差 2–3 个数量级 → 14.5 倍")
ax.grid(alpha=0.3, axis="y")
ax.text(0.5, 0.04,
        f"旧口径 IQR(log10) = {np.percentile(np.log10(old_tot[m2]),75)-np.percentile(np.log10(old_tot[m2]),25):.3f}\n"
        f"新口径 IQR(log10) = {np.percentile(np.log10(node_df.sum_beta_total[m2]),75)-np.percentile(np.log10(node_df.sum_beta_total[m2]),25):.3f}",
        transform=ax.transAxes, ha="center", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c8cdd2", alpha=0.92))

fig.suptitle("节点出传播力的集中度与口径改动效应", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "figRN8_node_prob_profile.png"), dpi=200, bbox_inches="tight")
plt.close()
print("已保存 figRN8_node_prob_profile.png")
print("DONE. 产出目录：" + ROOT)
