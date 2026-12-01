# -*- coding: utf-8 -*-
"""
补充对比实验 B —— 严格按 topsis.pdf 图 9 形式出图
=====================================================================
原文 Fig.9 形式（已从 PDF 第 11 页核实）：
    2 x 2 面板；横轴 = Rank（1..网络规模，铺满整个排序长度）；
    纵轴 = <F(t)> 平均感染节点数（t=10）；
    每个对比方法各一条曲线 + 右上角带框图例；子图题注置于坐标轴下方。

关键修正（相对此前 figF9_topk_*.png）：
    ★ 横轴覆盖 1..n（全排序长度），而不是只画 K<=30。
      原文曲线之所以"有形状"，正是因为横轴铺满整个 Rank；
      β=0.10 时前 30 名全部饱和，只看 K<=30 会把曲线压成一条直线。

口径（与上一轮 uniform 实验、Fig.9 实验完全一致，不改任何参数）：
    F_m(K) = (1/K) * sum_{i in topK_m} F_i(t=10)
    F_i(t) = 以节点 i 为唯一初始源的 SIR 累计感染节点数（含已恢复），
             对 runs 次实现取平均。
    β 逐边常数 = 0.10（用户指定）；γ 负载异质 γ0=0.1/λ=0.5；T=25。

只读既有曲线数据（curves_beta*.csv），不做新仿真；不改论文与任何既有结果目录。
产出到 results_fig3_fig9/figures/。

运行：D:/Python/Python310/python.exe code/plot_fig9_paperstyle.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "data", "results_fig3_fig9")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

C_OURS = "#C0392B"
PAL = ["#2E86AB", "#27AE60", "#8E44AD", "#E67E22", "#16A085", "#7F8C8D",
       "#2980B9", "#D35400", "#9B59B6", "#1ABC9C", "#34495E", "#95A5A6"]

T_EVAL = 10
LOG = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ================================================================ 载入
with open(os.path.join(OUT, "meta_fig9.json"), "r", encoding="utf-8") as f:
    M9 = json.load(f)
METHODS = M9["methods"]
CONF = [tuple(c) for c in M9["configs"]]
N = M9["n_supra"]
SCOPE_N = M9["scopes"]

scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
ap = pd.read_csv(os.path.join(RES, "rankings_real_unified.csv"), index_col=0)
name_of = (ap["机场"].to_dict() if "机场" in ap.columns else {})

CMAP, _i = {}, 0
for m in METHODS:
    if m == "OURS":
        CMAP[m] = C_OURS
    else:
        CMAP[m] = PAL[_i % len(PAL)]; _i += 1


def lbl(m):
    return "本文方法" if m == "OURS" else m


# 切面成员：只需机场表（is_china / in_int / in_cargo），无需重建超图
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import load_real_data

_ap, _ = load_real_data()
china_nodes = _ap[_ap.is_china == 1].index.tolist()
_sub = _ap.loc[china_nodes]
SCOPE_NODES = {
    "ALL267":  china_nodes,
    "CN_INT":  _sub.index[_sub.in_int == 1].tolist(),
    "CN_CARGO": _sub.index[_sub.in_cargo == 1].tolist(),
}


def curve_for(scope_nodes, m, F10):
    """F_m(K)，K = 1..n。返回 (K数组, 均值数组, 逐节点值)"""
    v = scores.loc[scope_nodes, m].values.astype(float)
    ok = np.isfinite(v)
    nd = [c for c, o in zip(scope_nodes, ok) if o]
    v = v[ok]
    f = np.asarray([F10[c] for c in nd], float)
    order = np.argsort(-v, kind="mergesort")
    fs = f[order]
    K = np.arange(1, len(fs) + 1)
    return K, np.cumsum(fs) / K, fs


print("切面节点数：", SCOPE_N)
for sc in SCOPE_N:
    assert len(SCOPE_NODES[sc]) == SCOPE_N[sc], \
        f"切面 {sc} 成员数 {len(SCOPE_NODES[sc])} != meta {SCOPE_N[sc]}"
P("切面成员校验通过：", {k: len(v) for k, v in SCOPE_NODES.items()})

LB9 = {"ALL267": "中国机场全样本", "CN_INT": "国际客运层中国机场",
       "CN_CARGO": "货运层中国机场"}
SCOPE9 = ["ALL267", "CN_INT", "CN_CARGO"]


def load_F(beta):
    cf = os.path.join(OUT, f"curves_beta{beta:.2f}.csv")
    cdf = pd.read_csv(cf, index_col=0)
    cdf.columns = [f"t{t}" for t in range(cdf.shape[1])]
    return {c: float(v) * N for c, v in cdf[f"t{T_EVAL}"].items()}


# ================================================================ 图 PS-2x2
beta0, runs0 = CONF[0]
F10 = load_F(beta0)

fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6))
ends = {}
for ax, sc in zip(axes.ravel()[:3], SCOPE9):
    nd = SCOPE_NODES[sc]
    cur = {}
    for m in METHODS:
        K, Fk, _ = curve_for(nd, m, F10)
        ax.plot(K, Fk, "-", color=CMAP[m], lw=2.9 if m == "OURS" else 1.25,
                alpha=1.0 if m == "OURS" else 0.85, label=lbl(m),
                zorder=10 if m == "OURS" else 1)
        cur[m] = Fk
        ends[(sc, m)] = float(Fk[-1])
    our_seq = cur["OURS"]

    def rk_at(kk):
        return int(pd.Series({m: cur[m][min(kk, len(cur[m])) - 1] for m in METHODS})
                   .rank(ascending=False)["OURS"])

    kt = kendalltau(np.arange(1, len(our_seq) + 1), our_seq).statistic
    ax.set_xlabel("Rank（按各方法排序的名次；横轴铺满该切面全部机场）", fontsize=10)
    ax.set_ylabel("平均感染节点数 <F(t)>", fontsize=10)
    ax.grid(alpha=0.28)
    ax.set_xlim(1, len(nd))
    ax.legend(ncol=2, fontsize=7.2, loc="upper right", framealpha=0.93,
              borderpad=0.4, labelspacing=0.32, columnspacing=0.9)
    ax.set_title(f"({chr(97 + SCOPE9.index(sc))}) {LB9[sc]}（n = {len(nd)}）\n"
                 f"本文方法位次：K=10 第 {rk_at(10)}/{len(METHODS)}，"
                 f"K=30 第 {rk_at(30)}/{len(METHODS)}；"
                 f"全 rank 单调性 tau = {kt:.3f}",
                 fontsize=10.2)

# (d) 三层切面对照：每个切面只画本文方法与该切面最优基线
#     ★ 最优基线按 K=30 处的取值判定（K = n 时所有方法必然相等，不可用）
ax = axes.ravel()[3]
SCOL = {"ALL267": "#C0392B", "CN_INT": "#2E86AB", "CN_CARGO": "#27AE60"}
K_REF = 30
lines_d = []
for sc in SCOPE9:
    nd = SCOPE_NODES[sc]
    v30 = {}
    for m in METHODS:
        _, Fk, _ = curve_for(nd, m, F10)
        v30[m] = float(Fk[min(K_REF, len(Fk)) - 1])
    best = pd.Series(v30).drop("OURS").idxmax()
    short = LB9[sc].replace("中国机场", "")
    for m, ls, lwid, tag in [("OURS", "-", 3.0, "本文方法"),
                             (best, "--", 1.7, best)]:
        K, Fk, _ = curve_for(nd, m, F10)
        ax.plot(K, Fk, ls, color=SCOL[sc], lw=lwid, alpha=0.95,
                label=f"{tag} － {short}")
    lines_d.append((sc, best, round(v30["OURS"], 1), round(v30[best], 1)))
ax.set_xlabel("Rank", fontsize=10)
ax.set_ylabel("平均感染节点数 <F(t)>", fontsize=10)
ax.grid(alpha=0.28)
ax.set_xlim(1, max(SCOPE_N[sc] for sc in SCOPE9))
ax.legend(ncol=2, fontsize=7.6, loc="upper right", framealpha=0.93)
ax.set_title("(d) 三个切面对照：实线 = 本文方法，虚线 = 该切面最优基线",
             fontsize=10.5)

fig.suptitle(f"图F9-PS  top-K 节点的平均感染规模（严格复刻 topsis.pdf 图 9 形式；"
             f"SIR 单模型，所有节点统一 β = {beta0:.2f}，t = {T_EVAL}，runs = {runs0}）\n"
             f"横轴铺满全部名次；曲线越靠上说明该方法的前 K 名平均传播规模越大；"
             f"曲线单调下降说明名次与真实传播影响力一致",
             fontsize=11.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.955])
p = os.path.join(FIG, "figF9PS_2x2.png")
fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
P("[ok] figF9PS_2x2.png")

# ================================================================ 图 PS-beta（2x2 四档 β）
fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6))
nd = SCOPE_NODES["ALL267"]
tab = []
for ax, (beta, runs) in zip(axes.ravel(), CONF):
    Fb = load_F(beta)
    ee = {}
    cur = {}
    for m in METHODS:
        K, Fk, _ = curve_for(nd, m, Fb)
        ax.plot(K, Fk, "-", color=CMAP[m], lw=2.9 if m == "OURS" else 1.25,
                alpha=1.0 if m == "OURS" else 0.85, label=lbl(m),
                zorder=10 if m == "OURS" else 1)
        cur[m] = Fk
        ee[m] = float(Fk[-1])
    seq = cur["OURS"]
    rk = int(pd.Series({m: cur[m][29] for m in METHODS}).rank(ascending=False)["OURS"])
    kt = kendalltau(np.arange(1, len(seq) + 1), seq).statistic
    nup = int((np.diff(seq) > 1e-9).sum())
    tab.append({"beta": beta, "runs": runs, "rank_end": rk, "kendall": kt, "n_up": nup,
                "F1": float(seq[0]), "F_end": float(seq[-1]),
                "mean_F": float(np.mean([Fb[c] for c in nd]))})
    ax.set_xlabel("Rank", fontsize=10)
    ax.set_ylabel("平均感染节点数 <F(t)>", fontsize=10)
    ax.grid(alpha=0.28)
    ax.set_xlim(1, len(nd))
    ax.legend(ncol=2, fontsize=7.2, loc="upper right", framealpha=0.93,
              borderpad=0.4, labelspacing=0.32, columnspacing=0.9)
    ax.set_title(f"({'abcd'[CONF.index((beta, runs))]})  β = {beta:.2f}（runs={runs}）\n"
                 f"本文方法位次 K=30 第 {rk}/{len(METHODS)}；"
                 f"全 rank 单调性 tau = {kt:.3f}（回升 {nup} 次）",
                 fontsize=10.2)
fig.suptitle("图F9-PS-B  top-K 平均感染规模随感染概率 β 的变化（中国机场全样本 267，"
             "t = 10；严格复刻 topsis.pdf 图 9 形式）\n"
             "β 越小疫情越未饱和，各方法近似重合；β = 0.10 时曲线明显分层",
             fontsize=11.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.955])
p2 = os.path.join(FIG, "figF9PS_2x2_by_beta.png")
fig.savefig(p2, dpi=200, bbox_inches="tight"); plt.close(fig)
P("[ok] figF9PS_2x2_by_beta.png")

# ================================================================ 文本摘要
P()
P("=" * 92)
P(f"β = {beta0:.2f}（runs={runs0}）  F(t={T_EVAL})  位次对照")
for sc in SCOPE9:
    nd = SCOPE_NODES[sc]
    v = {}
    for m in METHODS:
        _, Fk, _ = curve_for(nd, m, F10)
        v[m] = {"F1": float(Fk[0]),
                "F10": float(Fk[min(10, len(Fk)) - 1]),
                "F30": float(Fk[min(30, len(Fk)) - 1]),
                "Fend": float(Fk[-1])}
    t = pd.DataFrame(v).T
    P(f"\n  --- {sc} (n={SCOPE_N[sc]}) ---")
    for col in ["F1", "F10", "F30", "Fend"]:
        s = t[col].sort_values(ascending=False)
        rk = int(s.rank(ascending=False)["OURS"])
        P(f"    {col:5s}: OURS {s['OURS']:7.1f} 第 {rk:2d}/{len(METHODS)}   "
          f"最优 {s.index[0]} {s.iloc[0]:7.1f}；DC {s['DC']:7.1f}(#{int(s.rank(ascending=False)['DC']):2d})  "
          f"WKS {s['WKS']:7.1f}(#{int(s.rank(ascending=False)['WKS']):2d})")
P()
P("三层对照（K=30 处）：", lines_d)
P()
P("四档 β 单调性（中国机场全样本 267；rank_end 为 K=30 位次）")
P(pd.DataFrame(tab).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

with open(os.path.join(OUT, "fig9_paperstyle_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))
P("\nDONE")
