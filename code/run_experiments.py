# -*- coding: utf-8 -*-
"""实验主程序: 排名对比 / Kendall 相关 / SI 传播 / 节点移除 / 消融 / 灵敏度"""
import numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures", f"{BASE}/results"
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
rng = np.random.default_rng(7)

ap, eds = load_data()
graphs = build_layers(ap, eds)
couple = coupling_weight(ap)
omega = layer_weights(graphs)
G_agg = aggregate(graphs)
print("层权重 omega =", {k: round(v,3) for k,v in omega.items()})
print("聚合网络:", len(G_agg), "节点", G_agg.number_of_edges(), "边")

# ---------------- 指标计算 ----------------
topo, supra = topo_indicators(graphs, couple, omega, eta=0.3)
F = func_indicators(ap, graphs)
dyn = dynamic_indicators(G_agg)
score_ours, detail = proposed_score(topo, F, dyn)
base_scores = baselines(G_agg)

all_methods = ["OURS"] + list(base_scores.keys())
scores = {"OURS": score_ours.to_dict()}
scores.update(base_scores)
rank_df = pd.DataFrame({m: pd.Series(s).rank(ascending=False) for m, s in scores.items()})
val_df = pd.DataFrame(scores)
names = ap["name"].to_dict()
out = rank_df.copy(); out.insert(0, "机场", [f"{c}({names.get(c,c)})" for c in out.index])
out.sort_values("OURS").to_csv(f"{RES}/rankings.csv", encoding="utf-8-sig")
val_df.to_csv(f"{RES}/scores.csv", encoding="utf-8-sig")
print("\n本文方法 Top-10:", [f"{c}({names[c]})" for c in score_ours.nlargest(10).index])

# ---------------- 图1: 三层网络可视化 ----------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
titles = ["(a) 国内客运层", "(b) 国际客运层", "(c) 货运层"]
pos = {c: (ap.lon[c], ap.lat[c]) for c in ap.index}
for ax, l, t in zip(axes, LAYERS, titles):
    g = graphs[l]
    for u, v, d in g.edges(data=True):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#8fb8d8",
                lw=0.4+2.5*d["flow_w"], alpha=0.45, zorder=1)
    degs = dict(g.degree(weight="flow_w"))
    ax.scatter([pos[n][0] for n in g], [pos[n][1] for n in g],
               s=[20+900*degs[n]/max(degs.values()) for n in g],
               c="#c0392b", alpha=0.75, zorder=2, edgecolors="white", linewidths=0.5)
    for n in g:
        if degs[n] > np.percentile(list(degs.values()), 80):
            ax.annotate(names.get(n, n), pos[n], fontsize=7, zorder=3)
    ax.set_title(t, fontsize=12); ax.set_xlabel("经度"); ax.set_ylabel("纬度")
    ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_layers.png", dpi=200); plt.close()

# ---------------- 图2: Kendall 相关热图 ----------------
M = len(all_methods)
K = np.ones((M, M))
for a in range(M):
    for b in range(M):
        K[a, b] = kendalltau(rank_df[all_methods[a]], rank_df[all_methods[b]]).statistic
fig, ax = plt.subplots(figsize=(7.6, 6.2))
im = ax.imshow(K, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(M)); ax.set_yticks(range(M))
labels = ["本文方法" if m == "OURS" else m for m in all_methods]
ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
for a in range(M):
    for b in range(M):
        ax.text(b, a, f"{K[a,b]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="Kendall τ"); ax.set_title("各方法节点排序的 Kendall 相关系数")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_kendall.png", dpi=200); plt.close()
np.save(f"{RES}/kendall.npy", K)

# ---------------- 图3: SI 传播实验 ----------------
def si_single(Gsup, seed, beta, T=25):
    """单种子一次 SI 模拟, 返回感染比例曲线"""
    nodes_n = len(Gsup)
    inf = {seed}
    curve = np.zeros(T)
    for t in range(T):
        new = set()
        for u in list(inf):
            for v in Gsup.neighbors(u):
                if v not in inf and rng.random() < beta:
                    new.add(v)
        inf |= new
        curve[t] = len(inf)/nodes_n
    return curve

def si_method_curve(Gsup, airports, beta, runs=60, T=25):
    """Top-k 机场逐一作为单种子, 多次模拟取平均 (文献标准做法)"""
    acc = np.zeros(T); cnt = 0
    for c in airports:
        layers = [l for l in LAYERS if (c, l) in Gsup]
        for _ in range(runs):
            seed = (c, layers[rng.integers(len(layers))])
            acc += si_single(Gsup, seed, beta, T); cnt += 1
    return acc/max(cnt, 1)

beta = 0.008   # 预实验标定: 各方法曲线可区分且不饱和
fig, ax = plt.subplots(figsize=(8.4, 5.2))
colors = {"OURS": "#c0392b"}
si_final = {}
for m in all_methods:
    top10 = rank_df[m].nsmallest(10).index.tolist()
    cu = si_method_curve(supra, top10, beta, runs=100)
    si_final[m] = cu[-1]
    ax.plot(range(1, 26), cu, label=("本文方法" if m == "OURS" else m),
            lw=2.4 if m == "OURS" else 1.1,
            color=colors.get(m, None), alpha=1.0 if m == "OURS" else 0.75)
ax.set_xlabel("传播时间步 t"); ax.set_ylabel("感染节点比例")
ax.set_title(f"SI 传播实验 (Top-10 节点逐一单种子, β={beta:.3f})")
ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_si.png", dpi=200); plt.close()
pd.Series(si_final).sort_values(ascending=False).to_csv(f"{RES}/si_final.csv", encoding="utf-8-sig")
print("SI 最终覆盖率:", {k: round(v,3) for k,v in sorted(si_final.items(), key=lambda x:-x[1])})

# ---------------- 图3b: 排序精度 (Kendall τ vs 真实传播能力) ----------------
print("计算各节点真实传播能力 σ (单种子 SI 平均覆盖率)...")
sigma = {}
for c in G_agg.nodes:
    layers = [l for l in LAYERS if (c, l) in supra]
    acc = 0.0; runs = 120
    for _ in range(runs):
        seed = (c, layers[rng.integers(len(layers))])
        acc += si_single(supra, seed, beta)[-1]
    sigma[c] = acc/runs
sig_rank = pd.Series(sigma).rank(ascending=False).reindex(rank_df.index)  # 按索引对齐!
tau_sig = {m: kendalltau(rank_df[m], sig_rank).statistic for m in all_methods}
pd.Series(tau_sig).sort_values(ascending=False).to_csv(f"{RES}/tau_vs_sigma.csv", encoding="utf-8-sig")
print("各方法排序与真实传播能力的 Kendall τ:", {k: round(v,3) for k,v in sorted(tau_sig.items(), key=lambda x:-x[1])})

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
order_m = sorted(all_methods, key=lambda m: -tau_sig[m])
axes[0].bar(range(len(order_m)), [tau_sig[m] for m in order_m],
            color=["#c0392b" if m == "OURS" else "#2c5f8a" for m in order_m])
axes[0].set_xticks(range(len(order_m)))
axes[0].set_xticklabels(["本文方法" if m == "OURS" else m for m in order_m], rotation=45, ha="right")
axes[0].set_ylabel("Kendall τ"); axes[0].set_title("(a) 各方法排序与真实传播能力的相关性")
axes[0].grid(alpha=0.3, axis="y")
axes[1].scatter([sig_rank[c] for c in G_agg.nodes],
                [rank_df["OURS"][c] for c in G_agg.nodes], c="#c0392b", alpha=0.7)
axes[1].plot([1, 60], [1, 60], "k--", lw=1, alpha=0.5)
axes[1].set_xlabel("真实传播能力排名 (SI 模拟)"); axes[1].set_ylabel("本文方法排名")
axes[1].set_title(f"(b) 本文方法 vs 真实传播能力 (τ={tau_sig['OURS']:.3f})")
axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3b_tau_sigma.png", dpi=200); plt.close()

# ---------------- 图4: 节点移除鲁棒性 ----------------
def removal_curve(G, order, frac=0.35):
    n = len(G); k = max(2, int(n*frac))
    eff0 = nx.global_efficiency(G); H = G.copy()
    xs, lcc, eff = [0], [1.0], [1.0]
    for i, node in enumerate(order[:k], 1):
        if node in H: H.remove_node(node)
        if len(H) == 0: lcc.append(0); eff.append(0)
        else:
            giant = max(nx.connected_components(H), key=len)
            lcc.append(len(giant)/n)
            eff.append(nx.global_efficiency(H)/eff0)
        xs.append(i/n)
    return xs, lcc, eff

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for m in all_methods:
    order = rank_df[m].sort_values().index.tolist()
    xs, lcc, eff = removal_curve(G_agg, order)
    lb = "本文方法" if m == "OURS" else m
    axes[0].plot(xs, lcc, lw=2.4 if m == "OURS" else 1.0, label=lb,
                 color="#c0392b" if m == "OURS" else None, alpha=1 if m == "OURS" else 0.75)
    axes[1].plot(xs, eff, lw=2.4 if m == "OURS" else 1.0, label=lb,
                 color="#c0392b" if m == "OURS" else None, alpha=1 if m == "OURS" else 0.75)
axes[0].set_title("(a) 最大连通子图规模"); axes[1].set_title("(b) 全局效率衰减")
for a in axes:
    a.set_xlabel("移除节点比例"); a.grid(alpha=0.3); a.legend(fontsize=8, ncol=2)
axes[0].set_ylabel("LCC / N"); axes[1].set_ylabel("E / E0")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_removal.png", dpi=200); plt.close()

# AUC 指标: 效率衰减越快(曲线下方面积越小)方法越优
auc = {}
for m in all_methods:
    order = rank_df[m].sort_values().index.tolist()
    xs, _, eff = removal_curve(G_agg, order)
    auc[m] = np.trapezoid(eff, xs)
pd.Series(auc).sort_values().to_csv(f"{RES}/removal_auc.csv", encoding="utf-8-sig")
print("移除实验效率 AUC (越小越优):", {k: round(v,3) for k,v in sorted(auc.items(), key=lambda x:x[1])})

# ---------------- 图5: 消融实验 ----------------
def ablation(mask):
    idx = F.index
    T = pd.DataFrame({k: pd.Series(v) for k, v in topo.items()}).reindex(idx).fillna(0)
    D = pd.DataFrame({k: pd.Series(v) for k, v in dyn.items()}).reindex(idx).fillna(0)
    Fv = F.reindex(idx).fillna(0)
    cols = []
    if "T" in mask: cols.append(T.values @ critic_weights(T.values))
    if "F" in mask: cols.append(Fv.values @ critic_weights(Fv.values))
    if "D" in mask: cols.append(D.values @ critic_weights(D.values))
    Mm = np.column_stack(cols)
    if Mm.shape[1] == 1:
        sc = Mm[:, 0]
    else:
        sc = topsis(Mm, critic_weights(Mm))
    return pd.Series(sc, index=idx)

abl = {"T": "仅拓扑维度", "TF": "拓扑+功能", "TFD": "拓扑+功能+动态(完整)"}
abl_tau = {}
abl_auc = {}
for mask, lb in abl.items():
    sc = ablation(mask)
    abl_tau[lb] = kendalltau(sc.rank(ascending=False).reindex(sig_rank.index), sig_rank).statistic
    order = sc.sort_values(ascending=False).index.tolist()
    xs, _, eff = removal_curve(G_agg, order)
    abl_auc[lb] = np.trapezoid(eff, xs)
fig, ax = plt.subplots(figsize=(8.6, 4.8))
x = np.arange(len(abl)); w = 0.38
ax.bar(x - w/2, [abl_tau[v] for v in abl.values()], w, label="与真实传播能力 Kendall τ (越大越优)", color="#2c5f8a")
ax.bar(x + w/2, [1 - abl_auc[v] for v in abl.values()], w, label="移除实验 1-AUC (越大越优)", color="#c0392b")
ax.set_xticks(x); ax.set_xticklabels(list(abl.values()))
ax.set_ylabel("指标值"); ax.set_title("消融实验: 维度组合的双重验证")
ax.legend(); ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_ablation.png", dpi=200); plt.close()
print("消融 Kendall τ:", {k: round(v,3) for k,v in abl_tau.items()})
print("消融移除 AUC (越小越优):", {k: round(v,3) for k,v in abl_auc.items()})

# ---------------- 图6: 灵敏度分析 ----------------
etas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
taus_eta = []
base_rank = score_ours.rank(ascending=False)
for e in etas:
    tp, _ = topo_indicators(graphs, couple, omega, eta=e)
    sc, _ = proposed_score(tp, F, dyn)
    taus_eta.append(kendalltau(base_rank, sc.rank(ascending=False)).statistic)
# CRITIC 权重扰动
pert = []
for _ in range(100):
    w3 = detail["w3"] * rng.uniform(0.8, 1.2, 3); w3 /= w3.sum()
    Mm = np.column_stack([detail["t"], detail["f"], detail["d"]])
    sc = pd.Series(topsis(Mm, w3), index=score_ours.index)
    pert.append(kendalltau(base_rank, sc.rank(ascending=False)).statistic)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].plot(etas, taus_eta, "o-", color="#c0392b")
axes[0].set_xlabel("层间耦合融合系数 η"); axes[0].set_ylabel("与基准排序的 Kendall τ")
axes[0].set_title("(a) 耦合系数灵敏度"); axes[0].grid(alpha=0.3); axes[0].set_ylim(0.8, 1.01)
axes[1].hist(pert, bins=20, color="#2c5f8a", alpha=0.8)
axes[1].axvline(np.mean(pert), color="#c0392b", ls="--", label=f"均值={np.mean(pert):.3f}")
axes[1].set_xlabel("与基准排序的 Kendall τ"); axes[1].set_ylabel("频次")
axes[1].set_title("(b) CRITIC 权重 ±20% 扰动 (100 次)"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_sensitivity.png", dpi=200); plt.close()
print("eta 灵敏度 tau:", [round(t,3) for t in taus_eta], " 权重扰动 tau 均值:", round(np.mean(pert),3))

# 网络统计表
stats = []
for l, g in graphs.items():
    stats.append(dict(层=l, 节点=len(g), 边=g.number_of_edges(),
                      平均度=round(2*g.number_of_edges()/len(g), 2),
                      密度=round(nx.density(g), 3),
                      平均聚类=round(nx.average_clustering(g), 3)))
pd.DataFrame(stats).to_csv(f"{RES}/layer_stats.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(stats).to_string(index=False))
print("ALL DONE")
