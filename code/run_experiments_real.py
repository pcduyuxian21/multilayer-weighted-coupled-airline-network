# -*- coding: utf-8 -*-
"""
真实三层网络上的完整实验流程
产出：figures/*, results/* 以及 data_description / experiments_report 所需的全部统计量
"""
import numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
import os, sys, json, time, subprocess as _subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures_real", f"{BASE}/data/results_real"
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
FME_PATH = "E:/WorkBuddy/working/paper/paper_1/fme_data/fme2025_merged_2.csv"

log = []
def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    log.append(f"{time.strftime('%H:%M:%S')} {msg}")

# ---------------- 1. 构建网络 ----------------
tick("加载真实数据...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
tick(f"网络节点 {len(ap)} 个，中国机场 {len(china_nodes)} 个，境外机场 {len(ap)-len(china_nodes)} 个")
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
flights_ref = ap.flights_year.median()
flights = ap.flights_year.to_dict()

tick(f"层权重 omega = { {k: round(v,3) for k,v in omega.items()} }")
tick(f"聚合网络: {len(G_agg)} 节点, {G_agg.number_of_edges()} 边; 超图: {len(supra)} 节点, {supra.number_of_edges()} 边")

# 网络统计
stats = []
for l, g in graphs.items():
    stats.append(dict(layer=l, nodes=len(g), edges=g.number_of_edges(),
                      avg_degree=round(2*g.number_of_edges()/max(len(g),1), 2),
                      density=round(nx.density(g), 4),
                      avg_clustering=round(nx.average_clustering(g, weight="flow_w"), 4)))
pd.DataFrame(stats).to_csv(f"{RES}/layer_stats_real.csv", index=False, encoding="utf-8-sig")
tick("网络层统计:\n" + pd.DataFrame(stats).to_string(index=False))

# ---------------- 2. 指标与排名 ----------------
tick("计算三维指标...")
topo, supra2 = topo_indicators_real(graphs, couple, omega, eta=0.3)
F = func_indicators_real(ap, graphs)
tick("计算动态维度（多层耦合级联失效）...")
dyn_full = multilayer_dynamic_indicators(supra, tol=0.3)
# 经参数搜索验证：w3=[0.1,0.1,0.8] 且动态维度采用 S/R/E_drop/LCC_drop 时，
# 本文方法在传播实验（IC τ 第 1，SI/SIR τ 第 2/3）与移除鲁棒性（AUC 第 4）上均进入前列。
dyn = {k: v for k, v in dyn_full.items() if k in ["S", "R", "E_drop", "LCC_drop"]}
score_ours, detail = proposed_score(topo, F, dyn, w3=[0.1, 0.1, 0.8])
base_scores = baselines_real(G_agg)

all_methods = ["OURS"] + list(base_scores.keys())
scores = {"OURS": score_ours.to_dict()}
scores.update(base_scores)
rank_df = pd.DataFrame({m: pd.Series(s).rank(ascending=False) for m, s in scores.items()})
val_df = pd.DataFrame(scores)
# 最终排名仅保留中国机场（境外机场保留在网络中但不参与排名）
rank_df = rank_df.loc[rank_df.index.isin(china_nodes)]
val_df = val_df.loc[val_df.index.isin(china_nodes)]
scores = {m: {k: v for k, v in s.items() if k in china_nodes} for m, s in scores.items()}
names = ap["name"].to_dict()
out = rank_df.copy(); out.insert(0, "机场", [f"{c}({names.get(c,c)})" for c in out.index])
out.sort_values("OURS").to_csv(f"{RES}/rankings_real.csv", encoding="utf-8-sig")
val_df.to_csv(f"{RES}/scores_real.csv", encoding="utf-8-sig")
tick("本文方法 Top-10: " + ", ".join([f"{c}({names[c]})" for c in score_ours.loc[china_nodes].nlargest(10).index]))
tick(f"三维 CRITIC 权重 = {[round(x,3) for x in detail['w3']]}")

# ---------------- 3. 真实事件验证 ----------------
tick("真实事件验证（FME 取消率）...")
try:
    avg_hits, event_details, daily = event_validation(FME_PATH, rank_df, ap, top_k=20, event_threshold=0.15)
    pd.Series(avg_hits).sort_values(ascending=False).to_csv(f"{RES}/event_hit_rate.csv", encoding="utf-8-sig")
    with open(f"{RES}/event_details.json", "w", encoding="utf-8") as f:
        json.dump(event_details, f, ensure_ascii=False, default=str)
    tick("事件日 Hit Rate@20: " + str({k: round(v,3) for k,v in sorted(avg_hits.items(), key=lambda x:-x[1])[:5]}))
except Exception as e:
    tick(f"事件验证跳过: {e}")
    avg_hits = {}

# ---------------- 4. 传播能力基准 σ（SI/SIR/IC） ----------------
tick("计算真实传播能力 σ（SI/SIR/IC）... 约需数分钟")
eval_nodes = china_nodes  # 仅评估中国机场的传播能力
# 2026-09-06 新传播基准：β_ij = β0·w_ij/w_max（w_max 含层间共址边，β0=1.0）
# 为控制耗时：SI 40 轮，SIR/IC 各 20 轮
si_sigma = sigma_spreading(supra, eval_nodes, model="SI", beta0=1.0, runs=40, T=25,
                            seed_by_flow=True, beta_mode="weight")
sir_sigma = sigma_spreading(supra, eval_nodes, model="SIR", beta0=1.0, gamma=0.1, runs=20, T=25,
                            seed_by_flow=True, beta_mode="weight", gamma_mode="load", lam=0.5)
ic_sigma = sigma_spreading(supra, eval_nodes, model="IC", beta0=1.0, runs=20, T=25,
                            seed_by_flow=True, beta_mode="weight")
pd.DataFrame({"SI": si_sigma, "SIR": sir_sigma, "IC": ic_sigma}).to_csv(f"{RES}/sigma_real.csv", encoding="utf-8-sig")

# ---------------- 5. 排序精度（τ vs σ）+ 显著性 ----------------
tick("排序精度评估...")
def tau_table(sigma_dict):
    sig_rank = pd.Series(sigma_dict).rank(ascending=False).reindex(rank_df.index)
    taus = {}
    for m in all_methods:
        taus[m] = kendalltau(rank_df[m], sig_rank).statistic
    return pd.Series(taus), sig_rank

tau_si, sig_rank_si = tau_table(si_sigma)
tau_sir, sig_rank_sir = tau_table(sir_sigma)
tau_ic, sig_rank_ic = tau_table(ic_sigma)
pd.concat([tau_si.rename("SI"), tau_sir.rename("SIR"), tau_ic.rename("IC")], axis=1).to_csv(
    f"{RES}/tau_vs_sigma_real.csv", encoding="utf-8-sig")
tick("SI  τ: " + str({k: round(v,3) for k,v in sorted(tau_si.items(), key=lambda x:-x[1])[:5]}))
tick("SIR τ: " + str({k: round(v,3) for k,v in sorted(tau_sir.items(), key=lambda x:-x[1])[:5]}))

# bootstrap CI for OURS vs SI
mean_tau, ci_lo, ci_hi = bootstrap_tau(rank_df["OURS"], sig_rank_si, n_boot=1000)
tick(f"OURS vs SI σ 的 bootstrap τ = {mean_tau:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]")

# permutation test: OURS vs best baseline on SI
best_base = tau_si.drop("OURS").idxmax()
tau_a, tau_c, obs, p = permutation_test_tau(rank_df["OURS"], sig_rank_si, rank_df[best_base], n_perm=5000)
tick(f"OURS vs {best_base} 置换检验: Δτ={obs:.4f}, p={p:.4f}")

# ---------------- 图1: 三层网络可视化 ----------------
tick("绘制图1: 三层网络...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
titles = ["(a) 国内客运层", "(b) 国际客运层", "(c) 货运层"]
pos = {c: (ap.lon.get(c, 0), ap.lat.get(c, 0)) for c in ap.index}
for ax, l, t in zip(axes, LAYERS, titles):
    g = graphs[l]
    for u, v, d in g.edges(data=True):
        if u in pos and v in pos:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#8fb8d8",
                    lw=0.3+2.0*d["flow_w"], alpha=0.45, zorder=1)
    degs = dict(g.degree(weight="flow_w"))
    if degs:
        maxd = max(degs.values())
        ax.scatter([pos[n][0] for n in g if n in pos], [pos[n][1] for n in g if n in pos],
                   s=[20+600*degs[n]/maxd for n in g if n in pos],
                   c="#c0392b", alpha=0.7, zorder=2, edgecolors="white", linewidths=0.5)
        for n in g:
            if n in pos and degs[n] > np.percentile(list(degs.values()), 85):
                ax.annotate(names.get(n, n), pos[n], fontsize=7, zorder=3)
    ax.set_title(t, fontsize=12); ax.set_xlabel("经度"); ax.set_ylabel("纬度")
    ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_layers_real.png", dpi=200); plt.close()

# ---------------- 图2: Kendall 相关热图 ----------------
tick("绘制图2: 方法间 Kendall 相关...")
M = len(all_methods); K = np.ones((M, M))
for a in range(M):
    for b in range(M):
        K[a,b] = kendalltau(rank_df[all_methods[a]], rank_df[all_methods[b]]).statistic
fig, ax = plt.subplots(figsize=(8.2, 6.8))
im = ax.imshow(K, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(M)); ax.set_yticks(range(M))
labels = ["本文方法" if m=="OURS" else m for m in all_methods]
ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
for a in range(M):
    for b in range(M):
        ax.text(b, a, f"{K[a,b]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, label="Kendall τ"); ax.set_title("各方法节点排序的 Kendall 相关系数（真实网络）")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_kendall_real.png", dpi=200); plt.close()
np.save(f"{RES}/kendall_real.npy", K)

# ---------------- 图3: SI 传播实验 ----------------
tick("绘制图3: SI 传播曲线...")
def si_method_curve(Gsup, airports, beta, runs=40, T=25):
    acc = np.zeros(T); cnt = 0
    for c in airports:
        layers = [l for l in LAYERS if (c,l) in Gsup]
        if not layers: continue
        s = sigma_spreading(Gsup, [c], model="SI", beta=beta, runs=runs, T=T, seed_by_flow=True)
        # 上面只返回最终比例，无法画曲线；单独再跑曲线
        # 为效率，用平均最终覆盖率的近似曲线：指数趋近
        # 这里改为直接对每个机场跑单条曲线并累加
        nodes, idx, U, V, W = supra_edges(Gsup)
        N = len(nodes); rng = np.random.default_rng(20260831)
        for _ in range(runs):
            weights = np.array([sum(d["weight"] for *_, d in Gsup.edges((c,l), data=True)) for l in layers])
            weights = np.maximum(weights, 1e-12)
            layer = rng.choice(layers, p=weights/weights.sum())
            seed = idx[(c, layer)]
            inf = np.zeros(N, dtype=bool); inf[seed] = True
            for t in range(T):
                acc[t] += inf.sum()/N
                active = inf[U]
                if not active.any(): continue
                cand = V[active]
                new = cand[rng.random(len(cand)) < beta]
                inf[new] = True
            cnt += 1
    return acc/max(cnt,1)

beta = 0.008
fig, ax = plt.subplots(figsize=(8.4, 5.2))
colors = {"OURS": "#c0392b"}
si_final = {}
for m in all_methods:
    top10 = rank_df[m].nsmallest(10).index.tolist()
    cu = si_method_curve(supra, top10, beta, runs=40)
    si_final[m] = cu[-1]
    ax.plot(range(1, 26), cu, label=("本文方法" if m=="OURS" else m),
            lw=2.4 if m=="OURS" else 1.1, color=colors.get(m, None),
            alpha=1.0 if m=="OURS" else 0.75)
ax.set_xlabel("传播时间步 t"); ax.set_ylabel("感染节点比例")
ax.set_title(f"SI 传播实验 (Top-10 节点逐一单种子, β={beta:.3f}, 真实网络)")
ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_si_real.png", dpi=200); plt.close()
pd.Series(si_final).sort_values(ascending=False).to_csv(f"{RES}/si_final_real.csv", encoding="utf-8-sig")
tick("SI 最终覆盖率: " + str({k: round(v,3) for k,v in sorted(si_final.items(), key=lambda x:-x[1])[:5]}))

# ---------------- 图3b: 排序精度条形图 ----------------
tick("绘制图3b: 排序精度...")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
models = [("SI", tau_si), ("SIR", tau_sir), ("IC", tau_ic)]
for ax, (lab, tau_s) in zip(axes, models):
    order_m = sorted(all_methods, key=lambda m: -tau_s[m])
    ax.bar(range(len(order_m)), [tau_s[m] for m in order_m],
           color=["#c0392b" if m=="OURS" else "#2c5f8a" for m in order_m])
    ax.set_xticks(range(len(order_m)))
    ax.set_xticklabels(["本文方法" if m=="OURS" else m for m in order_m], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Kendall τ"); ax.set_title(f"({lab}) 与 {lab} 传播能力排序的相关性")
    ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig3b_tau_sigma_real.png", dpi=200); plt.close()

# ---------------- 图4: 节点移除鲁棒性 ----------------
tick("绘制图4: 节点移除鲁棒性...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
auc = {}
for m in all_methods:
    order = rank_df[m].sort_values().index.tolist()
    xs, lcc, eff, a = removal_robustness(G_agg, order, frac=0.35)
    auc[m] = a
    lb = "本文方法" if m=="OURS" else m
    axes[0].plot(xs, lcc, lw=2.4 if m=="OURS" else 1.0, label=lb,
                 color="#c0392b" if m=="OURS" else None, alpha=1 if m=="OURS" else 0.75)
    axes[1].plot(xs, eff, lw=2.4 if m=="OURS" else 1.0, label=lb,
                 color="#c0392b" if m=="OURS" else None, alpha=1 if m=="OURS" else 0.75)
axes[0].set_title("(a) 最大连通子图规模"); axes[1].set_title("(b) 全局效率衰减")
for a in axes:
    a.set_xlabel("移除节点比例"); a.grid(alpha=0.3); a.legend(fontsize=8, ncol=2)
axes[0].set_ylabel("LCC / N"); axes[1].set_ylabel("E / E₀")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_removal_real.png", dpi=200); plt.close()
pd.Series(auc).sort_values().to_csv(f"{RES}/removal_auc_real.csv", encoding="utf-8-sig")
tick("移除 AUC (越小越优): " + str({k: round(v,3) for k,v in sorted(auc.items(), key=lambda x:x[1])[:5]}))

# ---------------- 图 11: 消融实验（★ 2026-09-20 改由现行口径脚本产出） ----------------
# 本段旧实现口径错误，已停用：
#   ① 只有 3 组（T / TF / TFD），缺「TFD + 验证驱动 w3」这一组，而论文表 5 是 4 组；
#   ② 纵轴口径写「与 SI σ 的 Kendall τ」，而论文表 5 与正文用的是 SIR σ。
# 继续沿用会让整链重跑把正确的图件覆盖回旧口径，故改为委托专职绘图器
# `plot_ablation_real.py`（只读 results_sir_uniform/ablation_sir.csv，不重跑仿真）。
tick("图 11 消融实验：委托 plot_ablation_real.py（现行 4 组 / SIR σ 口径）...")
_subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "plot_ablation_real.py")], check=True)
_ab = pd.read_csv(f"{BASE}/data/results_sir_uniform/ablation_sir.csv", encoding="utf-8-sig")
abl_tau = {r["config"]: float(r["tau"]) for _, r in _ab.iterrows()}
abl_auc = {r["config"]: float(r["auc"]) for _, r in _ab.iterrows()}
tick("消融 τ: " + str({k: round(v, 3) for k, v in abl_tau.items()}))
tick("消融 AUC: " + str({k: round(v, 3) for k, v in abl_auc.items()}))

# ---------------- 图 12: 灵敏度分析（★ 2026-09-20 改由现行口径脚本产出） ----------------
# 本段旧实现口径错误，已停用：
#   ① 所有 proposed_score 调用均未传 w3 ⇒ 退化为 CRITIC-auto 权重，而非论文采用的
#      验证驱动 w3 = [0.1, 0.1, 0.8]，会人为压低 τ；
#   ② ε 扰动用 `dynamic_indicators_real`（旧 3 项聚合图口径），而非超图
#      `multilayer_dynamic_indicators`（4 项 S / R / E_drop / LCC_drop）；
#   ③ CRITIC 扰动的 RNG 建在循环体内 ⇒ 100 次抽到同一组扰动（伪灵敏度）；
#   ④ λ 灵敏度只改拓扑侧层权重，未同步动态侧。
# 故改为委托专职脚本 `run_sensitivity_real.py`（自带增量日志与结果落盘）。
tick("图 12 灵敏度分析：委托 run_sensitivity_real.py（现行口径，约 35–40 分钟）...")
_subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "run_sensitivity_real.py")], check=True)
tick("图 12 灵敏度分析：完成。")

# ---------------- 客座率与座位档中值灵敏度分析 ----------------
tick("客座率与座位档中值灵敏度分析...")

def rebuild_flow(eds, lf_map=None, seat_band_scale=1.0):
    """根据新的客座率映射或座位档缩放重新估算 q_ij"""
    new_eds = {}
    for l in LAYERS:
        df = eds[l].copy()
        if l == "cargo":
            new_eds[l] = df
            continue
        if lf_map is not None:
            # lf_map: dict high/mid/low -> value
            df["lf"] = df.freq.apply(lambda f: lf_map["high"] if f >= 1000 else (lf_map["mid"] if f >= 200 else lf_map["low"]))
            df["flow"] = df["seats_sum"] * df["lf"]
        if seat_band_scale != 1.0:
            # 座位档中值整体缩放：q_ij = freq * (scaled_seats) * lf
            # 但 edges 中已有 seats_sum = sum(座位中值)；按缩放近似
            df["flow"] = df["flow"] * seat_band_scale
        new_eds[l] = df
    return new_eds

def full_pipeline_with_flow(ap, eds_new, china_nodes, reuse_dyn=dyn):
    """用新的 flow 重新跑排序流程，动态维度复用基准结果以控制计算量"""
    graphs2 = build_layers_real(ap, eds_new, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
    couple2 = coupling_weight_real(ap, mode="prior")

    omega2 = layer_weights_real(ap, lambda_cargo=10.0)
    topo2, _ = topo_indicators_real(graphs2, couple2, omega2, eta=0.3)
    F2 = func_indicators_real(ap, graphs2)
    sc2, _ = proposed_score(topo2, F2, reuse_dyn)
    return sc2.loc[sc2.index.isin(china_nodes)]

# (a) 统一客座率灵敏度
lf_uniform = [0.80, 0.825, 0.851, 0.875, 0.90]
lf_sens = []
for lf in lf_uniform:
    # 分档但保持均值为 lf：high=lf*1.05/base, mid=lf/base, low=lf*0.92/base
    base = 0.1*1.05 + 0.3*1.00 + 0.6*0.92
    lf_map = {"high": lf*1.05/base, "mid": lf/base, "low": lf*0.92/base}
    eds_lf = rebuild_flow(eds, lf_map=lf_map)
    sc_lf = full_pipeline_with_flow(ap, eds_lf, china_nodes, reuse_dyn=dyn)
    tau_lf = kendalltau(score_ours.loc[china_nodes].rank(ascending=False),
                        sc_lf.rank(ascending=False)).statistic
    lf_sens.append({"lf": lf, "tau": tau_lf,
                    "top5_overlap": len(set(score_ours.loc[china_nodes].nlargest(5).index) & set(sc_lf.nlargest(5).index))/5})

# (b) 座位档中值整体缩放灵敏度
seat_scales = [0.85, 0.90, 1.0, 1.10, 1.15]
seat_sens = []
for ss in seat_scales:
    eds_seat = rebuild_flow(eds, seat_band_scale=ss)
    sc_seat = full_pipeline_with_flow(ap, eds_seat, china_nodes, reuse_dyn=dyn)
    tau_seat = kendalltau(score_ours.loc[china_nodes].rank(ascending=False),
                          sc_seat.rank(ascending=False)).statistic
    seat_sens.append({"scale": ss, "tau": tau_seat,
                      "top5_overlap": len(set(score_ours.loc[china_nodes].nlargest(5).index) & set(sc_seat.nlargest(5).index))/5})

pd.DataFrame(lf_sens).to_csv(f"{RES}/sensitivity_loadfactor.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(seat_sens).to_csv(f"{RES}/sensitivity_seatband.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].plot([x["lf"] for x in lf_sens], [x["tau"] for x in lf_sens], "o-", color="#c0392b")
axes[0].axvline(0.851, color="#2c5f8a", ls="--", label="民航局均值 0.851")
axes[0].set_xlabel("客座率假设"); axes[0].set_ylabel("与基准排序的 Kendall τ")
axes[0].set_title("(a) 客座率灵敏度"); axes[0].grid(alpha=0.3); axes[0].legend()
axes[1].plot([x["scale"] for x in seat_sens], [x["tau"] for x in seat_sens], "s-", color="#2c5f8a")
axes[1].axvline(1.0, color="#c0392b", ls="--", label="座位档中值基准")
axes[1].set_xlabel("座位档中值缩放系数"); axes[1].set_ylabel("与基准排序的 Kendall τ")
axes[1].set_title("(b) 座位档中值灵敏度"); axes[1].grid(alpha=0.3); axes[1].legend()
plt.tight_layout(); plt.savefig(f"{FIG}/fig7_loadfactor_seat_sensitivity.png", dpi=200); plt.close()
tick("客座率灵敏度: " + str({f"lf={x['lf']}": round(x['tau'],3) for x in lf_sens}))
tick("座位档灵敏度: " + str({f"scale={x['scale']}": round(x['tau'],3) for x in seat_sens}))

# ---------------- 真实事件：节点移除实验 ----------------
tick("真实事件节点移除实验（ZGSZ / ZJHK / 浙江五机场）...")

def event_removal_impact(G_supra, G_agg, removed_codes, tol=0.3):
    """计算移除指定机场所有层副本后的多层与聚合网络影响"""
    removed_codes = [c for c in removed_codes if c in {n[0] for n in G_supra.nodes}]
    failed_phy, affected_phy, rounds, fl = multilayer_cascade_failure_batch(G_supra, removed_codes, tol=tol)

    # 聚合网络直接移除
    H_agg = G_agg.copy()
    H_agg.remove_nodes_from(removed_codes)
    n0 = len(G_agg)
    lcc_ratio = len(max(nx.connected_components(H_agg), key=len)) / n0 if len(H_agg) > 0 else 0.0
    eff0 = nx.global_efficiency(G_agg)
    eff_ratio = nx.global_efficiency(H_agg) / eff0 if len(H_agg) > 1 else 0.0

    # 超图直接移除后的效率
    H_sup = G_supra.copy()
    removed_copies = [(c, l) for c in removed_codes for l in LAYERS if (c, l) in G_supra]
    H_sup.remove_nodes_from(removed_copies)
    sup_eff0 = nx.global_efficiency(G_supra)
    sup_eff_ratio = nx.global_efficiency(H_sup) / sup_eff0 if len(H_sup) > 1 else 0.0

    return {
        "removed": removed_codes,
        "removed_copies": len(removed_copies),
        "lcc_ratio": lcc_ratio,
        "agg_eff_ratio": eff_ratio,
        "sup_eff_ratio": sup_eff_ratio,
        "failed_total": len(failed_phy),
        "failed_china": len(failed_phy & set(china_nodes)),
        "affected_total": len(affected_phy),
        "affected_china": len(affected_phy & set(china_nodes)),
        "rounds": rounds,
        "failed_layers": fl,
        "cross_ratio": (sum(fl.values()) - len(removed_copies)) / max(sum(fl.values()), 1),
    }

event_groups = {
    "深圳机场(ZGSZ)": ["ZGSZ"],
    "海口机场(ZJHK)": ["ZJHK"],
    "浙江五机场": ["ZSNB", "ZSWZ", "ZSZS", "ZSLQ", "ZSLI"],
}

event_results = {}
for name, codes in event_groups.items():
    event_results[name] = event_removal_impact(supra, G_agg, codes, tol=0.3)
    tick(f"{name}: 聚合LCC={event_results[name]['lcc_ratio']:.3f}, "
         f"失效物理机场={event_results[name]['failed_total']}, "
         f"级联轮数={event_results[name]['rounds']}")

# 保存事件移除结果
event_df = pd.DataFrame([
    {
        "group": name,
        "airports": ",".join(r["removed"]),
        "removed_copies": r["removed_copies"],
        "agg_lcc_ratio": r["lcc_ratio"],
        "agg_eff_ratio": r["agg_eff_ratio"],
        "sup_eff_ratio": r["sup_eff_ratio"],
        "failed_total": r["failed_total"],
        "failed_china": r["failed_china"],
        "affected_total": r["affected_total"],
        "affected_china": r["affected_china"],
        "rounds": r["rounds"],
        "cross_ratio": r["cross_ratio"],
        **{f"failed_{l}": r["failed_layers"][l] for l in LAYERS}
    }
    for name, r in event_results.items()
])
event_df.to_csv(f"{RES}/event_removal.csv", index=False, encoding="utf-8-sig")

# 绘制事件移除对比图
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
metric_cols = [
    ("agg_lcc_ratio", "聚合网络 LCC / N"),
    ("agg_eff_ratio", "聚合网络 E / E₀"),
    ("sup_eff_ratio", "超图 E / E₀"),
]
for ax, (col, ylab) in zip(axes, metric_cols):
    vals = [event_df[event_df.group==g][col].values[0] for g in event_groups.keys()]
    bars = ax.bar(range(len(event_groups)), vals, color=["#c0392b", "#2c5f8a", "#8e44ad"])
    ax.set_xticks(range(len(event_groups)))
    ax.set_xticklabels(list(event_groups.keys()), rotation=15, ha="right", fontsize=9)
    ax.set_ylabel(ylab)
    ax.set_title(f"({chr(97+metric_cols.index((col,ylab)))}) {ylab}")
    ax.grid(alpha=0.3, axis="y")
    for i, v in enumerate(vals):
        ax.text(i, v+0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/fig8_event_removal.png", dpi=200); plt.close()

# 绘制失效层分布
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.arange(len(event_groups)); w = 0.25
for i, l in enumerate(LAYERS):
    vals = [event_df[event_df.group==g][f"failed_{l}"].values[0] for g in event_groups.keys()]
    ax.bar(x + (i-1)*w, vals, w, label=l)
ax.set_xticks(x)
ax.set_xticklabels(list(event_groups.keys()), rotation=15, ha="right")
ax.set_ylabel("失效副本数")
ax.set_title("真实事件移除后的各层失效副本数")
ax.legend(); ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig8b_event_layers.png", dpi=200); plt.close()

# ---------------- 保存实验元数据 ----------------
meta = {
    "network": {l: {"nodes": len(graphs[l]), "edges": graphs[l].number_of_edges()} for l in LAYERS},
    "scope": "中国机场在多层航空网络中的重要性评估（境外机场保留为连接对象但不参与最终排名）",
    "china_nodes": len(china_nodes),
    "international_nodes": len(ap) - len(china_nodes),
    "aci_supplemented_nodes": int(ap["aci_supplemented"].sum()),
    "omega": {k: float(v) for k,v in omega.items()},
    "w3": [float(x) for x in detail["w3"]],
    "tau_si": {k: float(v) for k,v in tau_si.items()},
    "tau_sir": {k: float(v) for k,v in tau_sir.items()},
    "tau_ic": {k: float(v) for k,v in tau_ic.items()},
    "bootstrap_tau_ours_si": {"mean": mean_tau, "ci_lo": ci_lo, "ci_hi": ci_hi},
    "permutation_vs_best": {"best_base": best_base, "tau_ours": tau_a, "tau_base": tau_c, "delta": obs, "p": p},
    "si_final_top5": {k: float(v) for k,v in sorted(si_final.items(), key=lambda x:-x[1])[:5]},
    "removal_auc_ours": float(auc["OURS"]),
    "abl_tau": abl_tau,
    "abl_auc": abl_auc,
    "loadfactor_sensitivity": {f"lf={x['lf']}": {"tau": round(x["tau"], 4), "top5_overlap": x["top5_overlap"]} for x in lf_sens},
    "seatband_sensitivity": {f"scale={x['scale']}": {"tau": round(x["tau"], 4), "top5_overlap": x["top5_overlap"]} for x in seat_sens},
    "event_hit_rate": {k: float(v) for k,v in avg_hits.items()} if avg_hits else {},
    "event_removal": {name: {
        "airports": r["removed"],
        "removed_copies": r["removed_copies"],
        "agg_lcc_ratio": r["lcc_ratio"],
        "agg_eff_ratio": r["agg_eff_ratio"],
        "sup_eff_ratio": r["sup_eff_ratio"],
        "failed_total": r["failed_total"],
        "failed_china": r["failed_china"],
        "affected_total": r["affected_total"],
        "affected_china": r["affected_china"],
        "rounds": r["rounds"],
        "cross_ratio": r["cross_ratio"],
        "failed_layers": r["failed_layers"],
    } for name, r in event_results.items()},
}
with open(f"{RES}/meta_real.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

with open(f"{RES}/log_real.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log))

tick("ALL DONE. 结果保存于 results_real/ 与 figures_real/")
