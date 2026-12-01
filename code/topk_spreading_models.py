# -*- coding: utf-8 -*-
"""
Top-k 种子传播实验（SI / SIR / IC 三模型）
------------------------------------------
目的：补充论文 5.4.2 节所需的 SIR 与 IC 传播实验结果，
      并将方法覆盖面从 5 种扩展至全部 11 种（含本文方法）。

产出：
  results_real/top10_spreading_final.csv  —— 各方法 Top-10 种子最终覆盖率（方法 × 模型）
  results_real/top10_spreading_curves.csv —— 各方法各模型逐时间步平均感染比例
  figures_real/fig5a_si.png  —— SI  传播曲线（图 5a）
  figures_real/fig5b_sir.png —— SIR 传播曲线（图 5b）
  figures_real/fig5c_ic.png  —— IC  传播曲线（图 5c）

参数与主实验保持一致（2026-09-06 新传播基准）：
  SI : β_ij = β0·w_ij/w_max，β0 = 1.0，T = 25，runs = 40
  SIR: β_ij 同上；γ_i = 0.1·(1−0.5·L̃_i)/(1−0.5·E[L̃])（拥堵叙事，负载异质），T = 25，runs = 20
  IC : p_ij = w_ij/w_max（β0 = 1.0，一次性激活），T = 25，runs = 20
随机种子固定为 20260831，保证可复现。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = f"{BASE}/figures/figures_real", f"{BASE}/data/results_real"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

SEED = 20260831
T_STEP = 25
TOP_K = 10

MODELS = {
    "SI": dict(model="SI", beta0=1.0, gamma0=None, runs=40),
    "SIR": dict(model="SIR", beta0=1.0, gamma0=0.1, lam=0.5, runs=20),
    "IC": dict(model="IC", beta0=1.0, gamma0=None, runs=20),
}


def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def method_curve(Gsup, airports, model, beta0, gamma0, runs, T, lam=0.5):
    """返回各时间步的平均感染比例（跨种子、跨轮次平均）。
    传播语义（2026-09-06 新基准）：β_ij = β0·w_ij/w_max（w_max 含层间共址边）；
    SIR 的 γ_i 为负载异质（拥堵叙事，均值保持 gamma0）；IC 为一次性激活。"""
    nodes, idx, U, V, W, P = supra_edge_probs(Gsup, beta0=beta0)
    N = len(nodes)
    GAMMA = None
    if model == "SIR":
        _, GAMMA = supra_node_gamma(Gsup, gamma0=gamma0, lam=lam)
    rng = np.random.default_rng(SEED)
    acc = np.zeros(T)
    cnt = 0

    def fill_from(t, val):
        """传播提前终止时，其后各时间步保持终止时刻的比例（饱和延拓）"""
        if t < T:
            acc[t:] += val

    for code in airports:
        layers = [l for l in LAYERS if (code, l) in Gsup]
        if not layers:
            continue
        for _ in range(runs):
            if True:  # seed_by_flow
                weights = np.array([
                    sum(d["weight"] for *_, d in Gsup.edges((code, l), data=True))
                    for l in layers
                ])
                weights = np.maximum(weights, 1e-12)
                layer = rng.choice(layers, p=weights / weights.sum())
            seed = idx[(code, layer)]

            if model == "SI":
                inf = np.zeros(N, dtype=bool)
                inf[seed] = True
                for t in range(T):
                    acc[t] += inf.sum() / N
                    active = inf[U]
                    if not active.any():
                        continue
                    cand = V[active]
                    new = cand[rng.random(len(cand)) < P[active]]
                    inf[new] = True
                    if inf.sum() == N:
                        fill_from(t + 1, inf.sum() / N)
                        break
                cnt += 1

            elif model == "SIR":
                S = np.ones(N, dtype=bool)
                I = np.zeros(N, dtype=bool)
                R = np.zeros(N, dtype=bool)
                I[seed] = True
                S[seed] = False
                for t in range(T):
                    acc[t] += (I.sum() + R.sum()) / N
                    active = I[U]
                    if active.any():
                        cand = V[active]
                        new = cand[rng.random(len(cand)) < P[active]]
                        new = new[S[new]]
                        I[new] = True
                        S[new] = False
                    rec = np.where(I)[0]
                    if len(rec):
                        msk = rng.random(len(rec)) < GAMMA[rec]
                        R[rec[msk]] = True
                        I[rec[msk]] = False
                    if I.sum() == 0:
                        fill_from(t + 1, (I.sum() + R.sum()) / N)
                        break
                cnt += 1

            elif model == "IC":
                act = np.zeros(N, dtype=bool)
                act[seed] = True
                newly = np.array([seed], dtype=np.int32)
                for t in range(T):
                    acc[t] += act.sum() / N
                    if len(newly) == 0:
                        continue
                    msk = np.isin(U, newly)
                    if not msk.any():
                        fill_from(t + 1, act.sum() / N)
                        break
                    cv = V[msk]
                    probs = rng.random(len(cv)) < P[msk]
                    new = cv[probs]
                    new = new[~act[new]]
                    new = np.unique(new)
                    if len(new) == 0:
                        fill_from(t + 1, act.sum() / N)
                        break
                    act[new] = True
                    newly = new
                cnt += 1
    return acc / max(cnt, 1)


def main():
    tick("加载真实数据并构建超图...")
    ap, eds = load_real_data()
    graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
    couple = coupling_weight_real(ap, mode="prior")
    supra = build_supra_real(graphs, couple)
    tick(f"超图: {len(supra)} 节点, {supra.number_of_edges()} 边")

    # 2026-09-09 统一版：仅对主方法集（8 基线 + OURS = 9 种）绘制 Top-10 曲线
    with open(f"{RES}/unified_baseline_config.json", "r", encoding="utf-8") as f:
        ucfg = json.load(f)
    rank_df = pd.read_csv(f"{RES}/rankings_real_unified.csv", encoding="utf-8-sig", index_col=0)
    method_cols = ["OURS"] + ucfg["main_baselines"]
    rank_df = rank_df[[c for c in method_cols if c in rank_df.columns]]
    tick(f"参与比较的方法（{len(method_cols)} 种）: {method_cols}")

    final_rows = {}
    curve_rows = []
    curves = {}

    for mname, cfg in MODELS.items():
        tick(f"===== {mname} 模型（beta0={cfg['beta0']}, gamma0={cfg.get('gamma0', None)}, runs={cfg['runs']}）=====")
        curves[mname] = {}
        final_rows[mname] = {}
        for m in method_cols:
            # 并列秩（如 WKS 核分解产生的 20 个并列最内核节点）若交由 nsmallest 处理，
            # 实际由 CSV 行序决定，不可复现且会人为造成不同方法 Top-k 集合"重合"的假象。
            # 此处改为确定性断路：先按方法秩升序，并列时按机场四字码字母序升序。
            topk = (rank_df.assign(_code=rank_df.index)
                    .sort_values([m, "_code"], kind="mergesort")
                    .head(TOP_K).index.tolist())
            cu = method_curve(supra, topk, cfg["model"], cfg["beta0"],
                              cfg.get("gamma0", None), cfg["runs"], T_STEP)
            curves[mname][m] = cu
            final_rows[mname][m] = float(cu[-1])
            for t, v in enumerate(cu, start=1):
                curve_rows.append(dict(model=mname, method=m, t=t, ratio=float(v)))
            tick(f"  {m:9s} 最终覆盖率 = {cu[-1]:.4f}")

    # ---- 输出表：各方法 × 各模型最终覆盖率 ----
    final_df = pd.DataFrame(final_rows)
    final_df = final_df[["SI", "SIR", "IC"]]
    # 按 SI 覆盖率降序（与图例顺序一致）
    final_df = final_df.sort_values("SI", ascending=False)
    final_df.to_csv(f"{RES}/top10_spreading_final.csv", encoding="utf-8-sig",
                    float_format="%.6f")
    tick("\n各方法 Top-10 种子最终覆盖率：\n" + final_df.round(6).to_string())

    # ---- 各模型排名（覆盖率越大越优）----
    rank_tbl = final_df.rank(ascending=False).astype(int)
    tick("\n各模型覆盖率排名：\n" + rank_tbl.to_string())

    # ---- 输出逐时间步曲线 ----
    pd.DataFrame(curve_rows).to_csv(f"{RES}/top10_spreading_curves.csv",
                                    index=False, encoding="utf-8-sig")

    # ---- 绘图：三个模型分别成图（图 5a/5b/5c）----
    order = final_df.index.tolist()          # 按 SI 覆盖率排序，保证三图图例一致
    colors = {"OURS": "#c0392b"}
    titles = {
        "SI": (f"SI 传播曲线（Top-10 种子单种子传播，beta0={MODELS['SI']['beta0']}）", "fig5a_si.png"),
        "SIR": (f"SIR 传播曲线（Top-10 种子单种子传播，beta0={MODELS['SIR']['beta0']}，gamma0={MODELS['SIR']['gamma0']}）", "fig5b_sir.png"),
        "IC": (f"IC 传播曲线（Top-10 种子单种子传播，p0={MODELS['IC']['beta0']}）", "fig5c_ic.png"),
    }
    ylabels = {"SI": "感染节点比例", "SIR": "累计感染（含已恢复）节点比例", "IC": "激活节点比例"}

    for mname in MODELS:
        title, fname = titles[mname]
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        for m in order:
            cu = curves[mname][m]
            lbl = "本文方法" if m == "OURS" else m
            ax.plot(range(1, T_STEP + 1), cu, label=lbl,
                    lw=2.6 if m == "OURS" else 1.1,
                    color=colors.get(m, None),
                    alpha=1.0 if m == "OURS" else 0.7,
                    zorder=10 if m == "OURS" else 1)
        ax.set_xlabel("传播时间步 t")
        ax.set_ylabel(ylabels[mname])
        ax.set_title(title)
        ax.legend(ncol=3, fontsize=7, framealpha=0.9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{FIG}/{fname}", dpi=200)
        plt.close()
        tick(f"图已保存: {FIG}/{fname}")

    tick("完成。")


if __name__ == "__main__":
    main()
