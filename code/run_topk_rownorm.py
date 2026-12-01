# -*- coding: utf-8 -*-
"""
Top-10 种子传播实验 —— 行归一化口径（复刻论文图 5a/5b/5c）
==========================================================
口径（与 run_spreading_rownorm.py 完全一致）：
  层内航段 β_ij = β0·w_ij / Σ_k w_ik（分母仅层内出边权）；
  层间共址边 β_ij = β0·w_ij（不参与归一化）；
  β0 = 1.0，T = 25，runs：SI 40 / SIR 20 / IC 20；SIR 用负载异质 γ（γ0=0.1, λ=0.5）。

产出（写入 results_rownorm/，不覆盖论文既有结果）：
  top10_spreading_curves_rownorm.csv  各方法逐时间步平均感染比例（新口径）
  top10_spreading_final_rownorm.csv   各方法最终覆盖率（新口径）
  figures/figRN5a_si.png / figRN5b_sir.png / figRN5c_ic.png   新口径 11 方法曲线
  figures/figRN6_old_vs_rownorm.png   新旧口径逐方法曲线对照（5 个代表方法）

运行：D:/Python/Python310/python.exe code/run_topk_rownorm.py
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          build_supra_real, supra_edges, supra_edge_probs_row,
                          supra_node_gamma, LAYERS)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
ROOT = os.path.join(BASE, "_历史归档", "results_rownorm")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

SEED = 20260831
T_STEP = 25
TOP_K = 10
BETA0 = 1.0
MODELS = {"SI": dict(model="SI", runs=40),
          "SIR": dict(model="SIR", runs=20, gamma0=0.1, lam=0.5),
          "IC": dict(model="IC", runs=20)}
C_OURS = "#c0392b"


def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def method_curve(Gsup, airports, model, runs, beta_mode="row_norm", beta0=BETA0, T=T_STEP, lam=0.5):
    """各时间步平均感染比例（跨种子、跨轮次平均）。
    与 topk_spreading_models.method_curve 完全相同，仅把 β 换成 row_norm 口径。"""
    if beta_mode == "row_norm":
        nodes, idx, U, V, W, P, _ = supra_edge_probs_row(Gsup, beta0=beta0)
    else:
        raise ValueError("本脚本仅支持 row_norm")
    N = len(nodes)
    GAMMA = None
    if model == "SIR":
        _, GAMMA = supra_node_gamma(Gsup, gamma0=0.1, lam=lam)
    rng = np.random.default_rng(SEED)
    acc = np.zeros(T)
    cnt = 0

    def fill_from(t, val):
        if t < T:
            acc[t:] += val

    for code in airports:
        layers = [l for l in LAYERS if (code, l) in Gsup]
        if not layers:
            continue
        for _ in range(runs):
            weights = np.array([sum(d["weight"] for *_, d in Gsup.edges((code, l), data=True))
                                for l in layers])
            weights = np.maximum(weights, 1e-12)
            layer = rng.choice(layers, p=weights / weights.sum())
            seed = idx[(code, layer)]

            if model == "SI":
                inf = np.zeros(N, dtype=bool); inf[seed] = True
                for t in range(T):
                    acc[t] += inf.sum() / N
                    active = inf[U]
                    if not active.any():
                        continue
                    cand = V[active]
                    new = cand[rng.random(len(cand)) < P[active]]
                    inf[new] = True
                    if inf.sum() == N:
                        fill_from(t + 1, inf.sum() / N); break
                cnt += 1

            elif model == "SIR":
                S = np.ones(N, dtype=bool); I = np.zeros(N, dtype=bool); R = np.zeros(N, dtype=bool)
                I[seed] = True; S[seed] = False
                for t in range(T):
                    acc[t] += (I.sum() + R.sum()) / N
                    active = I[U]
                    if active.any():
                        cand = V[active]
                        new = cand[rng.random(len(cand)) < P[active]]
                        new = new[S[new]]
                        I[new] = True; S[new] = False
                    rec = np.where(I)[0]
                    if len(rec):
                        msk = rng.random(len(rec)) < GAMMA[rec]
                        R[rec[msk]] = True; I[rec[msk]] = False
                    if I.sum() == 0:
                        fill_from(t + 1, (I.sum() + R.sum()) / N); break
                cnt += 1

            elif model == "IC":
                act = np.zeros(N, dtype=bool); act[seed] = True
                newly = np.array([seed], dtype=np.int32)
                for t in range(T):
                    acc[t] += act.sum() / N
                    if len(newly) == 0:
                        continue
                    msk = np.isin(U, newly)
                    if not msk.any():
                        fill_from(t + 1, act.sum() / N); break
                    cv = V[msk]
                    new = cv[rng.random(len(cv)) < P[msk]]
                    new = new[~act[new]]
                    new = np.unique(new)
                    if len(new) == 0:
                        fill_from(t + 1, act.sum() / N); break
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

    with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
        ucfg = json.load(f)
    rank_df = pd.read_csv(os.path.join(RES, "rankings_real_unified.csv"), encoding="utf-8-sig", index_col=0)
    method_cols = [c for c in (["OURS"] + ucfg["all_baselines"]) if c in rank_df.columns]
    rank_df = rank_df[method_cols]
    tick(f"参与比较的方法（{len(method_cols)} 种）: {method_cols}")

    final_rows, curve_rows, curves = {}, [], {}
    for mname, cfg in MODELS.items():
        tick(f"===== {mname}（runs={cfg['runs']}）=====")
        curves[mname] = {}; final_rows[mname] = {}
        for m in method_cols:
            topk = (rank_df.assign(_code=rank_df.index)
                    .sort_values([m, "_code"], kind="mergesort")
                    .head(TOP_K).index.tolist())
            cu = method_curve(supra, topk, mname, cfg["runs"], lam=cfg.get("lam", 0.5))
            curves[mname][m] = cu
            final_rows[mname][m] = float(cu[-1])
            for t, v in enumerate(cu, start=1):
                curve_rows.append(dict(model=mname, method=m, t=t, ratio=float(v)))
            tick(f"  {m:9s} 最终覆盖率 = {cu[-1]:.4f}")

    final_df = pd.DataFrame(final_rows)[["SI", "SIR", "IC"]].sort_values("SI", ascending=False)
    final_df.to_csv(os.path.join(ROOT, "top10_spreading_final_rownorm.csv"),
                    encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(curve_rows).to_csv(os.path.join(ROOT, "top10_spreading_curves_rownorm.csv"),
                                    index=False, encoding="utf-8-sig")
    tick("\n各方法 Top-10 种子最终覆盖率（新口径）：\n" + final_df.round(4).to_string())

    # ---------------- 图 RN5a/5b/5c：新口径 11 方法曲线（复刻论文图 5） ----------------
    order = final_df.index.tolist()
    ylabels = {"SI": "感染节点比例", "SIR": "累计感染（含已恢复）节点比例", "IC": "激活节点比例"}
    titles = {"SI": f"SI 传播曲线（Top-10 种子，行归一化口径，beta0={BETA0}）",
              "SIR": f"SIR 传播曲线（Top-10 种子，行归一化口径，beta0={BETA0}，gamma0=0.1）",
              "IC": f"IC 传播曲线（Top-10 种子，行归一化口径，p0={BETA0}）"}
    fnames = {"SI": "figRN5a_si.png", "SIR": "figRN5b_sir.png", "IC": "figRN5c_ic.png"}
    for mname in MODELS:
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        for m in order:
            cu = curves[mname][m]
            ax.plot(range(1, T_STEP + 1), cu, label=("本文方法" if m == "OURS" else m),
                    lw=2.6 if m == "OURS" else 1.1,
                    color=C_OURS if m == "OURS" else None,
                    alpha=1.0 if m == "OURS" else 0.7,
                    zorder=10 if m == "OURS" else 1)
        ax.set_xlabel("传播时间步 t")
        ax.set_ylabel(ylabels[mname])
        ax.set_title(titles[mname])
        ax.legend(ncol=3, fontsize=7, framealpha=0.9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, fnames[mname]), dpi=200)
        plt.close()
        tick(f"图已保存: {fnames[mname]}")

    # ---------------- 图 RN6：新旧口径对照（5 个代表方法） ----------------
    old_curves = pd.read_csv(os.path.join(RES, "top10_spreading_curves.csv"), encoding="utf-8-sig")
    PICK = ["OURS", "DC", "WKS", "DCC", "FTOPSIS"]
    PICK = [m for m in PICK if m in order]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    for ax, mname in zip(axes, MODELS):
        for m in PICK:
            new_cu = curves[mname][m]
            sub = old_curves[(old_curves.model == mname) & (old_curves.method == m)].sort_values("t")
            old_cu = sub.ratio.values
            col = C_OURS if m == "OURS" else None
            lw = 2.4 if m == "OURS" else 1.4
            ax.plot(range(1, len(old_cu) + 1), old_cu, ls="--", lw=lw, color=col,
                    alpha=0.65, label=f"{m}（旧口径）")
            ax.plot(range(1, T_STEP + 1), new_cu, ls="-", lw=lw, color=col,
                    alpha=0.95, label=f"{m}（行归一）")
        ax.set_xlabel("传播时间步 t")
        ax.set_ylabel(ylabels[mname])
        ax.set_title(f"({mname}) 新旧口径 Top-10 曲线对照")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2, framealpha=0.9)
    fig.suptitle("传播口径改动前后 Top-10 种子传播曲线对照（虚线=旧口径 w/w_max，实线=新口径行归一化）",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "figRN6_old_vs_rownorm.png"), dpi=200, bbox_inches="tight")
    plt.close()
    tick("图已保存: figRN6_old_vs_rownorm.png")
    tick("DONE. 产出目录：" + ROOT)


if __name__ == "__main__":
    import json
    main()
