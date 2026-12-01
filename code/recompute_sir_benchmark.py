# -*- coding: utf-8 -*-
"""
在新传播基准（SIR 单模型 + 均匀感染概率 β=0.10）下，重算两类与正文相关的结果：

  1) §5.6 消融实验：T / TF / TFD(CRITIC-auto) / TFD(w3=[0.1,0.1,0.8]) 的 Kendall τ
     —— AUC 与传播基准无关，沿用原值 0.046/0.047/0.047/0.043。

  2) §5.8 验证驱动的 w3 搜索：在相同网格上以新 σ 的 τ 与移除 AUC 为目标重新寻优。

说明：本脚本**不做任何传播仿真**。σ 直接读取 results_sir_uniform/sigma_by_beta.csv
（均匀 β 扫描的产物，β=0.10 列为基准）。τ = Kendall(方法得分, σ)。
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(BASE, "code")
RES = os.path.join(BASE, "data", "results_real")
UNI = os.path.join(BASE, "data", "results_sir_uniform")
sys.path.insert(0, CODE)

from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, aggregate_real, build_supra_real,
                          topo_indicators_real, func_indicators_real,
                          multilayer_dynamic_indicators, proposed_score,
                          critic_weights, topsis, removal_robustness)

BETA_MAIN = "b0.1"          # 基准感染概率 β = 0.10
TOL = 0.3
W3_PAPER = [0.1, 0.1, 0.8]


def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 建网
tick("加载数据并构建网络...")
ap, eds = load_real_data()
china = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
tick(f"聚合网络 {len(G_agg)} 节点 / {G_agg.number_of_edges()} 边；中国机场 {len(china)}")

tick("计算三维指标（拓扑 / 功能 / 动态）...")
topo, _ = topo_indicators_real(graphs, couple, omega, eta=0.3)
F = func_indicators_real(ap, graphs)
dyn_full = multilayer_dynamic_indicators(supra, tol=TOL)
dyn = {k: v for k, v in dyn_full.items() if k in ["S", "R", "E_drop", "LCC_drop"]}
tick("三维指标完成")

# ---------------------------------------------------------------- 新 σ
sg = pd.read_csv(os.path.join(UNI, "sigma_by_beta.csv"), index_col=0)
sigma = sg[BETA_MAIN].reindex(china)
tick(f"σ（{BETA_MAIN}）：均值 {sigma.mean():.4f}，唯一值 {sigma.nunique()}，"
     f"阈值经验值 max(1/ρ) 见 meta")

NODE_ALL = list(F.index)          # 551 个物理机场


def tau_new(score_series):
    """得分向量（按 NODE_ALL 索引）→ 与 σ 的 Kendall τ（仅中国机场）"""
    s = pd.Series(score_series).reindex(china)
    return float(kendalltau(s.values, sigma.values).statistic)


def auc_of(score_series):
    order = pd.Series(score_series).sort_values(ascending=False).index.tolist()
    _, _, _, a = removal_robustness(G_agg, order, frac=0.35)
    return float(a)


# ---------------------------------------------------------------- 1. 消融
def abl_score(mask):
    idx = F.index
    T = pd.DataFrame({k: pd.Series(v) for k, v in topo.items()}).reindex(idx).fillna(0)
    D = pd.DataFrame({k: pd.Series(v) for k, v in dyn.items()}).reindex(idx).fillna(0)
    Fv = F.reindex(idx).fillna(0)
    cols = []
    if "T" in mask:
        cols.append(T.values @ critic_weights(T.values))
    if "F" in mask:
        cols.append(Fv.values @ critic_weights(Fv.values))
    if "D" in mask:
        cols.append(D.values @ critic_weights(D.values))
    Mm = np.column_stack(cols)
    sc = Mm[:, 0] if Mm.shape[1] == 1 else topsis(Mm, critic_weights(Mm))
    return pd.Series(sc, index=idx)


tick("消融实验（T / TF / TFD-auto）...")
ABL = {"T": "T（仅拓扑）", "TF": "TF（拓扑+功能）", "TFD": "TFD（完整三维，CRITIC-auto w3）"}
rows = []
for mask, lb in ABL.items():
    sc = abl_score(mask)
    rows.append({"config": lb, "tau": tau_new(sc), "auc": auc_of(sc),
                 "rank": np.nan})

sc_w3, detail = proposed_score(topo, F, dyn, w3=W3_PAPER)
rows.append({"config": f"TFD（完整三维，验证驱动 w3={W3_PAPER}）",
             "tau": tau_new(sc_w3), "auc": auc_of(sc_w3), "rank": np.nan})

# 位次：把四种配置放一起排序
bl = pd.DataFrame(rows)
bl["rank"] = bl["tau"].rank(ascending=False).astype(int)
bl.to_csv(os.path.join(UNI, "ablation_sir.csv"), index=False, encoding="utf-8-sig")
tick("消融结果：\n" + bl.to_string(index=False))

# 参照：当前全部方法在 β=0.10 的 τ（用于确认本节配置所处水平）
tau_all = pd.read_csv(os.path.join(UNI, "tau_by_beta.csv"), index_col=0)[BETA_MAIN]
tick(f"参照：{len(tau_all)} 方法与 σ 的 τ（{BETA_MAIN}）—— OURS {tau_all['OURS']:.4f}，"
     f"最高基线 {tau_all.drop('OURS').idxmax()} {tau_all.drop('OURS').max():.4f}")

# ---------------------------------------------------------------- 2. w3 搜索
tick("验证驱动 w3 网格搜索（新 σ）...")
grid = []
for wt in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    for wf in [0.05, 0.10, 0.15, 0.20]:
        wd = round(1 - wt - wf, 6)
        if wd < 0.25 or wd > 0.90:
            continue
        sc, _ = proposed_score(topo, F, dyn, w3=[wt, wf, wd])
        grid.append({"wT": wt, "wF": wf, "wD": wd,
                     "tau": tau_new(sc), "auc": auc_of(sc)})
gd = pd.DataFrame(grid)
gd["rank_tau"] = gd["tau"].rank(ascending=False).astype(int)
gd["rank_auc"] = gd["auc"].rank(ascending=True).astype(int)
gd["sum_rank"] = gd["rank_tau"] + gd["rank_auc"]
gd = gd.sort_values(["sum_rank", "rank_tau"]).reset_index(drop=True)
gd.to_csv(os.path.join(UNI, "w3_search_sir.csv"), index=False, encoding="utf-8-sig")
tick("w3 网格前 8 名（按 rank_tau + rank_auc 之和）：\n" + gd.head(8).to_string(index=False))

# CRITIC-auto 三维权重
Mm = np.column_stack([detail["t"], detail["f"], detail["d"]])
w_auto = critic_weights(Mm)
tick(f"CRITIC-auto w3 = {[round(x, 4) for x in w_auto]}；"
     f"验证驱动 w3 = {W3_PAPER}")

# ---------------------------------------------------------------- 汇总
summary = {
    "beta_main": 0.10,
    "sigma_unique": int(sigma.nunique()),
    "sigma_mean": float(sigma.mean()),
    "ablation": bl.to_dict(orient="records"),
    "w3_paper": W3_PAPER,
    "tau_w3_paper": float(tau_new(sc_w3)),
    "auc_w3_paper": float(auc_of(sc_w3)),
    "w3_auto_critic": [float(x) for x in w_auto],
    "tau_w3_auto": float(tau_new(proposed_score(topo, F, dyn, w3=None)[0])),
    "auc_w3_auto": float(auc_of(proposed_score(topo, F, dyn, w3=None)[0])),
    "best_grid": gd.head(5).to_dict(orient="records"),
    "tau11_at_beta_main": {k: float(v) for k, v in tau_all.items()},
}
with open(os.path.join(UNI, "benchmark_sir_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
tick("已写出 results_sir_uniform/{ablation_sir.csv, w3_search_sir.csv, benchmark_sir_summary.json}")
