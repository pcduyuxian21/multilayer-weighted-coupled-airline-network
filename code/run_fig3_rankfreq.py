# -*- coding: utf-8 -*-
"""
§5.4 补充对比实验 A —— 节点传播影响的可区分性
=====================================================================
复刻参考文献 topsis.pdf（Y. Du et al., Chaos Solitons Fractals 169 (2023)
113310）第 4.4 节 "Capability to distinguish nodes' spreading influence"
及其 Fig.3。

原文口径：
    "Nodes in the network are ranked in descending order by their centrality
     values for a specific centrality measure, meaning that nodes with the
     same centrality value have the same rank. The number of nodes at a given
     rank determines how frequently nodes show at that rank. Fig. 3 shows the
     frequency by different centrality measures in four airline networks, and
     the proposed method is a fine-grained measure in ranking results, which
     means that airports can be identically distinguished."

落地口径：
    1. 对每个方法，按其中心性值降序排序；**取值相同的节点共享同一个名次**
       → 等价于"密集名次"（dense rank）：第 r 名 = 第 r 大的**不同取值**，
         "该名次上的节点数" = 该取值的重数（multiplicity）。
       （原文表 3 中 rank1=109、rank2=313 … 均为大整数，正是 dense rank
         的重数特征；若用 min-rank 会出现名次跳号，与原文不符。）
    2. 横轴 = 名次 r（论文取 1..10），纵轴 = 该名次上的节点数。
    3. 有效指标：不同取值个数（可区分名次数）越多、最大并列规模越小，
       说明该方法在排序结果上越"细粒度"。

本文网络分层：dom（国内客运）/ int（国际客运）/ cargo（货运）。
中国机场 267 个全部在国内客运层，其中 83 个同时在国际客运层、80 个同时
在货运层。据此设 4 个"网络切面"面板，对应原文的四张航线网络：
    (a) CN267   中国机场全样本（= §5.4 传播实验的种子集）
    (b) CN_INT  国际客运层中的中国机场
    (c) CN_CARGO 货运层中的中国机场
    (d) ALL551  多层耦合网络全样本（含境外机场）

注：本实验只涉及**排序结构**，与感染概率无关；为与上一轮实验保持同一
    节点集与同一套方法打分，仍取 β=0.1 那轮所用的中国机场集合。

只读既有结果，不改论文、不改任何既有结果目录。
产出到 results_fig3_fig9/。

运行：D:/Python/Python310/python.exe code/run_fig3_rankfreq.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import load_real_data

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
UNI = os.path.join(BASE, "data", "results_sir_uniform")
OUT = os.path.join(BASE, "data", "results_fig3_fig9")
os.makedirs(OUT, exist_ok=True)

RMAX = 10        # 图 3 的横轴范围（论文为 rank 1..10）
RMAX_WIDE = 300  # 补充图：完整名次范围（覆盖最大规模的切面）

# ================================================================ 读入
scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)
with open(os.path.join(RES, "unified_baseline_config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
METHODS = [m for m in (["OURS"] + cfg["all_baselines"]) if m in scores.columns]

china_nodes = pd.read_csv(os.path.join(UNI, "curves_beta0.10.csv"),
                          index_col=0).index.tolist()
ap, _ = load_real_data()
sub = ap.loc[china_nodes]

SCOPES = {
    "CN267":   (china_nodes,                         "中国机场全样本（267）"),
    "CN_INT":  (sub.index[sub.in_int == 1].tolist(), "国际客运层中国机场"),
    "CN_CARGO": (sub.index[sub.in_cargo == 1].tolist(), "货运层中国机场"),
}

print("\n" + "=" * 78)
print("名次频率（可区分性）分析")
for k, (nd, lb) in SCOPES.items():
    print(f"  {k:9s} {lb:28s} n = {len(nd)}")
print(f"方法数 {len(METHODS)}：{METHODS}")
_ours_other = scores.loc[[a for a in scores.index if a not in set(china_nodes)], "OURS"]
print(f"[诊断] 境外机场 {len(_ours_other)} 个，其 OURS 取值唯一值数 = "
      f"{int(_ours_other.nunique())}（本文方法只对中国机场给出取值，故不作全样本面板）")

# ================================================================ 计算
rows = []          # (scope, method, rank, count)
metrics = []       # 细粒度汇总
for sc, (nodes, label) in SCOPES.items():
    for m in METHODS:
        v_raw = scores.loc[nodes, m].values.astype(float)
        n_nan = int(np.sum(~np.isfinite(v_raw)))        # 无法给出有限取值的节点
        v = v_raw[np.isfinite(v_raw)]                   # 只有在有限值上才能排名
        uniq = np.unique(v)[::-1]                       # 降序的不同取值
        cnt = pd.Series(v).value_counts()
        mult = np.array([int(cnt[x]) for x in uniq])    # 各名次上的节点数
        n = len(v)
        for r in range(1, min(RMAX_WIDE, len(uniq)) + 1):
            rows.append({"scope": sc, "method": m, "rank": r, "count": int(mult[r - 1])})

        # 覆盖前 50 个节点所需的名次数
        cum = np.cumsum(mult)
        n_rank_top50 = int(np.searchsorted(cum, min(50, n)) + 1)
        metrics.append({
            "scope": sc, "n_nodes": n, "n_total": len(v_raw), "n_nan": n_nan, "method": m,
            "n_distinct": int(len(uniq)),          # 可区分名次数（越大越细）
            "max_mult": int(mult.max()),           # 最大并列规模
            "mean_mult": float(mult.mean()),
            "share_tied": float((n - len(uniq)) / n),  # 被并列"淹没"的节点比例
            "n_rank_top50": n_rank_top50,          # 覆盖 top-50 需要几个名次
            "top1_count": int(mult[0]),            # 第 1 名上有几个节点
        })

rf = pd.DataFrame(rows)
rf.to_csv(os.path.join(OUT, "rankfreq_by_scope.csv"), index=False, encoding="utf-8-sig")
mt = pd.DataFrame(metrics)
mt.to_csv(os.path.join(OUT, "finegrained_metrics.csv"), index=False,
          encoding="utf-8-sig", float_format="%.4f")

with open(os.path.join(OUT, "meta_fig3.json"), "w", encoding="utf-8") as f:
    json.dump({"rmax": RMAX, "rmax_wide": RMAX_WIDE, "methods": METHODS,
               "scopes": {k: {"label": v[1], "n": len(v[0])} for k, v in SCOPES.items()},
               "rank_rule": "dense rank by descending centrality value",
               "node_set": "china_nodes of results_sir_uniform (beta=0.1 run)"},
              f, ensure_ascii=False, indent=2)

# ================================================================ 控制台摘要
pd.set_option("display.width", 220)
for sc in SCOPES:
    print(f"\n--- 细粒度汇总（{sc}）---")
    print(mt[mt.scope == sc][["method", "n_nodes", "n_nan", "n_distinct", "max_mult",
                              "mean_mult", "share_tied", "n_rank_top50", "top1_count"]]
          .sort_values("n_distinct", ascending=False).to_string(index=False))
print("\n--- 名次 1..10 节点数（CN267）---")
piv = rf[(rf.scope == "CN267") & (rf["rank"] <= 10)].pivot(index="method", columns="rank",
                                                           values="count")
print(piv.reindex(METHODS).to_string())
print("\nDONE")
