# -*- coding: utf-8 -*-
"""
统一版基线计算：在 A 版网络/OURS 配置基础上，补齐 C 版引入的基线，
生成包含 10 个基线 + OURS 的统一得分与排名表。

注（2026-09-15）：对比基线集已按作者要求精简，最终由
`results_real/unified_baseline_config.json` 的 all_baselines 决定。
注（2026-09-18）：作者决定**删除 EDCC（有效距离接近中心性）基线**。
注（2026-09-19）：作者决定**恢复 EDCC（有效距离接近中心性）为对比基线**，
按 12 基线版的分组顺序置于核分解类（WKS）之后、社区类（PC）之前，
故本文件的基线注册表重新包含 EDCC，其实现见 methods_real.baselines_real。
当前为 10 个基线 + 本文方法 = 11 种方法。
"""
import os, sys, json, time
import pandas as pd
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import load_real_data, build_layers_real, coupling_weight_real, layer_weights_real
from methods_real import aggregate_real, build_supra_real, baselines_real

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")

# 10 个候选基线及其类别标签（顺序 = 正文 §5.2 呈现顺序，决定表 2 列序与表 3 行序）
ALL_BASELINES = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "PC", "DCC", "FTOPSIS"]
CATEGORY = {
    "DC": "度类", "BC": "路径类", "CC": "路径类", "EC": "特征向量类", "PR": "特征向量类",
    "WKS": "核分解类", "EDCC": "有效距离类", "FTOPSIS": "多属性决策类",
    "PC": "社区类", "DCC": "局部结构异质性"
}

# 主方法集：每类保留 1 个代表性方法，优先保留表现强/经典的基线
MAIN_BASELINES = ["DC", "BC", "CC", "EC", "WKS", "EDCC", "DCC", "PR", "PC", "FTOPSIS"]
APPENDIX_BASELINES = [m for m in ALL_BASELINES if m not in MAIN_BASELINES]

def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")

tick("加载真实数据并构建网络...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
tick(f"聚合网络: {len(G_agg)} 节点, {G_agg.number_of_edges()} 边; 超图: {len(supra)} 节点, {supra.number_of_edges()} 边")

tick("计算 %d 个候选基线得分..." % len(ALL_BASELINES))
base_scores = baselines_real(G_agg)
# 确保所有基线都有值
for m in ALL_BASELINES:
    if m not in base_scores:
        raise KeyError(f"基线 {m} 未在 baselines_real 中生成")

tick("复用 A 版 OURS 得分...")
ours_path = os.path.join(RES, "scores_real.csv")
if not os.path.exists(ours_path):
    raise FileNotFoundError(f"找不到 OURS 得分文件: {ours_path}")
ours_df = pd.read_csv(ours_path, index_col=0)
if "OURS" not in ours_df.columns:
    raise KeyError("scores_real.csv 缺少 OURS 列")

# 构造统一得分表：OURS + 10 个基线
nodes = list(G_agg.nodes())
scores = pd.DataFrame({"OURS": ours_df["OURS"]}, index=nodes)
for m in ALL_BASELINES:
    scores[m] = pd.Series(base_scores[m]).reindex(nodes)
scores = scores.loc[nodes]  # 保证顺序与 G_agg 一致
scores.index.name = "airport"

# 保存统一得分表
scores.to_csv(os.path.join(RES, "scores_real_unified.csv"), encoding="utf-8-sig")
tick(f"已保存 scores_real_unified.csv: {scores.shape}")

# 排名表（高分低秩，平均法处理并列）
rank_df = scores.rank(ascending=False, method="average")
rank_df.index.name = "airport"
rank_df.insert(0, "机场", ap.loc[rank_df.index, "name"].values)
rank_df.to_csv(os.path.join(RES, "rankings_real_unified.csv"), encoding="utf-8-sig")
tick(f"已保存 rankings_real_unified.csv")

# 保存主/附录配置与类别说明
config = {
    "all_baselines": ALL_BASELINES,
    "main_baselines": MAIN_BASELINES,
    "appendix_baselines": APPENDIX_BASELINES,
    "category": CATEGORY,
    "method_count": {"all": len(ALL_BASELINES), "main": len(MAIN_BASELINES), "appendix": len(APPENDIX_BASELINES)},
    "_note": "对比基线集统一由本文件决定；当前为 10 个基线 + 本文方法 = 11 种。"
             "社区类基线为加权参与系数 PC（Guimerà & Amaral 2005）。"
             "有效距离类基线为有效距离接近中心性 EDCC（Brockmann & Helbing 2013; Du et al. 2015），"
             "2026-09-18 曾按作者要求退役，2026-09-19 按作者要求恢复，"
             "呈现顺序置于核分解类 WKS 之后、社区类 PC 之前。"
}
with open(os.path.join(RES, "unified_baseline_config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)
tick("已保存 unified_baseline_config.json")

# 打印主/附录分组摘要
print("\n主方法集（正文，%d 个基线 + OURS = 共 %d 种方法）:" % (len(MAIN_BASELINES), len(MAIN_BASELINES) + 1))
for m in MAIN_BASELINES:
    print(f"  {m:8s}  {CATEGORY[m]}")
print("\n附录方法集（落选，%d 个基线）:" % len(APPENDIX_BASELINES))
for m in APPENDIX_BASELINES:
    print(f"  {m:8s}  {CATEGORY[m]}")
