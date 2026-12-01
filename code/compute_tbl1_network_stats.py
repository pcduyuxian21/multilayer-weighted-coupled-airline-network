# -*- coding: utf-8 -*-
"""
重算论文 Table 1：五个网络的七项拓扑指标
  n                节点总数
  m                边总数
  <k> = 2m/n       平均度
  k_max            最大度
  C_clustering     Watts & Strogatz (1998) 平均聚类系数：C = (1/n) sum_i 2E_i/(k_i(k_i-1))，
                   k_i < 2 的节点记 0；无向无权
  r_assortative    Newman (2002) 度同配系数：无向网络中每条边两端点度值的 Pearson 相关系数
  H_degree         Hu & Wang (2008) 度异质性：H = <k^2> / <k>^2
口径说明：三项指标均定义在无向无权图上，故对加权层取二值化投影计算；
网络构建完全复用 methods_real.py 的 build_layers_real / aggregate_real / build_supra_real，
与论文全部实验同源（权重不影响拓扑统计）。
输出: 数据/results_real/tbl1_network_stats.csv + 控制台表格
"""
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 实验材料/
ROOT = os.path.dirname(BASE)                                          # 交付树根
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods_real import (load_real_data, build_layers_real,
                          coupling_weight_real, build_supra_real,
                          aggregate_real)


def topo_stats(G, name):
    """按给定文献口径计算七项指标（无向简单图）"""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    deg = np.array([d for _, d in G.degree()], dtype=float)
    k_avg = 2.0 * m / n
    C = nx.average_clustering(G)                 # Watts-Strogatz 1998
    r = nx.degree_assortativity_coefficient(G)   # Newman 2002
    H = float((deg ** 2).mean() / (deg.mean() ** 2))
    return dict(network=name, n=n, m=m,
                k_avg=round(k_avg, 2), k_max=int(deg.max()),
                C_clustering=round(C, 4),
                r_assortative=round(r, 4),
                H_degree=round(H, 4))


def main():
    ap, eds = load_real_data()
    graphs = build_layers_real(ap, eds)
    couple = coupling_weight_real(ap)
    nets = [
        ("Domestic passenger layer", graphs["dom"]),
        ("International passenger layer", graphs["int"]),
        ("Cargo layer", graphs["cargo"]),
        ("Aggregated network", aggregate_real(graphs)),
        ("Co-location coupled supra-graph", build_supra_real(graphs, couple)),
    ]
    rows = [topo_stats(G, name) for name, G in nets]
    df = pd.DataFrame(rows)
    out = os.path.join(BASE, "data", "results_real", "tbl1_network_stats.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
