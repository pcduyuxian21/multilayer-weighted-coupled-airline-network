# -*- coding: utf-8 -*-
"""
补算各传播参数点的全网平均最终感染比例 mean_sigma
------------------------------------------------
param_sensitivity_detail.csv 中保存的 top10_sigma 是「本文方法 Top-10 种子」的
平均覆盖率；而论文表 9 中的「平均最终感染比例」指的是全部 267 个中国机场作为
单种子时传播结果的均值（全网传播强度）。后者在原始 CSV 中未落盘，本脚本补算。

由于 mean_sigma 是网络属性、与对比方法无关，剔除 KS 后无需重算 τ，
本脚本只补 mean_sigma 一列并合并回明细表。
"""
import numpy as np
import pandas as pd
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import *

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{BASE}/data/results_real"


def tick(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


GRID = {
    "SI":  dict(model="SI",  gamma=None, runs=40,
                params=[0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.014, 0.020]),
    "SIR": dict(model="SIR", gamma=0.1,  runs=20,
                params=[0.002, 0.004, 0.006, 0.008, 0.012, 0.016, 0.020]),
    "IC":  dict(model="IC",  gamma=None, runs=20,
                params=[0.010, 0.020, 0.030, 0.050, 0.070, 0.100]),
}
# SIR 在论文中以 β/γ 表示，换算回 β = (β/γ) × γ
SIR_RATIO = [0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20]

tick("加载数据并构建超图...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
supra = build_supra_real(graphs, couple)
tick(f"超图 {len(supra)} 节点；评估节点 {len(china_nodes)} 个")

rows = []
for model, cfg in GRID.items():
    for p in cfg["params"]:
        sig = sigma_spreading(supra, china_nodes, model=cfg["model"],
                              beta=p, gamma=cfg["gamma"], runs=cfg["runs"],
                              T=25, seed_by_flow=True)
        ms = float(np.mean(list(sig.values())))
        key = p
        if model == "SIR":
            key = round(p / cfg["gamma"], 3)
        rows.append(dict(model=model, param=key, mean_sigma=ms))
        tick(f"  {model:3s} param={key:g}  mean_sigma={ms:.6f}")

ms_df = pd.DataFrame(rows)
ms_df.to_csv(f"{RES}/mean_sigma_by_param.csv", index=False, encoding="utf-8-sig")

det = pd.read_csv(f"{RES}/param_sensitivity_detail.csv", encoding="utf-8-sig")
# SIR 的 param 在明细表中以 β/γ 记，SI / IC 以 β 记，键名已一致
det = det.merge(ms_df, on=["model", "param"], how="left")
det.to_csv(f"{RES}/param_sensitivity_detail.csv", index=False, encoding="utf-8-sig")
tick("\n合并后明细表：")
tick(det.head(6).to_string(index=False))
tick("完成。")
