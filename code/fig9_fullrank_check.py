# -*- coding: utf-8 -*-
"""复算图 9 的"全 rank 单调性 tau"（逐方法 × 三个切面），口径与 plot_fig9_paperstyle.py 完全一致：
   F_m(K) = cumsum(F_i(t=10), i in topK_m)/K ，排序由 scores_real_unified.csv 决定，
   F_i 取自 curves_beta0.10.csv（与 figF9PS_2x2.png 同源）。
切面定义与 run_fig9_topk.py 一致：CN267 = 全部中国机场；CN_INT / CN_CARGO = 中国机场中
分别属于国际客运层 / 货运层者。
只读，不改任何文件。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(BASE, "code")
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "data", "results_fig3_fig9")
sys.path.insert(0, CODE)

M9 = json.load(open(os.path.join(OUT, "meta_fig9.json"), encoding="utf-8"))
METHODS = M9["methods"]
N = M9["n_supra"]
print("methods(%d): %s" % (len(METHODS), METHODS), "N =", N)

scores = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0)

from methods_real import load_real_data
ap, _ = load_real_data()
sub = ap[ap.is_china == 1]
SCOPES = {
    "CN267": sub.index.tolist(),
    "CN_INT": sub.index[sub.in_int == 1].tolist(),
    "CN_CARGO": sub.index[sub.in_cargo == 1].tolist(),
}
print("scopes:", {k: len(v) for k, v in SCOPES.items()})

cdf = pd.read_csv(os.path.join(OUT, "curves_beta0.10.csv"), index_col=0)
cdf.columns = ["t%d" % t for t in range(cdf.shape[1])]
F10 = {c: float(v) * N for c, v in cdf["t10"].items()}


def curve_for(m, nodes):
    v = scores.loc[nodes, m].values.astype(float)
    ok = np.isfinite(v)
    nd = [c for c, o in zip(nodes, ok) if o]
    f = np.asarray([F10[c] for c in nd], float)
    order = np.argsort(-v[ok], kind="mergesort")
    fs = f[order]
    K = np.arange(1, len(fs) + 1)
    return K, np.cumsum(fs) / K


for sc, nodes in SCOPES.items():
    rows = []
    for m in METHODS:
        K, Fk = curve_for(m, nodes)
        rows.append({"method": m, "tau_fullrank": kendalltau(K, Fk).statistic,
                     "F1": Fk[0], "F10": Fk[9], "F30": Fk[29]})
    df = pd.DataFrame(rows)
    df["rk_tau_asc"] = df["tau_fullrank"].rank(ascending=True, method="min").astype(int)
    df["rkF30"] = df["F30"].rank(ascending=False, method="min").astype(int)
    df = df.sort_values("tau_fullrank")
    print("\n===== scope = %s (n=%d) =====" % (sc, len(nodes)))
    print(df.to_string(index=False, float_format=lambda x: "%.4f" % x))
    o = df[df.method == "OURS"].iloc[0]
    print("OURS: tau=%.4f  由小到大名次=%d/%d ; F30=%.1f 名次=%d"
          % (float(o.tau_fullrank), int(o.rk_tau_asc), len(METHODS),
             float(o.F30), int(o.rkF30)))
