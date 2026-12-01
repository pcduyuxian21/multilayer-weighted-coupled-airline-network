# -*- coding: utf-8 -*-
"""论文 §5.7 超参数灵敏度分析 · **现行 11 方法 / 验证驱动 w3 口径** 重跑器。

背景（2026-09-20 作者指令「补跑真实数据后按实测改正文」）
----------------------------------------------------------
旧读数（`run_experiments_real.py` 的 2026-09-09 段落 + `param_sensitivity.*`）有
三处口径不一致，导致论文 §5.7 的「τ 均不低于 0.90」在现行口径下不成立：

  ① **扰动点未传 w3** → 退化为 CRITIC-auto（w3 ≈ [0.525, 0.263, 0.212]），
     而基准排序用的是验证驱动 w3 = [0.1, 0.1, 0.8]：两侧口径不同，故 τ 被人为压低。
  ② **ε 用旧的聚合图动态指标** `dynamic_indicators_real(G_agg, ...)`（3 项 S/R/H），
     而论文当前用的是超图 4 项 `multilayer_dynamic_indicators(supra, ...)`（S/R/E_drop/LCC_drop）。
  ③ 灵敏度只覆盖 η / ε / 层权重 λ，**缺 λ 之外的三维权重扰动**，且 CRITIC 扰动写错了 RNG 用法
     （每次循环重建 `default_rng(20260831)`，实际得到的是同一个数）。

本脚本的口径
------------
· 基准：topo(η=0.3) + F + dyn(ε=0.3)，`proposed_score(..., w3=W3)`，W3 = [0.1, 0.1, 0.8]
  （= 论文 §5.8 验证驱动的最优权重），基准排序 = 该配置下 OURS 的排名。
· 每个扰动点**只改被测参数**，其余全部与基准一致（w3 始终固定为 W3）。
· 输出 τ = Kendall(基准排序, 扰动后排序)，即「扰动是否改变最终排序格局」。
· CRITIC 扰动：对 **三维聚合权重 W3 各分量独立 ±20% 均匀扰动**，100 次随机实现（seed 20260831）。

产出
----
    数据/results_real/sensitivity_real.csv          η / ε / λ 三组逐点 τ
    数据/results_real/sensitivity_real_critic.csv   100 次三维权重扰动 τ
    数据/results_real/sensitivity_real_meta.json    口径元数据 + 派生读数
    图/figures_real/fig6_sensitivity_real.png       2×2 灵敏度面板（论文图 12）

运行：D:/Python/Python310/python.exe 实验材料/程序/run_sensitivity_real.py
"""
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, build_supra_real,
                          topo_indicators_real, func_indicators_real,
                          multilayer_dynamic_indicators, proposed_score, topsis)

BASE = os.path.dirname(CODE)                       # = 实验材料/
RES = os.path.join(BASE, "data", "results_real")
FIG = os.path.join(BASE, "figures", "png_real")
os.makedirs(FIG, exist_ok=True)

LOGP = os.path.join(RES, "sensitivity_real_run.log")
_fh = open(LOGP, "w", encoding="utf-8")


def tick(m):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), m)
    print(line, flush=True)
    _fh.write(line + "\n")
    _fh.flush()


def plot_tau(xe, ye, xp, yp, xl, yl, pert, outp):
    """2×2 灵敏度面板（论文图 12）。

    独立成函数，便于 `SENS_REPLOT=1` 只重绘图、不重跑仿真。
    ⚠ 文案里的连字符 `%` 必须写成 `%%`，否则会被当成格式符（本地踩过：
    `"±20% 扰动"` 抛 `ValueError: unsupported format character`）。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6))
    C = "#2c5f8a"
    ax = axes[0, 0]
    ax.plot(xe, ye, "o-", color="#c0392b")
    ax.axhline(0.95, color="#7f8c8d", ls=":", lw=1)
    ax.set_xlabel("耦合融合系数 η"); ax.set_ylabel("与基准排序的 Kendall τ")
    ax.set_title("(a) η 灵敏度（τ 最小 %.4f）" % ye.min()); ax.grid(alpha=0.3)
    ax = axes[0, 1]
    ax.plot(xp, yp, "s-", color=C)
    ax.axhline(0.95, color="#7f8c8d", ls=":", lw=1)
    ax.set_xlabel("容量冗余系数 ε"); ax.set_ylabel("与基准排序的 Kendall τ")
    ax.set_title("(b) ε 灵敏度（τ 最小 %.4f）" % yp.min()); ax.grid(alpha=0.3)
    ax = axes[1, 0]
    ax.hist(pert, bins=20, color=C, alpha=0.85)
    ax.axvline(pert.mean(), color="#c0392b", ls="--", label="均值 = %.4f" % pert.mean())
    ax.set_xlabel("与基准排序的 Kendall τ"); ax.set_ylabel("频次")
    ax.set_title("(c) 三维聚合权重 w3 各分量 ±20%% 扰动（%d 次）" % N_PERT)
    ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1, 1]
    ax.plot(xl, yl, "^-", color="#8e44ad")
    ax.axhline(0.95, color="#7f8c8d", ls=":", lw=1)
    ax.set_xlabel("货-客当量换算系数 λ_c"); ax.set_ylabel("与基准排序的 Kendall τ")
    ax.set_title("(d) λ_c 灵敏度（τ 最小 %.4f）" % yl.min()); ax.grid(alpha=0.3)
    fig.suptitle("超参数灵敏度分析（真实网络，11 方法，三维权重固定为 w3 = [0.1, 0.1, 0.8]）",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(outp, dpi=200)
    plt.close(fig)


def _series(df, p):
    d = df[df["param"] == p].sort_values("value")
    return d["value"].values, d["tau"].values


W3 = [0.1, 0.1, 0.8]                  # 论文 §5.8 验证驱动的三维聚合权重
ETA_BASE = 0.3
EPS_BASE = 0.3
LAM_BASE = 10.0
ETAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
EPSILONS = [0.1, 0.2, 0.3, 0.4, 0.5]
LAMBDAS = [5.0, 7.5, 10.0, 12.5, 15.0]
N_PERT = 100
SEED_PERT = 20260831
DYN_SUB = ["S", "R", "E_drop", "LCC_drop"]

# ---------------------------------------------------------------- 只重绘入口
# 仿真约 52 min（ε 每点 8–11 min）。改图面样式时无需重跑：
#     SENS_REPLOT=1 python run_sensitivity_real.py
if os.environ.get("SENS_REPLOT") == "1":
    tick("SENS_REPLOT=1：只重绘图 12，不重跑仿真")
    _df = pd.read_csv(os.path.join(RES, "sensitivity_real.csv"), encoding="utf-8-sig")
    _m = json.load(open(os.path.join(RES, "sensitivity_real_meta.json"), encoding="utf-8"))
    _pert = pd.read_csv(os.path.join(RES, "sensitivity_real_critic.csv"),
                        encoding="utf-8-sig")["tau"].values
    assert len(_pert) == _m["n_pert"], "critic 逐次文件行数与 meta 不一致"
    assert len(_df[_df["param"] == "eta"]) == len(ETAS)
    assert len(_df[_df["param"] == "epsilon"]) == len(EPSILONS)
    assert len(_df[_df["param"] == "lambda_cargo"]) == len(LAMBDAS)
    _outp = os.path.join(FIG, "fig6_sensitivity_real.png")
    plot_tau(*_series(_df, "eta"), *_series(_df, "epsilon"),
             *_series(_df, "lambda_cargo"), _pert, _outp)
    tick("已重写 %s" % _outp)
    _fh.close()
    sys.exit(0)

t0 = time.time()

try:
    tick("建网 ...")
    ap, eds = load_real_data()
    graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
    couple = coupling_weight_real(ap, mode="prior")
    omega = layer_weights_real(ap, lambda_cargo=LAM_BASE)
    supra = build_supra_real(graphs, couple)
    tick("网络 %d 节点；超图 %d 节点 / %d 边" % (len(ap), len(supra), supra.number_of_edges()))

    tick("基准配置（η=%.1f, ε=%.1f, λ_c=%.1f, w3=%s）..." % (ETA_BASE, EPS_BASE, LAM_BASE, W3))
    topo, _ = topo_indicators_real(graphs, couple, omega, eta=ETA_BASE)
    F = func_indicators_real(ap, graphs)
    dfull_base = multilayer_dynamic_indicators(supra, tol=EPS_BASE)
    dB = {k: v for k, v in dfull_base.items() if k in DYN_SUB}
    assert set(dB) == set(DYN_SUB), "动态指标子集不全：%s" % sorted(dB)
    score_ours, detail = proposed_score(topo, F, dB, w3=W3)
    base_rank = score_ours.rank(ascending=False)
    tick("基准动态维度：%s" % ", ".join("%s∈[%.4g, %.4g]" % (k, min(v.values()), max(v.values()))
                                        for k, v in dB.items()))

    def tau_of(sc):
        return float(kendalltau(base_rank, sc.rank(ascending=False)).statistic)

    # ------------------------------------------------------------ η
    tick("=== η 灵敏度（拓扑跨层耦合融合系数）===")
    rows = []
    for e in ETAS:
        tp, _ = topo_indicators_real(graphs, couple, omega, eta=e)
        sc, _ = proposed_score(tp, F, dB, w3=W3)
        v = 1.0 if abs(e - ETA_BASE) < 1e-12 else tau_of(sc)
        rows.append(("eta", e, v))
        tick("   eta=%.1f tau=%.4f" % (e, v))

    # ------------------------------------------------------------ ε
    tick("=== ε 灵敏度（容量冗余系数；每点约 8 min）===")
    for eps in EPSILONS:
        if abs(eps - EPS_BASE) < 1e-12:
            rows.append(("epsilon", eps, 1.0))
            tick("   eps=%.1f tau=1.0000（基准，定义值）" % eps)
            continue
        dfull = multilayer_dynamic_indicators(supra, tol=eps)
        dd = {k: v for k, v in dfull.items() if k in DYN_SUB}
        sc, _ = proposed_score(topo, F, dd, w3=W3)
        rows.append(("epsilon", eps, tau_of(sc)))
        tick("   eps=%.1f tau=%.4f" % (eps, rows[-1][2]))
        pd.DataFrame(rows, columns=["param", "value", "tau"]).to_csv(
            os.path.join(RES, "sensitivity_real.csv"), index=False,
            encoding="utf-8-sig", float_format="%.6f")

    # ------------------------------------------------------------ CRITIC：三维权重 ±20%
    tick("=== 三维聚合权重 w3 ±20%% 扰动（%d 次）===" % N_PERT)
    rng = np.random.default_rng(SEED_PERT)
    Mm = np.column_stack([detail["t"], detail["f"], detail["d"]])
    pert = []
    for i in range(N_PERT):
        w3v = np.asarray(W3, dtype=float) * rng.uniform(0.8, 1.2, 3)
        w3v = w3v / w3v.sum()
        sc = pd.Series(topsis(Mm, w3v), index=score_ours.index)
        pert.append(tau_of(sc))
    pert = np.asarray(pert, dtype=float)
    pd.DataFrame({"tau": pert}).to_csv(
        os.path.join(RES, "sensitivity_real_critic.csv"), index=False,
        encoding="utf-8-sig", float_format="%.6f")
    tick("   CRITIC 均值=%.4f 最小=%.4f 最大=%.4f 中位=%.4f"
         % (pert.mean(), pert.min(), pert.max(), np.median(pert)))

    # ------------------------------------------------------------ λ_c
    tick("=== 层权重 λ_c（货-客当量换算系数）灵敏度 ===")
    for lam in LAMBDAS:
        if abs(lam - LAM_BASE) < 1e-12:
            rows.append(("lambda_cargo", lam, 1.0))
            tick("   lambda=%.1f tau=1.0000（基准，定义值）" % lam)
            continue
        om = layer_weights_real(ap, lambda_cargo=lam)
        tp, _ = topo_indicators_real(graphs, couple, om, eta=ETA_BASE)
        sc, _ = proposed_score(tp, F, dB, w3=W3)
        rows.append(("lambda_cargo", lam, tau_of(sc)))
        tick("   lambda=%.1f tau=%.4f" % (lam, rows[-1][2]))

    # ------------------------------------------------------------ 落盘 + 出图
    df = pd.DataFrame(rows, columns=["param", "value", "tau"])
    df.to_csv(os.path.join(RES, "sensitivity_real.csv"), index=False,
              encoding="utf-8-sig", float_format="%.6f")

    xe, ye = _series(df, "eta")
    xp, yp = _series(df, "epsilon")
    xl, yl = _series(df, "lambda_cargo")

    meta = {
        "experiment": "论文 §5.7 超参数灵敏度（现行 11 方法 / 验证驱动 w3 口径）",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "w3": W3, "eta_base": ETA_BASE, "eps_base": EPS_BASE, "lambda_cargo_base": LAM_BASE,
        "dynamic_subset": DYN_SUB,
        "n_pert": N_PERT, "seed_pert": SEED_PERT,
        "tau_definition": "Kendall(基准排序, 扰动后排序)；基准排序 = 该配置下 OURS 排名",
        "eta": {"values": [float(v) for v in xe], "tau": [float(v) for v in ye],
                "min": float(ye.min())},
        "epsilon": {"values": [float(v) for v in xp], "tau": [float(v) for v in yp],
                    "min": float(yp.min()), "min_at": float(xp[int(np.argmin(yp))])},
        "lambda_cargo": {"values": [float(v) for v in xl], "tau": [float(v) for v in yl],
                         "min": float(yl.min())},
        "critic_pert": {"mean": float(pert.mean()), "min": float(pert.min()),
                        "max": float(pert.max()), "median": float(np.median(pert)),
                        "p_ge_0_99": float((pert >= 0.99).mean()),
                        "p_ge_0_98": float((pert >= 0.98).mean())},
        "note": "每个扰动点只改被测参数，三维权重固定为 W3=[0.1,0.1,0.8]；"
                "被测参数取基准值时 τ≡1（定义值，不参与取值范围表述）。",
    }
    with open(os.path.join(RES, "sensitivity_real_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    outp = os.path.join(FIG, "fig6_sensitivity_real.png")
    plot_tau(xe, ye, xp, yp, xl, yl, pert, outp)

    tick("=" * 60)
    tick("η       : " + "  ".join("%.1f→%.4f" % (a, b) for a, b in zip(xe, ye)))
    tick("ε       : " + "  ".join("%.1f→%.4f" % (a, b) for a, b in zip(xp, yp)))
    tick("λ_c     : " + "  ".join("%.1f→%.4f" % (a, b) for a, b in zip(xl, yl)))
    tick("三维权重 ±20%%: 均值 %.4f  区间 [%.4f, %.4f]  P(τ≥0.99)=%.2f"
         % (pert.mean(), pert.min(), pert.max(), (pert >= 0.99).mean()))
    tick("已写出 sensitivity_real.csv / sensitivity_real_critic.csv / "
         "sensitivity_real_meta.json / %s" % os.path.basename(outp))
    tick("DONE 用时 %.0fs" % (time.time() - t0))
except Exception:
    tick("!!! EXCEPTION !!!")
    _fh.write(traceback.format_exc() + "\n")
    _fh.flush()
    raise
