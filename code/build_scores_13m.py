# -*- coding: utf-8 -*-
"""
13 方法口径得分表构建（探索用，不写入交付树）
=====================================================================================
作者 2026-09-18 指令：
    “实验对比基线方法为全部方法（DC、BC、CC、EC、PR、WKS、EDCC、PC、MVC、DCC、MC、FTOPSIS）。”
    → 即恢复 2026-09-09 曾使用过的 **12 基线 / 13 方法** 口径，把 2026-09-17 被 PC 取代的
      MVC（模块度活力）、2026-09-18 退役的 EDCC（有效距离接近中心性）、以及一同精简掉的
      MC（M-centrality，核分解类）三者重新纳入对比。

口径设计（关键：保证与交付树当前 10 方法口径**可对齐**）
    · 建网（load_real_data / build_layers_real / coupling_weight_real / layer_weights_real /
      aggregate_real / build_supra_real）**逐字沿用交付树当前版本**，即
      `paper_output_unified_noPC_MC/code/methods_real.py` 的副本（本目录 methods_real.py）；
    · OURS 与 9 个现有基线（DC/BC/CC/EC/PR/WKS/PC/DCC/FTOPSIS）**直接取交付树当前
      scores_real_unified.csv**（那是论文正文的权威读数），不做重算；
    · 新增的 EDCC / MVC / MC 三者，用 `methods_real_13m_ref.py`
      （= 2026-09-09 的 13 方法版 methods_real.py）的 `baselines_real(G_agg)` 在**同一个
      G_agg 上现算**。两版 methods_real 的差异经 diff 确认**只存在于 baselines_real 函数体内**
      （EDCC/MVC/MC 三块被删除），建网与工具函数逐字一致，故可安全混用。

为什么这样做而不直接抄历史 scores_real_unified.csv
    · 历史文件是 2026-09-09 的，虽然实测 9 个共有基线与其**逐位相同**（max|Δ| ≤ 1.7e-12），
      但 OURS 列可能来自更早的参数轮次；现算 + 交叉核对才能保证"三新基线 = 同网同代码"。
    · 本脚本会同时输出三重校验，任一不符即报错退出。

产出（_explore_13m/results_real/）
    scores_real_13m.csv                      13 列得分表（OURS + 12 基线），行序与 G_agg 一致
    unified_baseline_config_13m.json         13 方法口径的基线配置（供仿真脚本读取）
    verify_scores_13m.json                   三重校验结果与关键统计

运行：D:/Python/Python310/python.exe code/build_scores_13m.py
"""
import os
import sys
import json
import importlib.util

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(CODE)                    # 实验材料
RES = os.path.join(BASE, "data", "results_real")
sys.path.insert(0, CODE)

from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, aggregate_real, build_supra_real,
                          baselines_real)


def load_ref_module():
    """以独立模块名加载 13 方法参照版 methods_real（避免与当前版同名冲突）。"""
    p = os.path.join(CODE, "methods_real_13m_ref.py")
    spec = importlib.util.spec_from_file_location("methods_real_13m_ref", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 口径定义
PAIRS = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "PC", "MVC", "DCC", "MC", "FTOPSIS"]
NEW3 = ["EDCC", "MVC", "MC"]
CUR9 = ["DC", "BC", "CC", "EC", "PR", "WKS", "PC", "DCC", "FTOPSIS"]
CATEGORY = {
    "DC": "度类", "BC": "路径类", "CC": "路径类",
    "EC": "特征向量类", "PR": "特征向量类",
    "WKS": "核分解类", "MC": "核分解类",
    "EDCC": "路径类（有效距离）",
    "PC": "社区类", "MVC": "社区类",
    "DCC": "局部结构异质性", "FTOPSIS": "多属性决策类",
}

print("=" * 92)
print("构建 13 方法口径得分表（探索用）")
print("=" * 92)

# ---------------------------------------------------------------- 建网（与交付树当前版本一致）
print("[1/4] 加载真实数据并构建聚合网络 ...")
ap, eds = load_real_data()
china_nodes = ap[ap.is_china == 1].index.tolist()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
G_agg = aggregate_real(graphs)
supra = build_supra_real(graphs, couple)
nodes = list(G_agg.nodes())
print("      聚合网络：%d 节点 / %d 边；超图：%d 节点 / %d 边；中国机场 %d 个"
      % (len(G_agg), G_agg.number_of_edges(), len(supra), supra.number_of_edges(),
         len(china_nodes)))

# ---------------------------------------------------------------- 现算 12 基线
print("[2/4] 现算 12 个基线（当前版 9 个 + 参照版补齐 EDCC/MVC/MC）...")
cur = baselines_real(G_agg)
mr_ref = load_ref_module()
ref = mr_ref.baselines_real(G_agg)
print("      当前版产出：%s" % ", ".join(sorted(cur)))
print("      参照版产出：%s" % ", ".join(sorted(ref)))
missing = [m for m in PAIRS if m not in ref]
assert not missing, "参照版 baselines_real 缺少基线：%s" % missing

# ---------------------------------------------------------------- 三重校验
print("[3/4] 三重校验 ...")
scores_cur = pd.read_csv(os.path.join(RES, "scores_real_unified.csv"), index_col=0).reindex(nodes)
scores_hist = pd.read_csv(os.path.join(RES, "scores_real_unified_hist13m.csv"), index_col=0).reindex(nodes)

verify = {"checks": []}


def _chk(tag, ok, detail):
    verify["checks"].append({"check": tag, "pass": bool(ok), "detail": detail})
    print("      [%s] %s —— %s" % ("PASS" if ok else "**FAIL**", tag, detail))
    return ok


def _diff(a, b):
    """返回 (最大绝对差, 最大相对差)。MC 的取值量级可达 1e7（delta_D 公式带平方项），
    故一致性判定必须用**相对容差**，否则纯浮点噪声（~1e-16 相对量级）会被误判为失败。"""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    da = float(np.max(np.abs(a - b))) if a.size else 0.0
    scale = np.maximum(np.abs(a), np.abs(b))
    dr = float(np.max(np.where(scale > 0, np.abs(a - b) / np.where(scale > 0, scale, 1), 0.0))) \
        if a.size else 0.0
    return da, dr


RTOL = 1e-9


def _cmp(tag, a, b):
    da, dr = _diff(a, b)
    ok = dr <= RTOL
    return _chk(tag, ok, "max|Δ| = %.3e，max 相对差 = %.3e（容差 %.0e）" % (da, dr, RTOL))


allok = True

# 校验①：当前版现算 9 基线 == 交付树当前 scores_real_unified.csv
for m in CUR9:
    allok &= _cmp("①现算 vs 当前CSV :: %s" % m,
                  [cur[m][n] for n in nodes], scores_cur[m].values)

# 校验②：参照版现算的 9 个共有基线 == 交付树当前 CSV（证明两版在共有部分一致）
for m in CUR9:
    allok &= _cmp("②参照版 vs 当前CSV :: %s" % m,
                  [ref[m][n] for n in nodes], scores_cur[m].values)

# 校验③：参照版现算的三新基线 == 2026-09-09 历史 13 方法 CSV
for m in NEW3:
    da, dr = _diff([ref[m][n] for n in nodes], scores_hist[m].values)
    ok = dr <= RTOL
    allok &= _chk("③参照版 vs 历史13mCSV :: %s" % m, ok,
                  "max|Δ| = %.3e，max 相对差 = %.3e（历史范围 %.4g–%.4g / 现算 %.4g–%.4g）"
                  % (da, dr, float(np.nanmin(scores_hist[m])), float(np.nanmax(scores_hist[m])),
                     float(min(ref[m][n] for n in nodes)), float(max(ref[m][n] for n in nodes))))

assert allok, "三重校验未全部通过，已中止（不产出得分表）"

# ---------------------------------------------------------------- 组装并落盘
print("[4/4] 组装 13 方法得分表并落盘 ...")
ours = pd.read_csv(os.path.join(RES, "scores_real.csv"), index_col=0) \
    if os.path.exists(os.path.join(RES, "scores_real.csv")) else None
if ours is None or "OURS" not in ours.columns:
    # 探索树未复制 scores_real.csv，则直接复用当前 CSVI 的 OURS 列
    ours_col = scores_cur["OURS"]
    ours_src = "交付树 scores_real_unified.csv 的 OURS 列"
else:
    ours_col = ours["OURS"].reindex(nodes)
    ours_src = "scores_real.csv 的 OURS 列"

S = pd.DataFrame({"OURS": ours_col.values}, index=nodes)
for m in PAIRS:
    if m in cur:
        S[m] = [cur[m][n] for n in nodes]
    else:
        S[m] = [ref[m][n] for n in nodes]
S.index.name = "airport"
S.to_csv(os.path.join(RES, "scores_real_13m.csv"), encoding="utf-8-sig",
         float_format="%.12g")

cfg = {
    "all_baselines": PAIRS,
    "main_baselines": PAIRS,
    "appendix_baselines": [],
    "category": CATEGORY,
    "method_count": {"all": len(PAIRS), "main": len(PAIRS), "appendix": 0},
    "total_methods": len(PAIRS) + 1,
    "_note": ("探索口径（作者 2026-09-18 指令）：恢复全部 12 个基线 —— DC/BC/CC/EC/PR/WKS/"
              "EDCC/PC/MVC/DCC/MC/FTOPSIS，与本文方法合计 13 种。EDCC（有效距离接近中心性）、"
              "MVC（模块度活力）为此前两轮已退役基线，MC（M-centrality）为同批精简基线，"
              "本轮按作者指令一并恢复。本表仅供实验对比，论文正文口径仍为 10 方法。"),
}
with open(os.path.join(RES, "unified_baseline_config_13m.json"), "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)

# 统计：各方法 Top-10 与两两重合
rank_df = S.rank(ascending=False, method="average").reindex(china_nodes)


def order_topk(m, k=10):
    return (rank_df[[m]].assign(_code=rank_df.index)
            .sort_values([m, "_code"], kind="mergesort").head(k).index.tolist())


TOPK = {m: order_topk(m) for m in ["OURS"] + PAIRS}
print()
print("=" * 92)
print("各方法 Top-10（表内得分排序 + 秩升序、并列按四字码字母序断路）")
print("  %-8s %s" % ("OURS", " ".join(TOPK["OURS"])))
for m in PAIRS:
    ov = len(set(TOPK[m]) & set(TOPK["OURS"]))
    print("  %-8s %s   与本文重合 %2d/10" % (m, " ".join(TOPK[m]), ov))
print()
print("差异节点（对称差）与源数 k = 10 − 重合：")
for m in PAIRS:
    d_o = sorted(set(TOPK["OURS"]) - set(TOPK[m]))
    d_b = sorted(set(TOPK[m]) - set(TOPK["OURS"]))
    print("  %-8s k=%d   本文独有 %-28s 基线独有 %s"
          % (m, len(d_o), ",".join(d_o) or "—", ",".join(d_b) or "—"))

verify["ours_source"] = ours_src
verify["n_methods"] = len(PAIRS) + 1
verify["all_pass"] = bool(allok)
verify["topk"] = {m: TOPK[m] for m in TOPK}
with open(os.path.join(RES, "verify_scores_13m.json"), "w", encoding="utf-8") as f:
    json.dump(verify, f, ensure_ascii=False, indent=2)

print()
print("已写出：scores_real_13m.csv（%d 行 × %d 列）/ unified_baseline_config_13m.json / "
      "verify_scores_13m.json" % S.shape)
print("DONE")
