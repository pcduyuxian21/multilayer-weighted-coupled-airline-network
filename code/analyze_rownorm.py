# -*- coding: utf-8 -*-
"""
行归一化传播实验 vs 既有边权归一化口径 —— 对照分析
产出（写入 results_rownorm/）：
  - compare_old_vs_rownorm.csv  11 方法 τ 与位次对照
  - sigma_diagnostics_compare.csv  σ 区分度对照
  - report_rownorm.md            结论报告
"""
import os, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "data", "results_real")
OUT = os.path.join(BASE, "_历史归档", "results_rownorm")

old = pd.read_csv(os.path.join(RES, "sigma_real.csv"), encoding="utf-8-sig", index_col=0)[["SI", "SIR", "IC"]]
new = pd.read_csv(os.path.join(OUT, "sigma_rownorm.csv"), encoding="utf-8-sig", index_col=0)[["SI", "SIR", "IC"]]
tau_old = pd.read_csv(os.path.join(RES, "tau_vs_sigma_real.csv"), encoding="utf-8-sig", index_col=0)[["SI", "SIR", "IC"]]
tau_new = pd.read_csv(os.path.join(OUT, "tau_vs_sigma_rownorm.csv"), encoding="utf-8-sig", index_col=0)[["SI", "SIR", "IC"]]

common = old.index.intersection(new.index)
old, new = old.loc[common], new.loc[common]

# ---- σ 区分度对照
rows = []
for tag, df in [("旧口径(w/w_max)", old), ("新口径(行归一)", new)]:
    for c in ["SI", "SIR", "IC"]:
        s = df[c]
        rows.append({"口径": tag, "模型": c, "均值": s.mean(), "标准差": s.std(),
                     "变异系数": s.std() / max(abs(s.mean()), 1e-12),
                     "最小值": s.min(), "Q25": s.quantile(.25), "中位数": s.median(),
                     "Q75": s.quantile(.75), "最大值": s.max(),
                     "IQR": s.quantile(.75) - s.quantile(.25),
                     "IQR/均值": (s.quantile(.75) - s.quantile(.25)) / max(abs(s.mean()), 1e-12),
                     "唯一值数": s.nunique()})
diag = pd.DataFrame(rows)
diag.to_csv(os.path.join(OUT, "sigma_diagnostics_compare.csv"), index=False, encoding="utf-8-sig")

# ---- τ 与位次对照
recs = []
for m in tau_new.index:
    r = {"方法": m}
    for c in ["SI", "SIR", "IC"]:
        r[f"τ旧_{c}"] = tau_old.loc[m, c]
        r[f"τ新_{c}"] = tau_new.loc[m, c]
        r[f"位次旧_{c}"] = int(tau_old[c].rank(ascending=False)[m])
        r[f"位次新_{c}"] = int(tau_new[c].rank(ascending=False)[m])
    recs.append(r)
cmp = pd.DataFrame(recs)
cmp.to_csv(os.path.join(OUT, "compare_old_vs_rownorm.csv"), index=False, encoding="utf-8-sig",
           float_format="%.4f")

# ---- 报告（UTF-8 落盘，避免控制台编码问题）
def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, bool):
                cells.append(str(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(float(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


L = []
L.append("# 行归一化传播口径 vs 既有边权归一化口径 —— 对照结果\n")
L.append(f"样本：{len(common)} 个中国机场；传播模型：SI / SIR / IC；β0 = 1.0\n")
L.append(f"旧口径：β_ij = β0·w_ij/w_max（全超图最大边权归一化）\n")
L.append(f"新口径：层内 β_ij = β0·w_ij/Σ_k w_ik（分母仅层内出边权）；层间共址边 β_ij = β0·w_ij\n")

L.append("\n## 一、σ 区分度对照（决定 τ 是否可信）\n")
L.append(md_table(diag.round(4)))

L.append("\n\n## 二、Kendall τ 对照（按新口径位次排序）\n")
for c in ["SI", "SIR", "IC"]:
    t = cmp[["方法", f"τ旧_{c}", f"位次旧_{c}", f"τ新_{c}", f"位次新_{c}"]].copy()
    t.columns = ["方法", "τ_旧", "位次_旧", "τ_新", "位次_新"]
    t = t.sort_values("τ_新", ascending=False)
    L.append(f"\n### {c}\n")
    L.append(md_table(t.round(4)))

L.append("\n\n## 三、位次变化（旧→新）\n")
L.append("| 方法 | SI | SIR | IC |")
L.append("|---|---|---|---|")
for m in ["OURS", "DC", "WKS", "EC", "FTOPSIS", "DCC", "PR", "BC", "CC", "PC", "EDCC"]:
    if m not in cmp["方法"].values:
        continue
    row = cmp[cmp["方法"] == m].iloc[0]
    L.append("| " + m + " | " + " | ".join(
        f"{int(row[f'位次旧_{c}'])}→{int(row[f'位次新_{c}'])}" for c in ["SI", "SIR", "IC"]) + " |")

L.append("\n\n## 四、β0 敏感性（新口径）\n")
scan = pd.read_csv(os.path.join(OUT, "beta0_scan_rownorm.csv"), encoding="utf-8-sig")
L.append(md_table(scan))

txt = "\n".join(L)
with open(os.path.join(OUT, "report_rownorm.md"), "w", encoding="utf-8") as f:
    f.write(txt)
print(txt)

with open(os.path.join(OUT, "sigma_mean_old.json"), "w", encoding="utf-8") as f:
    json.dump({c: float(old[c].mean()) for c in old.columns}, f)
print("\nDONE")
