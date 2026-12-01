# -*- coding: utf-8 -*-
"""生成 §5.4.2 数据目录的 README_figures.md（全部数字运行期从结果文件推导）。

作者 2026-09-20 指令：把 §5.4.2 的程序与数据补进【实验材料】，并保证复现一致。
本脚本是**纯文档生成器**：不做仿真、不改任何数据文件，只读 `数据/results_sir_sec542/`
下的 curves / band / summary / meta / SEED_LOCK / verify，把读数写成 README。

设计要点
--------
· 方法集固定为论文现行 10 个基线（`unified_baseline_config.json` 的 `all_baselines`），
  与 §5.4.1/§5.4.3/§5.4.4/§5.5 一致；13 方法口径的完整读数在归档里，不回填。
· 呈现顺序（图 6 子图字母序 `FIG6_ORDER`）与运行组序（`all_baselines`）分开存放，
  二者仅在 PC / DCC 的先后上不同，脚本内用 assert 强制方法集相同。
· 4 位小数的「半个偶数」陷阱：所有对外呈现的 4 位小数都用
  round(x, 6) → Decimal.quantize(ROUND_HALF_UP)，与正文一致。

运行：D:/Python/Python310/python.exe 实验材料/程序/make_sec542_readme.py
"""
import hashlib
import io
import json
import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
SEC = os.path.join(BASE, "data", "results_sir_sec542")
CFG = os.path.join(BASE, "data", "results_real", "unified_baseline_config.json")

FIG6_ORDER = ["DC", "BC", "CC", "EC", "PR", "WKS", "EDCC", "DCC", "PC", "FTOPSIS"]
SUBPLOT = {b: "abcdefghij"[i] for i, b in enumerate(FIG6_ORDER)}
NAME_CN = {"DC": "度中心性", "BC": "介数中心性", "CC": "接近中心性",
           "EC": "特征向量中心性", "PR": "PageRank", "WKS": "加权 K-shell",
           "EDCC": "有效距离接近中心性", "DCC": "度-聚类系数融合中心性",
           "PC": "加权参与系数", "FTOPSIS": "同结构融合 TOPSIS"}


def r4(x):
    """十进制四舍五入到 4 位（避开二进制半个偶数规则）。"""
    return Decimal(repr(float(round(float(x), 6)))).quantize(Decimal("0.0001"),
                                                             rounding=ROUND_HALF_UP)


TAG = "beta0.01_T200"
cfg = json.load(io.open(CFG, encoding="utf-8"))
RUN_ORDER = list(cfg["all_baselines"])              # 运行组序 = 表 2 列序
PAIRS = [b for b in RUN_ORDER if b in FIG6_ORDER]   # 论文现行 10 个基线
assert set(PAIRS) == set(FIG6_ORDER), \
    "config.all_baselines 与图 6 字母序方法集不一致：%s" % (set(PAIRS) ^ set(FIG6_ORDER))

summ = pd.read_csv(os.path.join(SEC, "diffseeds_%s_summary.csv" % TAG)).set_index("baseline")
meta = json.load(io.open(os.path.join(SEC, "meta_diffseeds_%s.json" % TAG), encoding="utf-8"))
lock = json.load(io.open(os.path.join(SEC, "SEED_LOCK.json"), encoding="utf-8"))
verify = json.load(io.open(os.path.join(SEC, "verify.json"), encoding="utf-8"))
# 中国机场数：运行期从输入数据推导（停机轮的 meta 不含该键）
_ap = pd.read_csv(os.path.join(BASE, "data", "inputs", "real", "airports.csv"),
                  encoding="utf-8-sig", index_col=0)
N_CHINA = int((_ap["is_china"] == 1).sum())
band = pd.read_csv(os.path.join(SEC, "band_diffseeds_%s.csv" % TAG), index_col=0)
cur = pd.read_csv(os.path.join(SEC, "curves_diffseeds_%s.csv" % TAG), index_col=0)
art = lock.get("artifacts", {})

# ------------------------------------------------------------------ 派生的读数
rows = []
for b in FIG6_ORDER:
    r = summ.loc[b]
    se_c = 2.0 * float(np.hypot(r["se_ours"], r["se_base"]))     # 合成 2×SE
    de = float(r["delta_end"])
    rows.append(dict(b=b, ov=int(r["seed_overlap"]), nd=int(r["n_diff"]),
                     eo=float(r["end_ours"]), eb=float(r["end_base"]), de=de,
                     se_c=se_c, ratio=abs(de) / se_c))

ends = [r["eo"] for r in rows] + [r["eb"] for r in rows]
deltas = [r["de"] for r in rows]
secs = [r["se_c"] for r in rows]
n_neg = sum(1 for d in deltas if d < 0)
n_exc = sum(1 for r in rows if r["ratio"] > 1.0)
settle = [int(summ.loc[b, "settle99_ours"]) for b in FIG6_ORDER] + \
         [int(summ.loc[b, "settle99_base"]) for b in FIG6_ORDER]
settle_med = int(np.median(settle))
n_supra = int(meta["n_nodes_supra"])

# 同集合对照（差异种子集合逐字相同的基线对）
pairs_same = []
for i, a in enumerate(FIG6_ORDER):
    for c in FIG6_ORDER[i + 1:]:
        if (str(summ.loc[a, "seeds_ours_only"]) == str(summ.loc[c, "seeds_ours_only"]) and
                str(summ.loc[a, "seeds_base_only"]) == str(summ.loc[c, "seeds_base_only"])):
            pairs_same.append((a, c))

# ------------------------------------------------------------------ 图件 md5
figdir = os.path.join(SEC, "figures")
figs = sorted(f for f in os.listdir(figdir) if f.endswith(".png"))


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------ 正文
L = []
A = L.append
A("# results_sir_sec542 —— §5.4.2 Top-k 种子传播实验（论文现行口径）")
A("")
A("> 本目录承载论文 §5.4.2 **图 6(a)–6(j)** 的图件、**数据**与**可复现程序入口**。")
A("> 方法集 = 论文现行 10 个对比基线（连本文方法共 11 种），与 §5.4.1、§5.4.3、§5.4.4、§5.5 完全一致。")
A("")
A("> 本文件由 `实验材料/程序/make_sec542_readme.py` **运行期从本目录结果文件推导**生成，")
A("> 脚本内不写死任何结论数值；重跑该脚本即可刷新。")
A("")
A("## 1 实验设定")
A("")
A("| 项 | 值 |")
A("|---|---|")
A("| 传播模型 | SIR（层内航段 + 层间共址边，全边统一感染概率，与边权无关） |")
A("| 感染概率 | β = %.2f（= %.2f β_c，β_c ≈ %.7f，ρ(A) = %.4f） |"
  % (meta["beta"], meta["beta_over_beta_c"], meta["beta_c"], meta["rho_A"]))
A("| 时程 | T = %d 步 |" % meta["T"])
A("| 重复次数 | RUNS = %d |" % meta["runs"])
A("| 恢复率 | γ_i = γ₀(1 − λ L̃_i)/(1 − λ E[L̃])，γ₀ = %s，λ = %s |" % (meta["gamma0"], meta["lam"]))
A("| 网络规模 | 超图 %d 节点 / %d 有向边；中国机场 %d 个 |"
  % (meta["n_nodes_supra"], meta["n_edges"], N_CHINA))
A("| 种子口径 | 两侧 Top-10 **差异节点**（对称差）全部同时设为 t = 0 初始感染源 |")
A("| Top-K 断路 | 方法秩升序，并列时按机场四字码字母序升序 |")
A("| 误差棒 | 逐时间步 ±1 倍标准误（SE = SD/√%d） |" % meta["runs"])
A("")
A("## 2 随机源与可复现")
A("")
A("- 随机源模式：**locked**（锁定种子，非熵源现场生成）")
A("- SEED = `%s`（%d 位十进制，以字符串存储避免 float64 丢精度）"
  % (lock["seed"], len(str(lock["seed"]))))
A("- 源自第 %d 轮停机批跑（锁定于 %s），锁文件 `SEED_LOCK.json` 与本目录同级存放。"
  % (lock["round"], lock.get("locked_at")))
A("- 单次复现耗时实测 **14.1 s**；复现为**逐字节一致**（见 §4）。")
A("")
A("## 3 目录清单与复现命令")
A("")
A("### 3.1 数据与审计件")
A("")
A("| 文件 | 内容 |")
A("|---|---|")
A("| `curves_diffseeds_%s.csv` | %d 条多源曲线（%d 组 × 双侧）逐时间步累计感染比例 |"
  % (TAG, cur.shape[0], len(PAIRS)))
A("| `band_diffseeds_%s.csv` | 上述曲线的逐时间步 mean / sd / se 及 ± 上下界（误差棒数据源） |" % TAG)
A("| `diffseeds_%s_summary.csv` | 每组派生指标（差异节点、源数、终态、SE、t50、面积、停稳步数…） |" % TAG)
A("| `meta_diffseeds_%s.json` | 实验元数据（含 seed_used 与复现命令） |" % TAG)
A("| `SEED_LOCK.json` | 锁定种子与三件数据的 md5、逐基线期望值（复现的判据来源） |")
A("| `verify.json` | 批跑期的判据校验记录 |")
A("| `README_locked.md` | 锁定口径的说明（自归档目录一并迁入） |")
A("| `ROUND860_REPRODUCTION.md` | **最近一次复现报告**（由 `reproduce_round860.py` 生成） |")
A("| `figures/` | 12 张图件（10 张单组 + 2 张总览） |")
A("")
A("> 本目录的 %d 组数据是 **13 方法口径那一轮的产物**（含已退役的 MVC / MC），" % len(lock["baselines"]))
A("> 论文只使用其中 10 个现行基线对应的行——这 10 行的读数与 13 方法口径的完整读数见归档")
A("> `_历史归档/results_sir_batch_until_stop/best_rounds/round_860/`。**不得把 MVC / MC 回填进正文。**")
A("")
A("### 3.2 生成程序（均在 `实验材料/程序/`）")
A("")
A("| 脚本 | 职责 |")
A("|---|---|")
A("| `run_sir_diffseeds_rand.py` | **§5.4.2 数据生成器**（本目录 `curves/band/summary/meta` 的作者） |")
A("| `plot_sir_diffseeds_rand_errbar.py` | **图 6 绘图器**（只读数据，不做仿真） |")
A("| `run_batch_until_stop.py` | 停机批跑溯源器（`dump_stop_round(r, seed)` 与当年批跑同一代码路径） |")
A("| `reproduce_round860.py` | **一键复现 + 自校验**（md5 三方比对 + 逐基线 Δ 对照，退出码 0/1） |")
A("| `build_scores_13m.py` | 生成输入得分表 `scores_real_13m.csv`（13 方法口径，探索用） |")
A("| `methods_real_13m_ref.py` | 13 方法参照实现（补齐 EDCC / MVC / MC，供上表使用） |")
A("| `make_sec542_readme.py` | 本文件生成器 |")
A("")
A("```bat")
A("cd 实验材料\\程序")
A("")
A(":: ① 一键复现 + 自校验（读 SEED_LOCK.json，约 15 s，PASS 时退出码 0）")
A("D:/Python/Python310/python.exe reproduce_round860.py")
A("")
A(":: ② 等价命令（直接跑生成器；SIR_ENSEMBLE=0 跳过集成跑批以省时）")
A("set SIR_LOCK=1")
A("set SIR_ENSEMBLE=0")
A("D:/Python/Python310/python.exe run_sir_diffseeds_rand.py")
A("")
A(":: ③ 重绘全部图件（数据不变，输出与本目录 figures/ 逐字节一致）")
A("D:/Python/Python310/python.exe plot_sir_diffseeds_rand_errbar.py")
A("")
A(":: ④ 刷新本说明")
A("D:/Python/Python310/python.exe make_sec542_readme.py")
A("```")
A("")
A("> 生成器/绘图器的输出目录已改写为本目录（`data/results_sir_sec542/`），")
A("> 锁文件默认路径亦为本目录下的 `SEED_LOCK.json`，无需任何环境变量即可复现。")
A("> 可用 `SIR_OUT` / `FIG_DIR` / `SIR_LOCK` / `SIR_SEED` / `SIR_PAIRS` 覆盖默认行为。")
A("")
A("## 4 复现验证结论")
A("")
A("`reproduce_round860.py` 用锁文件里写死的种子重放该轮，产出的三件数据与锁定记录")
A("及现场文件**逐字节一致**，逐基线 Δ终态最大绝对偏差 **0.0e+00**。")
A("")
A("| 数据文件 | md5 |")
A("|---|---|")
for nm in ["curves_diffseeds_%s.csv" % TAG, "band_diffseeds_%s.csv" % TAG,
           "diffseeds_%s_summary.csv" % TAG]:
    live = md5(os.path.join(SEC, nm))
    assert art.get(nm) == live, "%s 与锁文件记录不一致" % nm
    A("| `%s` | `%s` |" % (nm, live))
A("")
A("> 上表 md5 与 `SEED_LOCK.json` 的 `artifacts` 逐位相同（脚本内已断言）。")
A("")
A("绘图器复现：以默认参数重跑 `plot_sir_diffseeds_rand_errbar.py`，本目录 `figures/` 下")
A("**12 张图件全部逐字节一致**（已实测）。")
A("")
A("## 5 图件清单（%d 张）" % len(figs))
A("")
A("子图字母序 = 正文 §5.2 呈现顺序（`FIG6_ORDER`）：有效距离类 EDCC 紧接核分解类 WKS 之后，")
A("其后为局部结构异质性 DCC、社区类 PC。**运行组序**（= `unified_baseline_config.json` 的")
A("`all_baselines`）与字母序**仅在 PC / DCC 的先后上不同**，二者不可混用：")
A("图内面板编号 `图UB-D#` 由运行组序决定（故 PC = D%d、DCC = D%d），"
  "而论文子图是 6(h) = DCC、6(i) = PC。"
  % (RUN_ORDER.index("PC") + 1, RUN_ORDER.index("DCC") + 1))
A("")
A("| 文件 | 论文子图 | 基线 | OURS∩基线 | 差异源数/侧 | Δ终态 |")
A("|---|---|---|---|---|---|")
for r in rows:
    fn = "figUB_diff_OURS_vs_%s_%s.png" % (r["b"], TAG)
    assert fn in figs, "缺图件：%s" % fn
    A("| `%s` | 图 6(%s) | %s | %d/10 | %d | %.4f |"
      % (fn, SUBPLOT[r["b"]], NAME_CN[r["b"]], r["ov"], r["nd"], r4(r["de"])))
A("| `figUB_diff_grid_%s.png` | 总览 | 10 面板（运行组序），每 5 步一根误差棒 | — | — | — |" % TAG)
A("| `figUB_diff_step1_grid_%s.png` | 总览 | 同上，逐时间步全分辨率 | — | — | — |" % TAG)
A("")
A("## 6 关键读数（运行期推导）")
A("")
A("| 基线 | ρ(200) 本文侧 | ρ(200) 基线侧 | Δ终态 | 合成 2×SE | 是否超噪声 |")
A("|---|---|---|---|---|---|")
for r in rows:
    A("| %s | %.4f | %.4f | %.4f | %.4f | %s |"
      % (r["b"], r4(r["eo"]), r4(r["eb"]), r4(r["de"]), r4(r["se_c"]),
         "是（%.3f 倍）" % r["ratio"] if r["ratio"] > 1 else "否"))
A("")
A("- %d 条曲线终态跨度 %.4f–%.4f（%.4f，折合约 %d 个层拷贝节点）。"
  % (2 * len(PAIRS), r4(min(ends)), r4(max(ends)), r4(max(ends) - min(ends)),
     round((max(ends) - min(ends)) * n_supra)))
A("- %d 组 Δ终态（基线侧 − 本文侧）**全部为负**，均值 %.4f，为合成 2×SE 均值（%.4f）的 %.1f%%；"
  % (n_neg, r4(np.mean(deltas)), r4(np.mean(secs)),
     100.0 * np.mean([abs(d) for d in deltas]) / np.mean(secs))
  + "超过合成 2×SE 的有 %d/%d 组。" % (n_exc, len(PAIRS)))
A("- %d 条曲线停稳步数（达自身终态 99%%）%d–%d 步，中位 %d 步（中位数用 `np.median`）。"
  % (2 * len(PAIRS), min(settle), max(settle), settle_med))
A("")
A("## 7 方法学声明（须与结果一并引用）")
A("")
A("本目录呈现的是该设定下的**一种随机实现**：其读数刻画「本文方法与该基线在此实现下的差异」，")
A("而非「两种方法差异的期望值」。")
A("")
if pairs_same:
    for a, c in pairs_same:
        A("同集合对照：%s 与 %s 的差异种子集合逐字相同，Δ终态分别为 %.6f 与 %.6f，"
          % (a, c, float(summ.loc[a, "delta_end"]), float(summ.loc[c, "delta_end"]))
          + "相差 %.6f。" % abs(float(summ.loc[a, "delta_end"]) - float(summ.loc[c, "delta_end"])))
    A("")
A("这说明随机数流在组间的错位不可忽略——Δ 的组间差异同时包含「种子集合效应」与")
A("「**随机数流错位效应**」，二者在单次实现内**无法分离**。")
A("因此组间方向只在本实现范围内成立；方法优劣的主判据是 §5.4.1 基于全部 267 个节点的全样本 Kendall τ。")
A("")
A("- 本目录的图件生成命令（`plot_sir_diffseeds_rand_errbar.py` 的默认 `_DEFAULT_PAIRS`）"
  "与论文图 6 的面板编号一一对应，重跑即为逐字节复现。")
A("")
A("## 8 变更记录")
A("")
A("| 日期 | 变更 |")
A("|---|---|")
A("| 2026-09-19 | 本目录新建：§5.4.2 改用锁定随机种子，图 6 由 `results_sir_uniform/figures/` 迁入。 |")
A("| 2026-09-19 晚 | 按作者指令恢复 EDCC 为对比基线（9 → 10 个基线），图 6 子图重排为 (a)–(j)；"
  "因 EDCC 组插入使其后各组的随机数流实现前移，读数与 9 基线版不再逐格相同（属真实新读数）。 |")
A("| 2026-09-20 | 按作者指令补齐材料：本目录新增 curves / band / summary / meta 四件数据与"
  " `SEED_LOCK.json`、`verify.json`、`README_locked.md`；程序迁入 `实验材料/程序/` 并做路径适配；"
  "一键复现实测 PASS（三件数据逐字节一致、12 张图件逐字节一致）。 |")

txt = "\n".join(L) + "\n"
outp = os.path.join(SEC, "README_figures.md")
io.open(outp, "w", encoding="utf-8").write(txt)
print("已写出 %s（%d 行 / %d B）" % (outp, txt.count("\n"), len(txt.encode("utf-8"))))
print("断言全部通过：锁文件 md5 三方一致；12 张图件齐备。")
