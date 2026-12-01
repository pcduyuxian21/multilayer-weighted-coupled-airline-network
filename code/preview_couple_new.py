# -*- coding: utf-8 -*-
"""
新层间耦合权重 c_i 的 Top 排名预览（方案 A，不改实验管线）。

动机
----
现有 c_i = 0.5*(1-MCT~) + 0.5*r~ 只含比例/效率量，对基数不敏感，
导致黄山/满洲里/牡丹江等中小机场占据耦合权重 Top。
新定义引入"真实衔接航班数量 Q_i"（满足 MCT<=衔接<=MACT 的航班对数）：

    c_i = w_Q * Q_ln + w_r * r_n + w_M * (1 - MCT~)
    Q_ln = ln(1+Q_i) / max ln(1+Q_j)   （对数归一化，应对幂律分布）

本脚本：
  1) 从 FME 真实计算 Q_i（复用 conn_density 的 ok 计数，年化 ≈ ok*7）
  2) 生成新 c_i（先验 0.5/0.25/0.25 与 CRITIC 客观赋权两种）
  3) 用 CRITIC 版 c_i 重建超图，重算拓扑(MDC/MBC/MEC) + 级联动态 + OURS
  4) 对比新旧 c_i Top15、新旧 OURS Top12
产出：results_real/preview_couple_new.csv
"""
import numpy as np, pandas as pd, networkx as nx, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import (load_real_data, build_layers_real, coupling_weight_real,
                          layer_weights_real, build_supra_real, topo_indicators_real,
                          func_indicators_real, multilayer_dynamic_indicators,
                          proposed_score, critic_weights, compute_mct_tilde, LAYERS)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(BASE))
RES = f"{BASE}/data/results_real"

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ============ 1. 从 FME 真实计算衔接航班数量 Q_i ============
log("读取 FME（仅衔接计算所需列，约 1-2 分钟）...")
cols = ["passenger or cargo", "scheduled departure time", "scheduled arrival time",
        "actual departure airport", "actual departure time",
        "actual arrival airport", "actual arrival time"]
fme = pd.read_csv(f"{ROOT}/fme_data/fme2025_merged_2.csv", usecols=cols)
fme.columns = ["gj", "s_dep", "s_arr", "dep", "r_dep_t", "arr", "r_arr_t"]
fme = fme.dropna(subset=["dep", "arr", "gj"])
fme = fme[fme.dep != fme.arr]
fme["gj"] = fme["gj"].astype(int)
for c in ["s_dep", "s_arr", "r_dep_t", "r_arr_t"]:
    fme[c] = pd.to_datetime(fme[c], format="%Y-%m-%d %H:%M:%S", errors="coerce")
block = (fme["r_arr_t"] - fme["r_dep_t"]).dt.total_seconds() / 3600
sblock = (fme["s_arr"] - fme["s_dep"]).dt.total_seconds() / 3600
fme["block_h"] = block.fillna(sblock)
fme = fme[(fme.block_h > 0.3) & (fme.block_h < 20)]
ev = fme.loc[fme.gj == 1, ["dep", "arr", "r_dep_t", "r_arr_t"]].copy()
ev["dep_date"] = ev.r_dep_t.dt.floor("D")
ev["arr_date"] = ev.r_arr_t.dt.floor("D")
log(f"客运航班事件 {len(ev)} 条")
del fme

MCT_DD, MACT_DI = 50, 360
SAMPLE = 7
sub_dep = ev[ev.r_dep_t.dt.dayofyear % SAMPLE == 0]
sub_arr = ev[ev.r_arr_t.dt.dayofyear % SAMPLE == 0]
dep_g = {c: g for c, g in sub_dep.groupby("dep")}
arr_g = {c: g for c, g in sub_arr.groupby("arr")}

def ok_total(code):
    sd, sa = dep_g.get(code), arr_g.get(code)
    if sd is None or sa is None:
        return 0, 0
    dep_by_day = {d: np.sort(g.r_dep_t.values.astype("datetime64[s]").astype(np.int64))
                  for d, g in sd.groupby("dep_date")}
    ok = total = 0
    for day, gA in sa.groupby("arr_date"):
        d_t = dep_by_day.get(day)
        if d_t is None or len(d_t) == 0:
            continue
        a_t = np.sort(gA.r_arr_t.values.astype("datetime64[s]").astype(np.int64))
        nd = len(d_t)
        for t in a_t:
            l = np.searchsorted(d_t, t + MCT_DD * 60)
            h = np.searchsorted(d_t, t + MACT_DI * 60)
            ok += max(h - l, 0); total += nd
    return ok, total

# ============ 2. 构建新 c_i ============
log("构建网络并计算耦合机场集合...")
ap, eds = load_real_data()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
couple_old = coupling_weight_real(ap, mode="prior")
omega = layer_weights_real(ap, lambda_cargo=10.0)
mct_term = 1 - compute_mct_tilde(ap)
coupled = sorted(ap[(ap.in_dom == 1) & (ap.in_int == 1)].index)
coupled = [c for c in coupled if str(c).startswith("Z")]
log(f"共址机场数 = {len(coupled)}")

log("逐机场计算 Q_i（真实衔接航班对数，抽样每 7 天）...")
Q, Rr = {}, {}
for c in coupled:
    ok, tot = ok_total(c)
    Q[c] = ok * SAMPLE          # 年化估计
    Rr[c] = ok / tot if tot else 0.0
Q = pd.Series(Q); Rr = pd.Series(Rr)

sub = pd.DataFrame({"Q": Q, "r": Rr})
sub["Q_ln"] = np.log1p(sub.Q) / np.log1p(sub.Q).max()
sub["r_n"] = (sub.r - sub.r.min()) / (sub.r.max() - sub.r.min() + 1e-12)
sub["mct"] = mct_term.reindex(sub.index).fillna(0.0)
sub["pax"] = ap.pax_year.reindex(sub.index)
sub["name"] = ap.name.reindex(sub.index)
sub["c_old"] = pd.Series(couple_old).reindex(sub.index)

# 先验权重（规模主导）
WQ, WR, WM = 0.5, 0.25, 0.25
sub["c_prior"] = WQ * sub.Q_ln + WR * sub.r_n + WM * sub.mct
# CRITIC 客观赋权（对 Q_ln / r_n / mct 三个子指标，mct 在共址机场上为常数→权重≈0）
wc = critic_weights(sub[["Q_ln", "r_n", "mct"]].values)
sub["c_critic"] = wc[0] * sub.Q_ln + wc[1] * sub.r_n + wc[2] * sub.mct
log(f"CRITIC 子权重 (Q_ln, r_n, mct) = {[round(float(x),3) for x in wc]}")

def show(df, col, title, k=15):
    print(f"\n  {title}")
    for code, r in df.nlargest(k, col).iterrows():
        print(f"    {code} {str(r['name'])[:12]:12s} {col}={r[col]:.3f}  Q={r.Q:>8.0f}  r={r.r:.3f}  pax={r.pax:>11.0f}")

print("\n===== 新 c_i Top15（先验 0.5/0.25/0.25） vs 旧 c_i Top15 =====")
show(sub, "c_prior", "新 c_i（先验）Top15")
show(sub, "c_critic", "新 c_i（CRITIC）Top15")
show(sub, "c_old", "旧 c_i Top15")

# ============ 3. 用 CRITIC 版 c_i 重建超图 → 拓扑 + 动态 + OURS ============
couple_new = {}
for code in ap.index:
    if code in sub.index:
        couple_new[code] = float(sub.loc[code, "c_critic"])
    else:
        couple_new[code] = float(wc[2] * mct_term.get(code, 0.0))  # 非共址机场 Q=r=0

log("用新 c_i 重建超图并计算拓扑指标...")
supra_new = build_supra_real(graphs, couple_new)
topo_new, _ = topo_indicators_real(graphs, couple_new, omega, eta=0.3)
F = func_indicators_real(ap, graphs)

log("计算动态维度（多层耦合级联失效，新超图，约 12 分钟）...")
dyn_full = multilayer_dynamic_indicators(supra_new, tol=0.3)
dyn = {k: v for k, v in dyn_full.items() if k in ["S", "R", "E_drop", "LCC_drop"]}
log("计算 OURS 综合得分...")
score_new, detail = proposed_score(topo_new, F, dyn, w3=[0.1, 0.1, 0.8])

china_nodes = ap[ap.is_china == 1].index.tolist()
rank_new = score_new.rank(ascending=False).reindex(china_nodes).dropna()
rank_old = pd.read_csv(f"{RES}/rankings_real.csv", encoding="utf-8-sig", index_col=0)["OURS"]
cmp = pd.DataFrame({"name": ap.name, "rank_old": rank_old, "rank_new": rank_new}).dropna()
cmp = cmp.sort_values("rank_new")
print("\n===== 新 OURS Top15 vs 旧排名 =====")
for code, r in cmp.head(15).iterrows():
    d = int(r.rank_old - r.rank_new)
    print(f"    {code} {str(r['name'])[:12]:12s} 新#{int(r.rank_new):2d}  旧#{int(r.rank_old):2d}  ({'+' if d>0 else ''}{d})")

# 保存
out = sub.copy()
out["rank_ours_old"] = rank_old.reindex(out.index)
out["rank_ours_new"] = rank_new.reindex(out.index)
out.to_csv(f"{RES}/preview_couple_new.csv", encoding="utf-8-sig")
log(f"已保存 {RES}/preview_couple_new.csv")
log("DONE")
