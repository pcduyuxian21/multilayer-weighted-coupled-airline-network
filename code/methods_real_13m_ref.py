# -*- coding: utf-8 -*-
"""
多层加权耦合航空网络节点重要性评估 —— 真实数据版算法库
适配 data/real/ 真实三层网络，包含：
  (1) 真实数据加载与层构建
  (2) MCT+衔接密度驱动的耦合权重
  (3) 分项吞吐量标定的层权重
  (4) 容量语义化的级联失效
  (5) 拓扑/功能/动态三维指标 + CRITIC-TOPSIS
  (6) 基线方法（含加权 K-shell）
  (7) SI/SIR/IC 传播模型与 σ 基准
  (8) 统计检验工具（bootstrap / permutation）
  (9) 真实事件验证（FME 取消率）
"""
import numpy as np
import pandas as pd
import networkx as nx
import os, warnings
from scipy import sparse
from scipy.stats import kendalltau

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
DATA = os.path.join(BASE, "data", "inputs", "real")
LAYERS = ["dom", "int", "cargo"]

# ---------------------------------------------------------------- 数据加载

def load_real_data():
    """加载真实三层网络数据"""
    ap = pd.read_csv(f"{DATA}/airports.csv").set_index("code")
    eds = {l: pd.read_csv(f"{DATA}/edges_{l}.csv") for l in LAYERS}
    return ap, eds

def _norm(series, cost=False):
    lo, hi = series.min(), series.max()
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=series.index)
    if cost:
        return (hi - series) / (hi - lo)
    return (series - lo) / (hi - lo)

def compute_mct_tilde(ap):
    """
    依据《中转衔接时间标准.xlsx》按机场开通的中转类型组合计算归一化 MCT。
    标准（分钟）: D-D 50, D-I 120, I-D 120, I-I 160; MACT 上限 480。
    加权策略：若机场同时在国内/国际层，按 D-D 50% + D-I/I-D/I-I 各 16.7% 加权。
    """
    mct = pd.Series(np.nan, index=ap.index)
    for code, r in ap.iterrows():
        has_dom = bool(r.get("in_dom", 0))
        has_int = bool(r.get("in_int", 0))
        if has_dom and has_int:
            val = 0.5 * 50 + (1/6) * 120 + (1/6) * 120 + (1/6) * 160
        elif has_dom:
            val = 50.0
        elif has_int:
            val = 160.0
        else:
            val = 480.0
        mct[code] = val
    # 归一化到 [0,1]，越小越好
    mct_tilde = (mct - 50.0) / (480.0 - 50.0)
    return mct_tilde.clip(0, 1)

# ---------------------------------------------------------------- 网络构建

def build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30):
    """构建三层网络，边含 flow_w / cost_w / weight"""
    graphs = {}
    for l, df in eds.items():
        df = df.copy()
        df["freq_n"] = _norm(df.freq)
        df["flow_n"] = _norm(df.flow)
        df["time_c"] = 1 - _norm(df.time_h, cost=True)
        df["fare_c"] = 1 - _norm(df.fare, cost=True)
        df["flow_w"] = a1 * df.freq_n + a2 * df.flow_n
        df["cost_w"] = b1 * df.time_c + b2 * df.fare_c + b3 * (1 - df.freq_n)
        g = nx.Graph()
        for _, r in df.iterrows():
            u, v = r.src, r.dst
            if g.has_edge(u, v):
                e = g[u][v]
                e["flow_w"] = (e["flow_w"] * e["freq"] + r.flow_w * r.freq) / (e["freq"] + r.freq)
                e["cost_w"] = (e["cost_w"] * e["freq"] + r.cost_w * r.freq) / (e["freq"] + r.freq)
                e["freq"] += int(r.freq)
                e["flow"] += float(r.flow)
                e["fare"] = (e["fare"] * (e["freq"] - r.freq) + r.fare * r.freq) / e["freq"]
            else:
                g.add_edge(u, v, flow_w=float(r.flow_w), cost_w=float(r.cost_w),
                           weight=float(r.flow_w), freq=int(r.freq), flow=float(r.flow),
                           fare=float(r.fare), distance_km=float(r.distance_km))
        graphs[l] = g
    return graphs

def coupling_weight_real(ap, mode="prior"):
    """
    层间耦合权重 c_i：规模-效率-可达性三维耦合。
    采用真实衔接航班数量 Q_i 的对数归一化作为规模维度，
    衔接密度 r_i 作为效率维度，
    (1 - MCT_tilde) 作为中转时间可达性维度。
    主运行使用先验权重 0.5/0.25/0.25；mode="critic" 时用 CRITIC 客观赋权。
    """
    mct_tilde = compute_mct_tilde(ap)
    mct_term = 1 - mct_tilde
    # 规模：真实衔接航班数量（年化）的对数归一化
    Q = np.log1p(ap.get("transfer_Q", pd.Series(0, index=ap.index)).fillna(0))
    Q_ln = _norm(Q)
    # 效率：衔接密度
    tr = ap.transfer_ratio.fillna(0)
    tr_n = _norm(tr)
    # 构造指标矩阵并归一化到 [0,1]
    X = np.column_stack([Q_ln.values, tr_n.values, mct_term.values])
    Xn = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-12)
    if mode == "critic":
        w = critic_weights(Xn)
    else:
        # 先验权重：规模主导
        w = np.array([0.5, 0.25, 0.25])
    c = Xn @ w
    return pd.Series(c, index=ap.index).clip(0, 1).to_dict()

def layer_weights_real(ap, lambda_cargo=10.0):
    """按分项吞吐量标定层权重；lambda_cargo 为吨-旅客当量换算系数"""
    dom = ap.pax_dom.fillna(0).sum()
    int_ = ap.pax_int.fillna(0).sum()
    cargo = ap.cargo_year.fillna(0).sum() * lambda_cargo
    s = dom + int_ + cargo
    if s == 0:
        return {l: 1/3 for l in LAYERS}
    return {"dom": dom/s, "int": int_/s, "cargo": cargo/s}

def build_supra_real(graphs, couple, cp_w=1.0):
    """共址耦合超图"""
    G = nx.Graph()
    for l, g in graphs.items():
        for u, v, d in g.edges(data=True):
            G.add_edge((u, l), (v, l), weight=d["flow_w"], cost=d["cost_w"])
    for code, cw in couple.items():
        present = [l for l in LAYERS if (code, l) in G]
        for i in range(len(present)):
            for j in range(i+1, len(present)):
                G.add_edge((code, present[i]), (code, present[j]),
                           weight=cp_w * cw, cost=1.0 / (1 + cw))
    return G

def aggregate_real(graphs):
    """层聚合单图"""
    G = nx.Graph()
    for l, g in graphs.items():
        for u, v, d in g.edges(data=True):
            if G.has_edge(u, v):
                G[u][v]["flow_w"] += d["flow_w"]
                G[u][v]["cost_w"] = min(G[u][v]["cost_w"], d["cost_w"])
                G[u][v]["weight"] = G[u][v]["flow_w"]
                G[u][v]["freq"] += d.get("freq", 0)
                G[u][v]["flow"] += d.get("flow", 0)
            else:
                G.add_edge(u, v, flow_w=d["flow_w"], cost_w=d["cost_w"],
                           weight=d["flow_w"], freq=d.get("freq", 0), flow=d.get("flow", 0))
    return G

# ---------------------------------------------------------------- 拓扑维度

def topo_indicators_real(graphs, couple, omega, eta=0.3):
    nodes = sorted(set().union(*[set(g.nodes) for g in graphs.values()]))
    bcs = {}
    for l, g in graphs.items():
        bcs[l] = nx.betweenness_centrality(g, weight="cost_w", normalized=True)
    supra = build_supra_real(graphs, couple)
    try:
        ec_sup = nx.eigenvector_centrality_numpy(supra, weight="weight", max_iter=300)
    except Exception:
        ec_sup = nx.eigenvector_centrality(supra, weight="weight", max_iter=500)
    mdc, mbc, mec = {}, {}, {}
    denom = max(len(nodes) - 1, 1)
    for i in nodes:
        deg = sum(omega[l] * sum(d["flow_w"] for *_, d in graphs[l].edges(i, data=True)) / denom
                  for l in LAYERS if i in graphs[l])
        mdc[i] = deg + eta * couple.get(i, 0.0)
        mbc[i] = sum(omega[l] * bcs[l].get(i, 0.0) for l in LAYERS)
        mec[i] = sum(ec_sup.get((i, l), 0.0) for l in LAYERS)
    return dict(MDC=mdc, MBC=mbc, MEC=mec), supra

# ---------------------------------------------------------------- 功能维度

def func_indicators_real(ap, graphs):
    nodes = list(ap.index)
    rev, conn = {}, {}
    tot_pax = ap.pax_year.fillna(0).sum()
    # 中国机场内的市场份额（与研究对象口径一致）
    china_mask = ap["is_china"].values if "is_china" in ap.columns else ap.index.str.startswith("Z").values
    tot_pax_china = ap.loc[ap.index[china_mask], "pax_year"].fillna(0).sum()
    for i in nodes:
        r = 0.0
        ccount = 0
        for l, g in graphs.items():
            if i in g:
                for *_, d in g.edges(i, data=True):
                    r += d.get("freq", 0) * d.get("fare", 0)
                    ccount += 1
        rev[i] = r
        conn[i] = ccount
    F = pd.DataFrame({
        "pax": ap.pax_year.fillna(0),
        "cargo": ap.cargo_year.fillna(0),
        "revenue": pd.Series(rev),
        "share": np.where(china_mask, ap.pax_year.fillna(0) / max(tot_pax_china, 1), 0.0),
        "transfer": ap.transfer_ratio.fillna(0),
        "connect": pd.Series(conn),
    })
    return F

# ---------------------------------------------------------------- 动态维度（容量语义化）

def cascade_failure_real(G, src, tol=0.3, flights=None, flights_ref=None):
    """
    Motter-Lai 级联失效。
    容量采用标准形式 C_n = (1 + tol) * L_n，其中 L_n 为节点加权度（负载）。
    flights/flights_ref 参数已废弃，保留仅为了兼容旧调用签名。
    """
    load = {n: sum(d["flow_w"] for *_, d in G.edges(n, data=True)) for n in G}
    cap = {n: (1 + tol) * load[n] for n in G}
    live = set(G.nodes); live.discard(src)
    failed = {src}; affected = {src}
    cur_load = dict(load); cur_load[src] = 0.0
    rounds = 0
    frontier = [src]
    while frontier:
        rounds += 1
        nxt = []
        for f in frontier:
            nbrs = [n for n in G.neighbors(f) if n in live]
            tot = sum(load[n] for n in nbrs)
            if tot <= 0:
                continue
            for n in nbrs:
                inc = load[f] * load[n] / tot
                cur_load[n] += inc
                affected.add(n)
        for f in frontier:
            for n in G.neighbors(f):
                if n in live and cur_load[n] > cap[n]:
                    live.discard(n); failed.add(n); nxt.append(n)
        frontier = nxt
    return failed, affected, rounds

def dynamic_indicators_real(G, tol=0.3, flights=None, flights_ref=None):
    N = len(G)
    eff0 = nx.global_efficiency(G)
    S, R, H = {}, {}, {}
    nodes = list(G.nodes)
    for i in nodes:
        failed, affected, rounds = cascade_failure_real(G, i, tol, flights, flights_ref)
        S[i] = len(failed) / N
        R[i] = len(affected) / N
        Hs = nx.Graph(G); Hs.remove_nodes_from(failed)
        order = [i] + [n for n in failed if n != i]
        steps = 0; restored = False
        tmp = Hs.copy()
        for n in order:
            steps += 1
            tmp.add_node(n)
            for m in G.neighbors(n):
                if m in tmp and m != n:
                    tmp.add_edge(n, m, **G[n][m])
            if nx.is_connected(tmp) and nx.global_efficiency(tmp) >= 0.9 * eff0:
                restored = True; break
        H[i] = steps / N if restored else 1.0
    return dict(S=S, R=R, H=H)

# ---------------------------------------------------------------- 动态维度（多层耦合级联失效）

def multilayer_cascade_failure(G_supra, source_code, tol=0.3, layers=None):
    """
    在共址耦合超图上进行多层 Motter-Lai 级联失效。
    初始移除 source_code 在指定层（或全部层）中的副本。
    失效沿层内边与层间共址边传播。
    返回：
        failed_physical: 失效的物理机场集合
        affected_physical: 受影响的物理机场集合
        rounds: 级联轮数
        failed_layers: 各层失效副本数
    """
    if layers is None:
        layers = LAYERS
    source_nodes = [(source_code, l) for l in layers if (source_code, l) in G_supra]
    if not source_nodes:
        return set(), set(), 0, {l: 0 for l in LAYERS}

    load = {n: sum(d["weight"] for *_, d in G_supra.edges(n, data=True)) for n in G_supra}
    cap = {n: (1 + tol) * load[n] for n in G_supra}

    live = set(G_supra.nodes)
    failed = set(source_nodes)
    affected = set(source_nodes)
    failed_layers = {l: 0 for l in LAYERS}
    for n in source_nodes:
        failed_layers[n[1]] += 1
    live -= failed
    cur_load = dict(load)
    for n in failed:
        cur_load[n] = 0.0

    rounds = 0
    frontier = list(source_nodes)
    while frontier:
        rounds += 1
        nxt = []
        # 第一步：将 frontier 中节点的负载按原负载比例分配给邻居
        for f in frontier:
            nbrs = [n for n in G_supra.neighbors(f) if n in live]
            tot = sum(load[n] for n in nbrs)
            if tot <= 0:
                continue
            for n in nbrs:
                inc = load[f] * load[n] / tot
                cur_load[n] += inc
                affected.add(n)
        # 第二步：检查邻居是否过载
        for f in frontier:
            for n in G_supra.neighbors(f):
                if n in live and cur_load[n] > cap[n]:
                    live.discard(n)
                    failed.add(n)
                    nxt.append(n)
                    failed_layers[n[1]] += 1
        frontier = nxt

    failed_physical = {n[0] for n in failed}
    affected_physical = {n[0] for n in affected}
    return failed_physical, affected_physical, rounds, failed_layers


def multilayer_cascade_failure_batch(G_supra, source_codes, tol=0.3):
    """
    在超图上以多个物理机场的所有层副本为初始失效源进行多层耦合级联失效。
    返回与 multilayer_cascade_failure 一致的四元组。
    """
    source_nodes = [(c, l) for c in source_codes for l in LAYERS if (c, l) in G_supra]
    if not source_nodes:
        return set(), set(), 0, {l: 0 for l in LAYERS}

    load = {n: sum(d["weight"] for *_, d in G_supra.edges(n, data=True)) for n in G_supra}
    cap = {n: (1 + tol) * load[n] for n in G_supra}

    live = set(G_supra.nodes)
    failed = set(source_nodes)
    affected = set(source_nodes)
    failed_layers = {l: 0 for l in LAYERS}
    for n in source_nodes:
        failed_layers[n[1]] += 1
    live -= failed
    cur_load = dict(load)
    for n in failed:
        cur_load[n] = 0.0

    rounds = 0
    frontier = list(source_nodes)
    while frontier:
        rounds += 1
        nxt = []
        for f in frontier:
            nbrs = [n for n in G_supra.neighbors(f) if n in live]
            tot = sum(load[n] for n in nbrs)
            if tot <= 0:
                continue
            for n in nbrs:
                inc = load[f] * load[n] / tot
                cur_load[n] += inc
                affected.add(n)
        for f in frontier:
            for n in G_supra.neighbors(f):
                if n in live and cur_load[n] > cap[n]:
                    live.discard(n)
                    failed.add(n)
                    nxt.append(n)
                    failed_layers[n[1]] += 1
        frontier = nxt

    failed_physical = {n[0] for n in failed}
    affected_physical = {n[0] for n in affected}
    return failed_physical, affected_physical, rounds, failed_layers


def multilayer_dynamic_indicators(G_supra, tol=0.3):
    """
    对每个物理机场，计算移除其全部层副本后的多层级联失效指标。
    S: 失效物理机场比例
    R: 受影响物理机场比例
    E_drop: 超图全局效率下降比例
    LCC_drop: 最大连通分量规模下降比例
    （为提升效率，H 与 Cross 不再计算；若后续需要可恢复。）
    """
    physical_nodes = sorted({n[0] for n in G_supra.nodes})
    N = len(physical_nodes)
    eff0 = nx.global_efficiency(G_supra)
    # 初始 LCC 用物理节点数占比
    lcc0 = len(max(nx.connected_components(G_supra), key=len)) / N
    S, R, E_drop, LCC_drop = {}, {}, {}, {}

    for code in physical_nodes:
        failed_phy, affected_phy, rounds, fl = multilayer_cascade_failure(
            G_supra, code, tol=tol, layers=LAYERS)
        S[code] = len(failed_phy) / N
        R[code] = len(affected_phy) / N
        failed_copies = [(c, l) for c in failed_phy for l in LAYERS if (c, l) in G_supra]
        Hs = G_supra.copy()
        Hs.remove_nodes_from(failed_copies)
        # 效率下降与 LCC 下降（直接与鲁棒性相关）
        if len(Hs) > 0:
            eff_h = nx.global_efficiency(Hs)
            lcc_h = len(max(nx.connected_components(Hs), key=len)) / N
        else:
            eff_h = 0.0
            lcc_h = 0.0
        E_drop[code] = (eff0 - eff_h) / eff0 if eff0 > 0 else 0.0
        LCC_drop[code] = (lcc0 - lcc_h) / lcc0 if lcc0 > 0 else 0.0

    return dict(S=S, R=R, E_drop=E_drop, LCC_drop=LCC_drop)

# ---------------------------------------------------------------- CRITIC-TOPSIS

def critic_weights(M):
    X = np.asarray(M, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    # 仅一个指标时不存在"指标间冲突性"，CRITIC 权重退化为 1
    if X.shape[1] == 1:
        return np.array([1.0])
    Xn = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-12)
    std = Xn.std(0, ddof=1)
    R = np.corrcoef(Xn.T)
    R = np.nan_to_num(R)
    C = std * (1 - R).sum(1)
    C = np.maximum(C, 1e-12)
    return C / C.sum()

def topsis(M, w):
    X = np.asarray(M, dtype=float)
    V = X / np.sqrt((X**2).sum(0) + 1e-12) * w
    ideal, anti = V.max(0), V.min(0)
    dp = np.sqrt(((V - ideal)**2).sum(1))
    dn = np.sqrt(((V - anti)**2).sum(1))
    return dn / (dp + dn + 1e-12)

def proposed_score(topo, F, dyn, w3=None):
    """
    三维指标 CRITIC-TOPSIS 综合评分。
    当 w3 为 None 时，采用 CRITIC 自动计算三维权重；
    当 w3 为三元列表/数组时，采用该外部权重（归一化后使用）。
    """
    nodes = list(F.index)
    T = pd.DataFrame({k: pd.Series(v) for k, v in topo.items()}).loc[nodes].fillna(0)
    D = pd.DataFrame({k: pd.Series(v) for k, v in dyn.items()}).loc[nodes].fillna(0)
    Fv = F.loc[nodes].fillna(0)
    t_score = T.values @ critic_weights(T.values)
    f_score = Fv.values @ critic_weights(Fv.values)
    d_score = D.values @ critic_weights(D.values)
    M = np.column_stack([t_score, f_score, d_score])
    if w3 is None:
        w = critic_weights(M)
    else:
        w = np.asarray(w3, dtype=float)
        w = w / w.sum()
    cc = topsis(M, w)
    return pd.Series(cc, index=nodes), dict(t=t_score, f=f_score, d=d_score, w3=w)

# ---------------------------------------------------------------- 基线方法

def weighted_k_shell(G, weight="flow_w"):
    """加权 K-shell：以加权度替代度，按原始阈值完成一层剥离后再 k+1"""
    H = G.copy()
    ks = {}
    k = 1
    while H.nodes:
        wdeg = {n: sum(d[weight] for *_, d in H.edges(n, data=True)) for n in H}
        if not wdeg:
            break
        min_w = min(wdeg.values())
        threshold = min_w * 1.001
        peel = [n for n, d in wdeg.items() if d <= threshold]
        while peel:
            for n in peel:
                ks[n] = k
                H.remove_node(n)
            if not H.nodes:
                break
            wdeg = {n: sum(d[weight] for *_, d in H.edges(n, data=True)) for n in H}
            peel = [n for n, d in wdeg.items() if d <= threshold]
        k += 1
    return ks

def _entropy_weights(X):
    """信息熵法确定客观权重，用于 DCC/MC。"""
    X = np.asarray(X, dtype=float)
    Xn = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-12)
    P = Xn / (Xn.sum(0, keepdims=True) + 1e-12)
    E = -(P * np.log(P + 1e-12)).sum(0) / np.log(len(X))
    d = 1 - E
    d = np.maximum(d, 1e-12)
    return d / d.sum()


def baselines_real(G):
    out = {}
    nodes = list(G.nodes)
    N = len(nodes)
    idx = {n: k for k, n in enumerate(nodes)}
    deg = dict(G.degree(weight="flow_w"))

    out["DC"] = deg
    out["BC"] = nx.betweenness_centrality(G, weight="cost_w")
    out["CC"] = nx.harmonic_centrality(G, distance="cost_w")
    out["WKS"] = weighted_k_shell(G, weight="flow_w")

    # ---------- EC：特征向量中心性
    try:
        out["EC"] = nx.eigenvector_centrality_numpy(G, weight="flow_w")
    except Exception:
        out["EC"] = nx.eigenvector_centrality(G, weight="flow_w", max_iter=2000)

    # ---------- PR：PageRank
    out["PR"] = nx.pagerank(G, weight="flow_w")

    # ---------- EDCC：有效距离接近中心性 (Brockmann & Helbing 2013; Du et al. 2015)
    # 注意：零流量节点（本数据集中为 ZMUB）在有效距离图中会成为孤立点，使整图不连通、
    #       最短路行和全部为 inf，进而导致 EDCC 全部并列退化为 0（τ 变 NaN）。
    #       因此仅在"有流量"的节点子图上计算，零流量节点赋予 EDCC = 0。
    Nn = len(nodes)
    Fm = np.zeros((Nn, Nn))
    for u, v, d in G.edges(data=True):
        Fm[idx[u], idx[v]] = Fm[idx[v], idx[u]] = d["flow_w"]
    row = Fm.sum(1)
    active = np.where(row > 0)[0]
    edcc = np.zeros(Nn)
    if len(active) > 1:
        Fa = Fm[np.ix_(active, active)]
        with np.errstate(divide="ignore", invalid="ignore"):
            P = Fa / Fa.sum(1, keepdims=True)
            D = 1 - np.log10(np.where(P > 0, P, 1))
        D[Fa <= 0] = np.inf
        Dfin = np.where(np.isinf(D), 0.0, D)
        Ha = nx.from_numpy_array(Dfin)
        if nx.is_connected(Ha):
            sp = nx.floyd_warshall_numpy(Ha, weight="weight")
            rs = sp.sum(1)
            edcc[active] = (len(active) - 1) / np.where(rs > 0, rs, np.inf)
        else:
            # 退化保护：仅在最大连通分量上计算，分量外节点记 0
            comp = sorted(max(nx.connected_components(Ha), key=len))
            sp = nx.floyd_warshall_numpy(Ha.subgraph(comp), weight="weight")
            rs = sp.sum(1)
            vals = np.zeros(len(comp))
            ok = rs > 0
            vals[ok] = (len(comp) - 1) / rs[ok]
            edcc[active[comp]] = vals
    out["EDCC"] = {n: edcc[idx[n]] for n in nodes}

    # FTOPSIS 依赖的聚类系数
    clus = nx.clustering(G, weight="flow_w")

    # ---------- PC：加权参与系数（基于 Louvain 社区结构）
    try:
        comms = nx.community.louvain_communities(G, weight="flow_w", seed=20260831)
    except Exception:
        comms = nx.community.greedy_modularity_communities(G, weight="flow_w")
    comm_id = {}
    for cid, c in enumerate(comms):
        for n in c:
            comm_id[n] = cid
    for n in nodes:
        if n not in comm_id:
            comm_id[n] = len(comms)
    pc = {}
    for n in nodes:
        w_total = sum(d["flow_w"] for _, _, d in G.edges(n, data=True))
        if w_total <= 0:
            pc[n] = 0.0
            continue
        w_by_comm = {}
        for _, v, d in G.edges(n, data=True):
            cid = comm_id.get(v, comm_id[n])
            w_by_comm[cid] = w_by_comm.get(cid, 0.0) + d["flow_w"]
        pc[n] = 1.0 - sum((w / w_total) ** 2 for w in w_by_comm.values())
    out["PC"] = pc

    # ---------- MVC：模块度活力（取绝对值，使用 Magelinski 2021 高效公式）
    partition = [set(c) for c in comms]
    singletons = {n for n in nodes if n not in comm_id or comm_id[n] == len(comms)}
    if singletons:
        partition.append(singletons)
    Q0 = nx.community.modularity(G, partition, weight="flow_w")
    M = G.size(weight="flow_w") / 2.0
    M_internal = 0.0
    for c in partition:
        for u in c:
            for v, d in G[u].items():
                if v in c and u < v:
                    M_internal += d.get("flow_w", 0.0)
    d_c = []
    for c in partition:
        dc = sum(deg.get(u, 0.0) for u in c)
        d_c.append(dc)
    n_nodes = len(nodes)
    n_comms = len(partition)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    k_ic = np.zeros((n_nodes, n_comms), dtype=float)
    for i, n in enumerate(nodes):
        for v, d in G[n].items():
            cid = comm_id.get(v, n_comms - 1)
            k_ic[i, cid] += d.get("flow_w", 0.0)
    comm_of_node = np.array([comm_id.get(n, n_comms - 1) for n in nodes], dtype=int)
    deg_arr = np.array([deg.get(n, 0.0) for n in nodes], dtype=float)
    d_c_arr = np.array(d_c, dtype=float)
    k_internal = k_ic[np.arange(n_nodes), comm_of_node]
    mvc = {}
    for i, n in enumerate(nodes):
        ki = deg_arr[i]
        ci = comm_of_node[i]
        if M <= ki or ki <= 0:
            mvc[n] = 0.0
            continue
        h = k_ic[i].copy()
        h[ci] += ki
        d_minus_h = d_c_arr - h
        Qn = (M_internal - k_internal[i]) / (M - ki) - (d_minus_h ** 2).sum() / (4.0 * (M - ki) ** 2)
        mvc[n] = abs(Q0 - Qn)
    out["MVC"] = mvc

    # ---------- DCC：度-聚类系数融合中心性
    Id = {}
    for n in nodes:
        Id[n] = deg[n] + sum(deg.get(v, 0) for v in G.neighbors(n))
    Ic = {}
    for n in nodes:
        s = 0.0
        seen = set()
        for u in G.neighbors(n):
            for v in G.neighbors(u):
                if v != n and v not in G.neighbors(n) and v not in seen:
                    s += clus.get(v, 0)
                    seen.add(v)
        Ic[n] = np.exp(-clus.get(n, 0)) * s
    Id_arr = np.array([Id[n] for n in nodes], float)
    Ic_arr = np.array([Ic[n] for n in nodes], float)
    M_dcc = np.column_stack([Id_arr, Ic_arr])
    w_dcc = _entropy_weights(M_dcc)
    dcc_val = M_dcc @ w_dcc
    out["DCC"] = {n: dcc_val[i] for i, n in enumerate(nodes)}

    # ---------- MC：M-centrality（K-shell + 局部度变异）
    ks = nx.core_number(G)
    delta_D = {}
    for n in nodes:
        neighbors = list(G.neighbors(n))
        dn = float(deg[n])
        if dn <= 0 or len(neighbors) == 0:
            delta_D[n] = 0.0
            continue
        denom = dn * sum(deg.get(v, 0) for v in neighbors)
        delta_D[n] = sum(dn * abs(deg.get(v, 0) - denom) for v in neighbors)
    ks_arr = np.array([ks[n] for n in nodes], float)
    dd_arr = np.array([delta_D[n] for n in nodes], float)
    M_mc = np.column_stack([ks_arr, dd_arr])
    w_mc = _entropy_weights(M_mc)
    mc_val = M_mc @ w_mc
    out["MC"] = {n: mc_val[i] for i, n in enumerate(nodes)}

    # ---------- FTOPSIS
    eff0 = nx.global_efficiency(G)
    Ssev = {}
    for n in nodes:
        H = G.copy()
        H.remove_node(n)
        Ssev[n] = (eff0 - (nx.global_efficiency(H) if len(H) > 1 else 0)) / eff0 if eff0 > 0 else 0.0
    Dd = {n: 1 - clus.get(n, 0) for n in nodes}
    M3 = np.column_stack([[deg[n] for n in nodes],
                          [Ssev[n] for n in nodes],
                          [Dd[n] for n in nodes]])
    w3 = critic_weights(M3)
    out["FTOPSIS"] = {n: c for n, c in zip(nodes, topsis(M3, w3))}
    return out

# ---------------------------------------------------------------- 传播模型（向量化加速）

def supra_edges(Gsup):
    """返回有向边列表 (u,v) 与对应权重，用于向量化传播模拟"""
    nodes = list(Gsup.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    u_list, v_list, w_list = [], [], []
    for a, b, d in Gsup.edges(data=True):
        iu, iv = idx[a], idx[b]
        w = d.get("weight", 0)
        u_list.extend([iu, iv]); v_list.extend([iv, iu]); w_list.extend([w, w])
    U = np.array(u_list, dtype=np.int32)
    V = np.array(v_list, dtype=np.int32)
    W = np.array(w_list, dtype=float)
    return nodes, idx, U, V, W

def supra_edge_probs(Gsup, beta0=1.0):
    """β_ij = β0·w_ij/w_max 的各有向边感染概率。
    w_max 取全超图最大边权（含层间共址边，层间边与层内边同规则参与归一）。"""
    nodes, idx, U, V, W = supra_edges(Gsup)
    w_max = float(W.max()) if W.size and W.max() > 0 else 1.0
    P = np.minimum(beta0 * W / w_max, 1.0)
    return nodes, idx, U, V, W, P


def supra_edge_probs_row(Gsup, beta0=1.0):
    """行归一化感染概率（2026-09-11 口径，用于 §5.4 传播对照实验）。
    层内航段：β_ij = β0·w_ij / Σ_k w_ik，Σ_k 只累加节点 i 的**层内出边权**
             （层间共址边不参与归一化）→ 每个节点的层内总传播力 = β0。
    层间共址边：仍参与传播，概率直接取 β_ij = β0·w_ij（w∈[0,1]，天然 ≤1）。
    返回 (nodes, idx, U, V, W, P, is_intra)。
    """
    nodes, idx, U, V, W = supra_edges(Gsup)
    lyr = np.array([n[1] for n in nodes])
    is_intra = lyr[U] == lyr[V]
    d_out = np.zeros(len(nodes), dtype=float)
    np.add.at(d_out, U[is_intra], W[is_intra])
    P = np.zeros_like(W)
    good = is_intra & (d_out[U] > 1e-12)
    P[good] = beta0 * W[good] / d_out[U[good]]
    P[~is_intra] = np.minimum(beta0 * W[~is_intra], 1.0)
    P = np.clip(P, 0.0, 1.0)
    return nodes, idx, U, V, W, P, is_intra


def supra_node_gamma(Gsup, gamma0=0.1, lam=0.5):
    """SIR 节点恢复概率（拥堵叙事）：γ_i = γ0·(1−λ·L̃_i)/(1−λ·E[L̃])，均值保持 γ0。
    L̃_i = 节点负载（关联边权之和，含层间共址边）的线性归一化；
    枢纽 γ→γ0·(1−λ)/(1−λ·E[L̃])（恢复慢），末梢 γ→γ0/(1−λ·E[L̃])（恢复快）。"""
    nodes, idx, U, V, W = supra_edges(Gsup)
    L = np.zeros(len(nodes))
    np.add.at(L, U, W)  # U/V 双向展开：每条无向边恰为两端点各贡献一次 w
    Ln = (L - L.min()) / (L.max() - L.min() + 1e-12)
    G = gamma0 * (1.0 - lam * Ln) / (1.0 - lam * float(Ln.mean()))
    return nodes, np.clip(G, 1e-4, 1.0)


def sigma_spreading(Gsup, airports, model="SI", beta=0.008, gamma=0.1, runs=60, T=25,
                    seed_by_flow=False, beta_mode="uniform", beta0=1.0,
                    gamma_mode="uniform", lam=0.5):
    """
    向量化计算各机场作为单种子时的平均最终感染比例 σ。
    model: SI | SIR | IC
    beta_mode:  "uniform"（旧：所有边统一 β）| "weight"（β_ij = β0·w_ij/w_max）
                | "row_norm"（2026-09-11 口径：层内边 β_ij = β0·w_ij/Σ_k w_ik，
                  分母只累加层内出边权；层间共址边不参与归一化，直接取 β0·w_ij）
    gamma_mode: "uniform"（旧：统一 γ）| "load"（新，仅 SIR：γ_i 随节点负载递减、均值保持 gamma）
    """
    nodes, idx, U, V, W = supra_edges(Gsup)
    N = len(nodes)
    rng = np.random.default_rng(20260831)
    if beta_mode == "weight":
        w_max = float(W.max()) if W.size and W.max() > 0 else 1.0
        P = np.minimum(beta0 * W / w_max, 1.0)
    elif beta_mode == "row_norm":
        lyr = np.array([n[1] for n in nodes])
        is_intra = lyr[U] == lyr[V]
        d_out = np.zeros(N, dtype=float)
        np.add.at(d_out, U[is_intra], W[is_intra])
        P = np.zeros_like(W)
        good = is_intra & (d_out[U] > 1e-12)
        P[good] = beta0 * W[good] / d_out[U[good]]
        P[~is_intra] = np.minimum(beta0 * W[~is_intra], 1.0)
        P = np.clip(P, 0.0, 1.0)
    else:
        P = None
    if gamma_mode == "load":
        L = np.zeros(N)
        np.add.at(L, U, W)
        Ln = (L - L.min()) / (L.max() - L.min() + 1e-12)
        GAMMA = gamma * (1.0 - lam * Ln) / (1.0 - lam * float(Ln.mean()))
        GAMMA = np.clip(GAMMA, 1e-4, 1.0)
    else:
        GAMMA = None
    sigma = {}
    for code in airports:
        layers = [l for l in LAYERS if (code, l) in Gsup]
        if not layers:
            sigma[code] = 0.0
            continue
        acc = 0.0
        for _ in range(runs):
            if seed_by_flow:
                weights = np.array([sum(d["weight"] for *_, d in Gsup.edges((code, l), data=True)) for l in layers])
                weights = np.maximum(weights, 1e-12)
                layer = rng.choice(layers, p=weights / weights.sum())
            else:
                layer = layers[rng.integers(len(layers))]
            seed = idx[(code, layer)]
            if model == "SI":
                inf = np.zeros(N, dtype=bool); inf[seed] = True
                for _ in range(T):
                    active = inf[U]
                    if not active.any():
                        break
                    candidates = V[active]
                    p_edge = P[active] if P is not None else beta
                    probs = rng.random(len(candidates)) < p_edge
                    new = candidates[probs]
                    if len(new) == 0:
                        continue
                    inf[new] = True
                    if inf.sum() == N:
                        break
                acc += inf.sum() / N
            elif model == "SIR":
                S = np.ones(N, dtype=bool); I = np.zeros(N, dtype=bool); R = np.zeros(N, dtype=bool)
                I[seed] = True; S[seed] = False
                for _ in range(T):
                    # 感染
                    active = I[U]
                    if active.any():
                        candidates = V[active]
                        p_edge = P[active] if P is not None else beta
                        probs = rng.random(len(candidates)) < p_edge
                        new = candidates[probs]
                        new = new[S[new]]  # 仅感染易感者
                        I[new] = True; S[new] = False
                    # 恢复（节点异质 γ_i 或统一 γ）
                    rec = np.where(I)[0]
                    if len(rec):
                        g_rec = GAMMA[rec] if GAMMA is not None else gamma
                        rec_mask = rng.random(len(rec)) < g_rec
                        R[rec[rec_mask]] = True
                        I[rec[rec_mask]] = False
                    if I.sum() == 0:
                        break
                acc += (R.sum() + I.sum()) / N
            elif model == "IC":
                active = np.zeros(N, dtype=bool); active[seed] = True
                newly = np.array([seed], dtype=np.int32)
                while len(newly):
                    mask = np.isin(U, newly)
                    if not mask.any():
                        break
                    cand_v = V[mask]
                    if P is not None:
                        p_edge = P[mask]  # 新语义：p_ij = β0·w_ij/w_max（一次性激活）
                    else:
                        cand_w = W[mask]
                        p_edge = np.minimum(beta * cand_w, 1.0)
                    probs = rng.random(len(cand_v)) < p_edge
                    new = cand_v[probs]
                    new = new[~active[new]]
                    if len(new) == 0:
                        break
                    active[new] = True
                    newly = new
                acc += active.sum() / N
        sigma[code] = acc / runs
    return sigma

# ---------------------------------------------------------------- 统计检验

def bootstrap_tau(rank_a, rank_b, n_boot=1000, rng=None):
    """对节点重抽样计算 Kendall τ 的 bootstrap 95% CI"""
    if rng is None:
        rng = np.random.default_rng(20260831)
    common = rank_a.index.intersection(rank_b.index)
    a = rank_a.loc[common].values
    b = rank_b.loc[common].values
    taus = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(common), len(common))
        taus.append(kendalltau(a[ix], b[ix]).statistic)
    taus = np.array(taus)
    return float(np.mean(taus)), float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5))

def permutation_test_tau(rank_a, rank_b, rank_c, n_perm=10000, rng=None):
    """检验 rank_a 与 rank_b 的 τ 是否显著大于 rank_c 与 rank_b 的 τ"""
    if rng is None:
        rng = np.random.default_rng(20260831)
    common = rank_a.index.intersection(rank_b.index).intersection(rank_c.index)
    a, b, c = rank_a.loc[common], rank_b.loc[common], rank_c.loc[common]
    tau_a = kendalltau(a, b).statistic
    tau_c = kendalltau(c, b).statistic
    obs = tau_a - tau_c
    cnt = 0
    vals = []
    b_arr = b.values
    for _ in range(n_perm):
        perm = rng.permutation(len(common))
        tau_a_p = kendalltau(a.values[perm], b_arr).statistic
        tau_c_p = kendalltau(c.values[perm], b_arr).statistic
        vals.append(tau_a_p - tau_c_p)
        if vals[-1] >= obs:
            cnt += 1
    p = (cnt + 1) / (n_perm + 1)
    return tau_a, tau_c, obs, p

def removal_robustness(G, order, frac=0.35):
    """按 order 移除节点，返回效率衰减曲线与 AUC"""
    n = len(G); k = max(2, int(n * frac))
    eff0 = nx.global_efficiency(G); H = G.copy()
    xs, lcc, eff = [0], [1.0], [1.0]
    for i, node in enumerate(order[:k], 1):
        if node in H:
            H.remove_node(node)
        if len(H) == 0:
            lcc.append(0); eff.append(0)
        else:
            giant = max(nx.connected_components(H), key=len)
            lcc.append(len(giant) / n)
            eff.append(nx.global_efficiency(H) / eff0)
        xs.append(i / n)
    auc = np.trapezoid(eff, xs)
    return xs, lcc, eff, auc

# ---------------------------------------------------------------- 真实事件验证

def event_validation(fme_path, rankings, ap, top_k=20, event_threshold=0.15, rng=None):
    """
    从 FME 计划 vs 实际时刻计算机场-日取消率，识别高取消事件日，
    检验各方法是否把受影响机场排在前列（Hit Rate@k）。
    """
    if rng is None:
        rng = np.random.default_rng(20260831)
    # 分块读取大 CSV
    chunks = pd.read_csv(fme_path, usecols=["scheduled departure airport", "scheduled arrival airport",
                                             "scheduled departure time", "actual departure time",
                                             "passenger or cargo"], chunksize=300000)
    records = []
    for chunk in chunks:
        chunk = chunk[chunk["passenger or cargo"] == 1]  # 仅客运
        for col in ["scheduled departure time", "actual departure time"]:
            chunk[col] = pd.to_datetime(chunk[col], errors="coerce")
        chunk["date"] = chunk["scheduled departure time"].dt.date
        chunk["cancelled"] = chunk["actual departure time"].isna()
        dep = chunk.groupby(["scheduled departure airport", "date"]).agg(
            sched=("scheduled departure time", "size"),
            cancelled=("cancelled", "sum")
        ).reset_index()
        dep.columns = ["airport", "date", "sched", "cancelled"]
        records.append(dep)
    daily = pd.concat(records, ignore_index=True)
    daily = daily.groupby(["airport", "date"]).sum().reset_index()
    daily["cancel_rate"] = daily["cancelled"] / daily["sched"].clip(lower=1)
    # 事件日：全网加权取消率超过阈值的日子
    daily["year"] = pd.to_datetime(daily["date"]).dt.year
    # 筛选 2025 年
    daily = daily[daily["year"] == 2025]
    # 机场限定在排名集合
    daily = daily[daily["airport"].isin(rankings.index)]
    # 事件严重度 = 受影响机场取消率 × 该机场在排名中的重要性近似（用 OURS 分数分位数）
    our_scores = rankings["OURS"].rank(pct=True)
    daily["impact"] = daily["cancel_rate"] * daily["airport"].map(our_scores).fillna(0.5)
    event_days = daily.groupby("date")["impact"].sum().sort_values(ascending=False).head(5)
    methods = [c for c in rankings.columns if c != "机场"]
    hits = {m: [] for m in methods}
    details = []
    for date, severity in event_days.items():
        day_df = daily[daily["date"] == date].sort_values("cancel_rate", ascending=False)
        affected = set(day_df.head(top_k)["airport"])
        details.append({"date": date, "severity": severity, "affected": list(affected)[:top_k]})
        for m in methods:
            top = rankings[m].sort_values().head(top_k).index
            hit = len(set(top) & affected) / len(affected)
            hits[m].append(hit)
    avg_hits = {m: np.mean(v) for m, v in hits.items()}
    return avg_hits, details, daily
