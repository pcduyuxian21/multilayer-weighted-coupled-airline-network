# -*- coding: utf-8 -*-
"""
多层加权耦合航空网络节点重要性评估 —— 核心算法库
实现:
  (1) 三层网络 + 流量/费用双权重 + 层间耦合 (专利方法步骤1-4)
  (2) 拓扑/功能/动态三维指标 (步骤5-7)
  (3) CRITIC-TOPSIS 综合评估 (步骤8)
  (4) 对比基线: DC/BC/CC/EC/PR/KS/TOPSIS4/FTOPSIS
"""
import numpy as np
import pandas as pd
import networkx as nx
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "inputs")
LAYERS = ["dom", "int", "cargo"]

# ---------------------------------------------------------------- 数据加载
def load_data():
    ap = pd.read_csv(f"{DATA}/airports.csv").set_index("code")
    eds = {l: pd.read_csv(f"{DATA}/edges_{l}.csv") for l in LAYERS}
    return ap, eds

def _norm(series, cost=False):
    lo, hi = series.min(), series.max()
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=series.index)
    if cost:                                   # 成本型 -> 值越小越优
        return (hi - series) / (hi - lo)
    return (series - lo) / (hi - lo)           # 效益型

def build_layers(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30):
    """返回 {layer: nx.Graph}, 边含 flow_w 与 cost_w"""
    graphs = {}
    for l, df in eds.items():
        df = df.copy()
        df["freq_n"] = _norm(df.freq)
        df["flow_n"] = _norm(df.flow)
        df["time_c"] = 1 - _norm(df.time_h, cost=True)     # 原始成本归一(大=差)
        df["fare_c"] = 1 - _norm(df.fare, cost=True)
        df["flow_w"] = a1*df.freq_n + a2*df.flow_n
        df["cost_w"] = b1*df.time_c + b2*df.fare_c + b3*(1-df.freq_n)  # 越小越紧密
        g = nx.Graph()
        for _, r in df.iterrows():
            u, v = r.src, r.dst
            if g.has_edge(u, v):
                e = g[u][v]
                e["flow_w"] = (e["flow_w"]+r.flow_w)/2
                e["cost_w"] = (e["cost_w"]+r.cost_w)/2
                e["freq"] += r.freq
            else:
                g.add_edge(u, v, flow_w=float(r.flow_w), cost_w=float(r.cost_w),
                           freq=int(r.freq), flow=float(r.flow))
        graphs[l] = g
    return graphs

def coupling_weight(ap, g1=0.5, g2=0.5):
    """层间耦合权重: gamma1*规模归一 + gamma2*衔接航班密度"""
    size = np.log1p(ap.pax_10k + 50*ap.cargo_10kt)
    size_n = (size - size.min()) / (size.max() - size.min())
    tr = ap.transfer_ratio
    tr_n = (tr - tr.min()) / (tr.max() - tr.min())
    c = g1*size_n + g2*tr_n
    return c.to_dict()

def build_supra(graphs, couple, cp_w=1.0):
    """超图: 节点=(code,layer); 层内边 flow_w; 共址耦合边"""
    G = nx.Graph()
    for l, g in graphs.items():
        for u, v, d in g.edges(data=True):
            G.add_edge((u, l), (v, l), weight=d["flow_w"], cost=d["cost_w"])
    for code, cw in couple.items():
        present = [l for l in LAYERS if (code, l) in G]
        for i in range(len(present)):
            for j in range(i+1, len(present)):
                G.add_edge((code, present[i]), (code, present[j]), weight=cp_w*cw, cost=1.0/(1+cw))
    return G

def aggregate(graphs):
    """层聚合单图(流量权重求和), 用于基线与级联失效"""
    G = nx.Graph()
    for l, g in graphs.items():
        for u, v, d in g.edges(data=True):
            if G.has_edge(u, v):
                G[u][v]["flow_w"] += d["flow_w"]
                G[u][v]["cost_w"] = min(G[u][v]["cost_w"], d["cost_w"])
            else:
                G.add_edge(u, v, flow_w=d["flow_w"], cost_w=d["cost_w"])
    return G

def layer_weights(graphs):
    """层权重: 各层流量先按层内最大值归一(消除客/货量纲差异)再求占比"""
    tot = {}
    for l, g in graphs.items():
        flows = np.array([d["flow"] for *_, d in g.edges(data=True)])
        tot[l] = (flows/flows.max()).sum() if len(flows) else 0.0
    s = sum(tot.values())
    return {l: tot[l]/s for l in LAYERS}

# ---------------------------------------------------------------- 拓扑维度
def topo_indicators(graphs, couple, omega, eta=0.3):
    nodes = sorted(set().union(*[set(g.nodes) for g in graphs.values()]))
    mdc, mbc, mec = {}, {}, {}
    bcs, ecs = {}, {}
    for l, g in graphs.items():
        bcs[l] = nx.betweenness_centrality(g, weight="cost_w", normalized=True)
    supra = build_supra(graphs, couple)
    ec_sup = nx.eigenvector_centrality_numpy(supra, weight="weight")
    for i in nodes:
        # 多层度中心性: 层内加权度按层权聚合 + 耦合跨层分量
        deg = sum(omega[l] * sum(d["flow_w"] for *_, d in graphs[l].edges(i, data=True))
                  / max(len(graphs[l])-1, 1) for l in LAYERS if i in graphs[l])
        mdc[i] = deg + eta * couple.get(i, 0.0)
        mbc[i] = sum(omega[l] * bcs[l].get(i, 0.0) for l in LAYERS)
        mec[i] = sum(ec_sup.get((i, l), 0.0) for l in LAYERS)
    return dict(MDC=mdc, MBC=mbc, MEC=mec), supra

# ---------------------------------------------------------------- 功能维度
def func_indicators(ap, graphs):
    nodes = list(ap.index)
    rev, share, conn = {}, {}, {}
    tot_pax = ap.pax_10k.sum()
    for i in nodes:
        r = 0.0
        for l, g in graphs.items():
            if i in g:
                for *_, d in g.edges(i, data=True):
                    r += d["flow"]
        rev[i] = r
        share[i] = ap.pax_10k[i] / tot_pax
        c = 0.0
        for l, g in graphs.items():
            if i in g:
                fr = sorted([d["freq"] for *_, d in g.edges(i, data=True)])
                c += sum(min(fr[a], fr[b]) for a in range(len(fr)) for b in range(a+1, len(fr)))
        conn[i] = c
    F = pd.DataFrame({
        "pax": ap.pax_10k, "cargo": ap.cargo_10kt,
        "revenue": pd.Series(rev), "share": pd.Series(share),
        "transfer": ap.transfer_ratio, "connect": pd.Series(conn)})
    return F

# ---------------------------------------------------------------- 动态维度
def cascade_failure(G, src, tol=0.3):
    """Motter-Lai 型级联失效; 返回 失效节点集, 受影响节点集, 级联轮数"""
    load = {n: sum(d["flow_w"] for *_, d in G.edges(n, data=True)) for n in G}
    cap = {n: (1+tol)*load[n] for n in G}
    live = set(G.nodes); live.discard(src)
    failed = {src}; affected = {src}
    cur_load = dict(load); cur_load[src] = 0.0
    rounds = 0
    # 初始负载再分配
    frontier = [src]
    while frontier:
        rounds += 1
        nxt = []
        for f in frontier:
            nbrs = [n for n in G.neighbors(f) if n in live]
            tot = sum(load[n] for n in nbrs)
            if tot <= 0: continue
            for n in nbrs:
                inc = load[f] * load[n]/tot
                cur_load[n] += inc
                affected.add(n)
        for f in frontier:
            for n in G.neighbors(f):
                if n in live and cur_load[n] > cap[n]:
                    live.discard(n); failed.add(n); nxt.append(n)
        frontier = nxt
    return failed, affected, rounds

def dynamic_indicators(G, tol=0.3):
    N = len(G)
    eff0 = nx.global_efficiency(G)
    S, R, H = {}, {}, {}
    for i in G.nodes:
        failed, affected, rounds = cascade_failure(G, i, tol)
        S[i] = len(failed)/N
        R[i] = len(affected)/N
        # 恢复难度: 按失效顺序依次恢复, 连通效率回到 90% 所需步数归一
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
            if nx.is_connected(tmp) and nx.global_efficiency(tmp) >= 0.9*eff0:
                restored = True; break
        H[i] = steps/N if restored else 1.0
    return dict(S=S, R=R, H=H)

# ---------------------------------------------------------------- CRITIC-TOPSIS
def critic_weights(M):
    X = np.asarray(M, dtype=float)
    Xn = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-12)
    std = Xn.std(0, ddof=1)
    R = np.corrcoef(Xn.T)
    R = np.nan_to_num(R)
    C = std * (1 - R).sum(1)
    return C / C.sum()

def topsis(M, w):
    X = np.asarray(M, dtype=float)
    V = X / np.sqrt((X**2).sum(0) + 1e-12) * w
    ideal, anti = V.max(0), V.min(0)
    dp = np.sqrt(((V-ideal)**2).sum(1)); dn = np.sqrt(((V-anti)**2).sum(1))
    return dn/(dp+dn+1e-12)

def proposed_score(topo, F, dyn, eta=0.3):
    """三维 CRITIC-TOPSIS"""
    nodes = list(F.index)
    T = pd.DataFrame({k: pd.Series(v) for k, v in topo.items()}).loc[nodes].fillna(0)
    D = pd.DataFrame({k: pd.Series(v) for k, v in dyn.items()}).loc[nodes].fillna(0)
    t_score = T.values @ critic_weights(T.values)
    f_score = F.values @ critic_weights(F.values)
    d_score = D.values @ critic_weights(D.values)
    M = np.column_stack([t_score, f_score, d_score])
    w = critic_weights(M)
    cc = topsis(M, w)
    return pd.Series(cc, index=nodes), dict(t=t_score, f=f_score, d=d_score, w3=w)

# ---------------------------------------------------------------- 基线方法
def baselines(G):
    out = {}
    out["DC"] = dict(G.degree(weight="flow_w"))
    out["BC"] = nx.betweenness_centrality(G, weight="cost_w")
    out["CC"] = nx.harmonic_centrality(G, distance="cost_w")
    try:
        out["EC"] = nx.eigenvector_centrality_numpy(G, weight="flow_w")
    except Exception:
        out["EC"] = nx.eigenvector_centrality(G, weight="flow_w", max_iter=2000)
    out["PR"] = nx.pagerank(G, weight="flow_w")
    out["KS"] = nx.core_number(G)
    # 有效距离接近中心性（EDCC）：该基线已退役（2026-09-18 按作者要求删除），
    # 原实现整块移除。本模块为统一版之前的旧管线，保留仅供历史口径复核。
    # TOPSIS4 (Du et al. 2014): 熵权 + TOPSIS 融合 DC/BC/CC/EC
    M = np.column_stack([np.array([out[k].get(n, 0) for n in nodes], float) for k in ["DC", "BC", "CC", "EC"]])
    Xn = M / (M.max(0) + 1e-12)
    p = Xn / (Xn.sum(0) + 1e-12)
    e = -(p*np.log(p+1e-12)).sum(0)/np.log(N)
    w4 = (1-e)/(1-e).sum()
    out["TOPSIS4"] = {n: c for n, c in zip(nodes, topsis(M, w4))}
    # FTOPSIS (Du et al. 2023 思想): O=利用率(度), S=移除后效率损失, D=1-聚类系数
    eff0 = nx.global_efficiency(G)
    O = {n: out["DC"][n] for n in nodes}
    clus = nx.clustering(G, weight="flow_w")
    Ssev = {}
    for n in nodes:
        H = G.copy(); H.remove_node(n)
        Ssev[n] = (eff0 - (nx.global_efficiency(H) if len(H) > 1 else 0)) / eff0
    Dd = {n: 1 - clus.get(n, 0) for n in nodes}
    M3 = np.column_stack([[O[n] for n in nodes], [Ssev[n] for n in nodes], [Dd[n] for n in nodes]])
    w3 = critic_weights(M3)
    out["FTOPSIS"] = {n: c for n, c in zip(nodes, topsis(M3, w3))}
    return out
