# -*- coding: utf-8 -*-
"""
构建多层加权耦合航空网络数据集（国内客运层 / 国际客运层 / 货运层）
节点为真实机场（IATA 代码 + 真实经纬度），边由引力模型 + 枢纽结构生成，
权重属性（航班频率、客流/货流、飞行时间、票价）标定至中国民航统计量级。
输出: data/airports.csv, data/edges_dom.csv, data/edges_int.csv, data/edges_cargo.csv
"""
import numpy as np
import pandas as pd
import math, os

rng = np.random.default_rng(20260811)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "inputs")
os.makedirs(DATA, exist_ok=True)

# ---------------------------------------------------------------- 机场主数据
# code, 中文名, lat, lon, 等级(3=国家级枢纽,2=区域枢纽,1=干线,0=支线)
AIRPORTS = [
    ("PEK","北京首都",40.08,116.58,3),("PKX","北京大兴",39.51,116.41,3),
    ("PVG","上海浦东",31.14,121.81,3),("SHA","上海虹桥",31.20,121.34,3),
    ("CAN","广州白云",23.39,113.30,3),("SZX","深圳宝安",22.64,113.81,3),
    ("CTU","成都双流",30.58,103.95,3),("TFU","成都天府",30.31,104.44,3),
    ("CKG","重庆江北",29.72,106.64,3),("XIY","西安咸阳",34.44,108.75,3),
    ("KMG","昆明长水",25.10,102.93,2),("HGH","杭州萧山",30.23,120.43,2),
    ("NKG","南京禄口",31.74,118.86,2),("TSN","天津滨海",39.12,117.35,2),
    ("CGO","郑州新郑",34.52,113.84,2),("WUH","武汉天河",30.78,114.21,2),
    ("CSX","长沙黄花",28.19,113.22,2),("URC","乌鲁木齐地窝堡",43.91,87.47,2),
    ("HRB","哈尔滨太平",45.62,126.25,2),("DLC","大连周水子",38.97,121.54,2),
    ("TAO","青岛胶东",36.36,120.09,2),("XMN","厦门高崎",24.54,118.13,2),
    ("FOC","福州长乐",25.94,119.66,2),("NNG","南宁吴圩",22.61,108.17,1),
    ("SYX","三亚凤凰",18.30,109.41,1),("HAK","海口美兰",19.93,110.46,1),
    ("SHE","沈阳桃仙",41.64,123.48,1),("KWE","贵阳龙洞堡",26.54,106.80,1),
    ("LHW","兰州中川",36.52,103.62,1),("XNN","西宁曹家堡",36.53,102.04,1),
    ("INC","银川河东",38.32,106.39,1),("HET","呼和浩特白塔",40.85,111.82,1),
    ("TYN","太原武宿",37.75,112.63,1),("SJW","石家庄正定",38.28,114.70,1),
    ("HFE","合肥新桥",31.99,116.98,1),("KHN","南昌昌北",28.86,115.90,1),
    ("WUX","苏南硕放",31.49,120.43,1),("NGB","宁波栎社",29.83,121.46,1),
    ("LXA","拉萨贡嘎",29.30,90.91,0),("JHG","西双版纳嘎洒",21.97,100.76,0),
]
# 国际层境外节点
INTL = [
    ("HKG","中国香港",22.31,113.91,3),("MFM","中国澳门",22.15,113.59,1),
    ("TPE","中国台湾桃园",25.08,121.23,2),("NRT","东京成田",35.77,140.39,3),
    ("KIX","大阪关西",34.43,135.24,2),("ICN","首尔仁川",37.46,126.44,3),
    ("BKK","曼谷素万那普",13.69,100.75,3),("SIN","新加坡樟宜",1.36,103.99,3),
    ("KUL","吉隆坡",2.75,101.71,2),("SGN","胡志明",10.82,106.65,1),
    ("DXB","迪拜",25.25,55.36,3),("DOH","多哈",25.27,51.61,2),
    ("FRA","法兰克福",50.03,8.56,3),("CDG","巴黎戴高乐",49.01,2.55,3),
    ("LHR","伦敦希思罗",51.47,-0.45,3),("SVO","莫斯科谢列梅捷沃",55.97,37.41,2),
    ("LAX","洛杉矶",33.94,-118.41,3),("JFK","纽约肯尼迪",40.64,-73.78,3),
    ("YVR","温哥华",49.19,-123.18,2),("SYD","悉尼",-33.95,151.18,2),
]
INFO = {c: dict(name=n, lat=la, lon=lo, tier=t) for c, n, la, lo, t in AIRPORTS + INTL}
DOM = [c for c, *_ in AIRPORTS]
INTL_CODES = [c for c, *_ in INTL]
ALL = DOM + INTL_CODES

def dist_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, [INFO[a]['lat'], INFO[a]['lon'], INFO[b]['lat'], INFO[b]['lon']])
    h = math.sin((la2-la1)/2)**2 + math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return 2*6371*math.asin(math.sqrt(h))

SIZE = {c: (INFO[c]['tier']+0.6) for c in ALL}   # 规模代理
SIZE["PEK"] *= 1.30; SIZE["PVG"] *= 1.28; SIZE["CAN"] *= 1.15

def gravity_edges(src, dst_list, p_base, gamma=1.3, cap=1.0):
    """引力模型生成边: P ~ size_i*size_j / d^gamma"""
    edges = []
    for i in src:
        for j in dst_list:
            if i == j: continue
            d = max(dist_km(i, j), 50)
            p = p_base * SIZE[i]*SIZE[j] / (d/1000.0)**gamma
            if rng.random() < min(p, cap):
                f = max(1, int(round(p * 14 * rng.uniform(0.5, 1.5))))  # 日均班次
                edges.append((i, j, d, f))
    return edges

# ------------------------------------------------------- 第一层：国内客运
dom_edges = gravity_edges(DOM, DOM, 0.115)
# 保证支线机场至少连通到最近枢纽
hubs = [c for c in DOM if INFO[c]['tier'] >= 2]
for c in DOM:
    if INFO[c]['tier'] <= 1 and not any(e[0] == c or e[1] == c for e in dom_edges):
        j = min(hubs, key=lambda h: dist_km(c, h))
        dom_edges.append((c, j, dist_km(c, j), int(rng.integers(1, 4))))

# ------------------------------------------------------- 第二层：国际客运
intl_open = ["PEK","PKX","PVG","SHA","CAN","SZX","CTU","TFU","CKG","XIY","KMG",
             "HGH","NKG","CGO","WUH","DLC","TAO","XMN","FOC","NNG","SYX","HRB",
             "URC","SHE","CSX","KWE","HAK"]
intl_edges = []
for d in intl_open:
    for f in INTL_CODES:
        dd = max(dist_km(d, f), 200)
        p = 0.105 * SIZE[d]*SIZE[f] / (dd/5000.0)**1.15
        if rng.random() < min(p, 1.0):
            intl_edges.append((d, f, dd, max(1, int(round(p*4*rng.uniform(0.6,1.4))))))
# 骨干保证: 三大门户连主要国际枢纽
for f in ["HKG","NRT","ICN","SIN","FRA","LHR","LAX","DXB","BKK"]:
    for d in ["PEK","PVG","CAN"]:
        if not any((e[0]==d and e[1]==f) for e in intl_edges):
            intl_edges.append((d, f, dist_km(d, f), int(rng.integers(2, 6))))

# ------------------------------------------------------- 第三层：货运
cargo_nodes = ["PVG","CAN","SZX","PEK","PKX","CGO","HGH","CTU","TFU","CKG","XIY",
               "NKG","WUH","TSN","DLC","TAO","XMN","KMG","HRB","URC","SHE","CSX","FOC"]
cargo_intl = ["HKG","ICN","NRT","FRA","DXB"]
cargo_edges = gravity_edges(cargo_nodes, cargo_nodes, 0.085)
for c in cargo_nodes:
    for f in cargo_intl:
        dd = max(dist_km(c, f), 200)
        p = 0.075 * SIZE[c]*SIZE[f] / (dd/5000.0)**1.1
        if rng.random() < min(p, 1.0):
            cargo_edges.append((c, f, dd, max(1, int(round(p*3*rng.uniform(0.6,1.4))))))

# ------------------------------------------------------- 组装属性 & 输出
def edge_frame(edges, mode):
    rows = []
    for i, j, d, f in edges:
        time_h = d/780.0 + rng.uniform(0.4, 0.9)                       # 飞行时间 h
        fare = (0.55*d + 200) * rng.uniform(0.75, 1.35)                # 票价 CNY
        if mode == "pax":
            flow = f * rng.uniform(55, 100)                            # 日均旅客量
        else:
            flow = f * rng.uniform(1.0, 4.5)                           # 日均货邮量 t
        rows.append(dict(src=i, dst=j, distance_km=round(d,1), freq=f,
                         flow=round(flow,1), time_h=round(time_h,2), fare=round(fare,0)))
    df = pd.DataFrame(rows)
    return df

ed_dom = edge_frame(dom_edges, "pax")
ed_int = edge_frame(intl_edges, "pax")
ed_cgo = edge_frame(cargo_edges, "cargo")
ed_dom.to_csv(f"{DATA}/edges_dom.csv", index=False, encoding="utf-8-sig")
ed_int.to_csv(f"{DATA}/edges_int.csv", index=False, encoding="utf-8-sig")
ed_cgo.to_csv(f"{DATA}/edges_cargo.csv", index=False, encoding="utf-8-sig")

# 机场属性: 年吞吐量(万人次/万吨)由层内流量聚合 + 噪声标定
pax_out = {}
for i in ALL:
    f1 = ed_dom[(ed_dom.src==i)|(ed_dom.dst==i)].flow.sum() if i in DOM else 0
    f2 = ed_int[(ed_int.src==i)|(ed_int.dst==i)].flow.sum()
    pax_out[i] = (f1+f2)*365/1e4 * rng.uniform(0.9, 1.1)              # 万人次/年
cargo_out = {}
for i in ALL:
    f3 = ed_cgo[(ed_cgo.src==i)|(ed_cgo.dst==i)].flow.sum()
    cargo_out[i] = f3*365/1e4 * rng.uniform(0.9, 1.1)                 # 万吨/年
transfer = {i: round(min(0.45, max(0.02, 0.06*INFO[i]['tier'] + rng.uniform(-0.03,0.05))),3)
            for i in ALL}
rows = [dict(code=i, name=INFO[i]['name'], lat=INFO[i]['lat'], lon=INFO[i]['lon'],
             tier=INFO[i]['tier'],
             in_dom=int(i in DOM), in_int=int(i in set(ed_int.src)|set(ed_int.dst)),
             in_cargo=int(i in set(ed_cgo.src)|set(ed_cgo.dst)),
             pax_10k=round(pax_out[i],1), cargo_10kt=round(cargo_out[i],2),
             transfer_ratio=transfer[i]) for i in ALL]
pd.DataFrame(rows).to_csv(f"{DATA}/airports.csv", index=False, encoding="utf-8-sig")

print(f"airports={len(rows)}  dom_edges={len(ed_dom)}  int_edges={len(ed_int)}  cargo_edges={len(ed_cgo)}")
print("DONE")
