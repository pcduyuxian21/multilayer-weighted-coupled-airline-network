# -*- coding: utf-8 -*-
"""
基于真实 FME 航班数据（2025 全年）构建 国内客运/国际客运/货运 三层加权网络
输入:
  fme_data/fme2025_merged_2.csv        593.6 万条航班记录（含实际机型）
  paper_output/全国机场四字码.csv       机场名称→ICAO
  paper_output/2025年全国机场吞吐量.xlsx
  paper_output/2025年全国主要机场国内、国际航线吞吐量.xlsx
  paper_output/中转衔接时间标准.xlsx     MCT/MACT 标准
  paper_output/机型及参考座位数.xlsx     机型→座位档
  paper_output/ACI_2025全球机场吞吐量数据.md  境外主要枢纽公开数据
  data/real/airports_of.dat            OpenFlights 坐标（ICAO→lat/lon）
输出: data/real/{airports, edges_dom, edges_int, edges_cargo}.csv + 统计报告
估算规则（论文中声明）:
  q_ij  = 班次 × 机型座位中值 × 客座率（按航线年班次分档，基准 0.851）
  货邮  = 班次 × (CGO_i+CGO_j)，全局缩放使总量与公报一致
  票价  = 国内 200+0.75×km；国际 1500+0.45×km
  r_i   = 满足 MCT ≤ 衔接 ≤ MACT 的航班对占比（衔接航班密度代理）
  境外主要枢纽属性：ACI 2025 Top 20 公开数据补充（其余境外机场按默认基准处理）
"""
import pandas as pd, numpy as np, os, re, math

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(BASE))
OUT = os.path.join(BASE, "data", "inputs", "real")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

# ---------------------------------------------------------- 1. 机型座位表
seats_raw = pd.read_excel(f"{BASE}/data/inputs/机型及参考座位数.xlsx")
# 座位档中值（默认）；灵敏度检验时可传入扰动后的 BAND
BAND_MID = {"60 座以下": 50, "61-150座": 105, "151-250座": 200, "251-500座": 375, "500座以上": 550}
BAND = BAND_MID.copy()
def norm_type(c):
    c = str(c).strip().upper()
    if len(c) == 4 and c[0] in "AB":
        c = c[1:]
    return c
SEAT = {norm_type(r["机型"]): BAND[r["参考座位数"]] for _, r in seats_raw.iterrows()}
ALIAS = {"322": "321", "32G": "320", "32H": "320", "32M": "320", "32R": "320", "32X": "320",
         "32Q": "321", "32B": "321", "73N": "738", "73B": "738", "73C": "738", "73F": "738",
         "73G": "738", "E90": "E190", "195": "E195", "ERJ": "E145", "7OP": "77W",
         "73H": "738", "73J": "739", "73K": "738"}
def seats_of(c):
    c = norm_type(c)
    if c in SEAT: return SEAT[c]
    if c in ALIAS and ALIAS[c] in SEAT: return SEAT[ALIAS[c]]
    return 160                       # 默认窄体机
print("座位表机型数:", len(SEAT))

# ---------------------------------------------------------- 1a. 客座率分档函数
# 基准：民航局 2025 年平均客座率 85.1%
# 按航线年频次分档：高频干线更高，低频支线更低
LF_BY_FREQ = {
    "dom": {"high": 0.90, "mid": 0.86, "low": 0.78},   # 国内：干线/次干线/支线
    "int": {"high": 0.88, "mid": 0.85, "low": 0.80},   # 国际：远程/中程/短程/低频
}
def load_factor(layer, freq, lf_base=0.851, thresholds=(1000, 200)):
    """
    按年班次分档返回客座率。
    thresholds=(1000,200): >=1000为 high, 200-999为 mid, <200为 low
    若 lf_base 不为 None，则三档以 lf_base 为中心缩放，保持均值接近 lf_base
    """
    tier = "high" if freq >= thresholds[0] else ("mid" if freq >= thresholds[1] else "low")
    if lf_base is None:
        return LF_BY_FREQ.get(layer, LF_BY_FREQ["dom"])[tier]
    # 以基准为中心，保持三档相对差异但均值接近 lf_base
    rel = {"high": 1.05, "mid": 1.00, "low": 0.92}
    raw = rel[tier]
    # 归一化使三档按典型占比加权后均值为 lf_base（典型 high:mid:low 航线数≈1:3:6）
    weights = {"high": 0.1, "mid": 0.3, "low": 0.6}
    base_rel = sum(weights[t] * rel[t] for t in rel)
    return lf_base * raw / base_rel

# ---------------------------------------------------------- 2. 坐标表
of = pd.read_csv(os.path.join(BASE, "data", "inputs", "airports_of.dat"), header=None, quoting=1,
                 usecols=[4, 5, 6, 7], names=["iata", "icao", "lat", "lon"])
COORD = {r.icao: (r.lat, r.lon) for _, r in of.iterrows() if isinstance(r.icao, str) and r.icao != "\\N"}
def dist_km(a, b):
    if a not in COORD or b not in COORD: return np.nan
    la1, lo1 = COORD[a]; la2, lo2 = COORD[b]
    la1, lo1, la2, lo2 = map(math.radians, [la1, lo1, la2, lo2])
    h = math.sin((la2-la1)/2)**2 + math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return 2*6371*math.asin(math.sqrt(h))

# ---------------------------------------------------------- 3. 读 FME 主数据
cols = ["passenger or cargo", "scheduled departure time", "scheduled arrival time",
        "actual departure airport", "actual departure time",
        "actual arrival airport", "actual arrival time", "actual aircraft type"]
FME_CSV = os.environ.get("FME_CSV") or os.path.join(BASE, "data", "inputs", "raw", "fme2025_merged_2.csv")
fme = pd.read_csv(FME_CSV, usecols=cols)
fme.columns = ["gj", "s_dep", "s_arr", "dep", "r_dep_t", "arr", "r_arr_t", "ac"]
fme = fme.dropna(subset=["dep", "arr", "gj"])
fme = fme[fme.dep != fme.arr]
fme["gj"] = fme["gj"].astype(int)
print("有效航班记录:", len(fme))

for c in ["s_dep", "s_arr", "r_dep_t", "r_arr_t"]:
    fme[c] = pd.to_datetime(fme[c], format="%Y-%m-%d %H:%M:%S", errors="coerce")
block = (fme["r_arr_t"] - fme["r_dep_t"]).dt.total_seconds()/3600
sblock = (fme["s_arr"] - fme["s_dep"]).dt.total_seconds()/3600
fme["block_h"] = block.fillna(sblock)
fme = fme[(fme.block_h > 0.3) & (fme.block_h < 20)]
fme["seats"] = fme["ac"].map(lambda c: seats_of(c) if pd.notna(c) else 160)

fme["layer"] = np.where(fme.gj == 2, "cargo",
                np.where(fme.dep.str.startswith("Z") & fme.arr.str.startswith("Z"), "dom", "int"))
print(fme["layer"].value_counts().to_dict())

# ---------------------------------------------------------- 4. 航线聚合
agg = (fme.groupby(["layer", "dep", "arr"])
          .agg(freq=("gj", "size"), time_h=("block_h", "mean"),
               seats_sum=("seats", "sum"))
          .reset_index())
agg["freq"] = agg.freq.astype(int)
# 分档客座率：按航线年频次设定，基准为民航局平均 0.851
agg["lf"] = [load_factor(l, f, lf_base=0.851) for l, f in zip(agg.layer, agg.freq)]
agg["pax_est"] = np.where(agg.layer != "cargo", agg.seats_sum * agg.lf, 0.0)
agg["distance_km"] = [dist_km(a, b) for a, b in zip(agg.dep, agg.arr)]
med_d = agg.distance_km.median()
agg["distance_km"] = agg.distance_km.fillna(med_d)
agg["fare"] = np.where(agg.layer == "int", 1500 + 0.45*agg.distance_km,
                                          200 + 0.75*agg.distance_km)
print("航线聚合:", agg.groupby("layer").size().to_dict())

# ---------------------------------------------------------- 5. 机场吞吐量对齐
code4 = pd.read_csv(f"{BASE}/data/inputs/全国机场四字码.csv", encoding="gbk")
def norm_name(s):
    s = str(s).replace("/", "").replace("国际机场", "").replace("机场", "").strip()
    return s
NAME2ICAO = {norm_name(r["机场名称"]): r["四字码"] for _, r in code4.iterrows()}

tp = pd.read_excel(f"{BASE}/data/inputs/2025年全国机场吞吐量.xlsx", skiprows=3)
tp = tp.rename(columns={tp.columns[0]: "raw_name", "本期完成": "pax",
                        "本期完成.1": "cargo", "本期完成.2": "flights"})
tp = tp[["raw_name", "pax", "cargo", "flights"]].dropna(subset=["raw_name"])
tp["key"] = tp.raw_name.map(norm_name)
tp["icao"] = tp.key.map(NAME2ICAO)
unmatched = tp[tp.icao.isna()]
print(f"吞吐量对齐: {tp.icao.notna().sum()}/{len(tp)}；未匹配: {unmatched.raw_name.tolist()[:10]}")
AP = tp.dropna(subset=["icao"]).set_index("icao")[["pax", "cargo", "flights"]]
AP.columns = ["pax_year", "cargo_year", "flights_year"]

# 国内/国际分项（主要机场）
tp2 = pd.read_excel(f"{BASE}/data/inputs/2025年全国主要机场国内、国际航线吞吐量.xlsx", skiprows=1)
tp2.columns = ["raw_name", "pax_tot", "pax_dom", "pax_int", "cargo_tot", "cargo_dom",
               "cargo_int", "fl_tot", "fl_dom", "fl_int"]
tp2 = tp2.dropna(subset=["raw_name"])
tp2["icao"] = tp2.raw_name.map(lambda s: NAME2ICAO.get(norm_name(s)))
AP2 = tp2.dropna(subset=["icao"]).set_index("icao")[["pax_dom", "pax_int", "cargo_dom", "cargo_int"]]
print("国内/国际分项对齐:", len(AP2), "个机场")

# ---------------------------------------------------------- 5b. ACI 2025 境外主要枢纽数据补充
# 解析 markdown 中的四个 Top 20 表格，提取 IATA→吞吐量的映射
IATA2ICAO = {r.iata: r.icao for _, r in of.iterrows()
             if isinstance(r.iata, str) and isinstance(r.icao, str) and r.icao != "\\N"}

def parse_aci_markdown(path):
    """从 ACI_2025全球机场吞吐量数据.md 提取 Top 20 机场数据，返回 DataFrame"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    records = []
    # 按表格名定位
    sections = [
        ("总旅客吞吐量", re.compile(r"## 三、表 1.*?\n\n\|(.*?)\n\n", re.S)),
        ("国际旅客吞吐量", re.compile(r"## 四、表 2.*?\n\n\|(.*?)\n\n", re.S)),
        ("货邮吞吐量", re.compile(r"## 五、表 3.*?\n\n\|(.*?)\n\n", re.S)),
        ("起降架次", re.compile(r"## 六、表 4.*?\n\n\|(.*?)\n\n", re.S)),
    ]
    for metric, pat in sections:
        m = pat.search(text)
        if not m:
            continue
        table = m.group(1)
        rows = [r for r in table.split("\n") if r.strip() and not r.strip().startswith("|---")]
        for r in rows[1:]:   # 跳过表头
            cells = [c.strip() for c in r.split("|")]
            if len(cells) < 6:
                continue
            # 机场字段形如 "TOKYO, JP (HND) 东京羽田" 或 "HONG KONG SAR, HK (HKG) 中国香港"
            airport_cell = cells[4]
            m_iata = re.search(r"\(([A-Z]{3})\)", airport_cell)
            if not m_iata:
                continue
            iata = m_iata.group(1)
            val_str = cells[5].replace(",", "").replace(" ", "")
            try:
                val = float(val_str)
            except ValueError:
                continue
            records.append({"iata": iata, "metric": metric, "value": val})
    df = pd.DataFrame(records)
    if df.empty:
        return df
    # 透视：每个机场保留各指标最大值
    pivot = df.pivot_table(index="iata", columns="metric", values="value", aggfunc="max")
    pivot = pivot.reset_index()
    pivot["icao"] = pivot["iata"].map(IATA2ICAO)
    pivot = pivot.dropna(subset=["icao"])
    return pivot

ACI = parse_aci_markdown(f"{BASE}/data/inputs/ACI_2025全球机场吞吐量数据.md")
print("ACI 可补充境外枢纽数:", len(ACI))
if len(ACI):
    print(ACI.head().to_string())

# 合并 ACI 数据到 AP（境外枢纽优先用 ACI 数据覆盖；中国机场保留国内公报，不被 ACI 覆盖）
CN_CODES = set(code4[code4["四字码"].str.startswith("Z", na=False)]["四字码"])
for _, r in ACI.iterrows():
    icao = r["icao"]
    if icao in CN_CODES:
        continue
    if pd.notna(r.get("总旅客吞吐量")) and (pd.isna(AP.pax_year.get(icao)) or AP.pax_year.get(icao) == 0):
        AP.loc[icao, "pax_year"] = r["总旅客吞吐量"]
    if pd.notna(r.get("货邮吞吐量")) and (pd.isna(AP.cargo_year.get(icao)) or AP.cargo_year.get(icao) == 0):
        AP.loc[icao, "cargo_year"] = r["货邮吞吐量"]
    if pd.notna(r.get("起降架次")) and (pd.isna(AP.flights_year.get(icao)) or AP.flights_year.get(icao) == 0):
        AP.loc[icao, "flights_year"] = r["起降架次"]
print("ACI 补充后，有 pax_year 的机场:", AP.pax_year.notna().sum())

# ---------------------------------------------------------- 6. 货邮量分摊
cargo_mask = agg.layer == "cargo"
CGO = AP.cargo_year.to_dict()
def cgo_of(x): return CGO.get(x, 0.0)
raw = agg.loc[cargo_mask, "freq"] * (agg.loc[cargo_mask, "dep"].map(cgo_of) +
                                     agg.loc[cargo_mask, "arr"].map(cgo_of))
scale = (AP.cargo_year.sum()/2) / raw.sum() if raw.sum() > 0 else 1.0
agg.loc[cargo_mask, "cargo_est"] = raw*scale
agg["cargo_est"] = agg["cargo_est"].fillna(0.0)
agg["flow"] = np.where(cargo_mask, agg["cargo_est"], agg["pax_est"])

# ---------------------------------------------------------- 7. 中转衔接密度 r_i（MCT/MACT 标准）
mct_std = pd.read_excel(f"{BASE}/data/inputs/中转衔接时间标准.xlsx")
MCT = {"DD": 50, "DI": 120, "ID": 120, "II": 160}
MACT = {"DD": 180, "DI": 360, "ID": 360, "II": 480}

ev = fme.loc[fme.gj == 1, ["dep", "arr", "r_dep_t", "r_arr_t"]].copy()
ev["dep_date"] = ev.r_dep_t.dt.floor("D")
ev["arr_date"] = ev.r_arr_t.dt.floor("D")
coupled = sorted((set(agg[agg.layer == "dom"].dep) | set(agg[agg.layer == "dom"].arr)) &
                 (set(agg[agg.layer == "int"].dep) | set(agg[agg.layer == "int"].arr)))
coupled = [c for c in coupled if c.startswith("Z")]
print("国内×国际共址机场数:", len(coupled))

def conn_density(ap_code, sample_step=7):
    """
    衔接航班密度: 可衔接对数 / 总对数（抽样每 7 天）
    同时返回 (ratio, ok, total)，其中 ok 为抽样日内可衔接对数，
    用于后续生成真实衔接航班数量 Q_i（年化 ≈ ok × 365/7）。
    """
    sub_dep = ev[(ev.dep == ap_code) & (ev.r_dep_t.dt.dayofyear % sample_step == 0)]
    sub_arr = ev[(ev.arr == ap_code) & (ev.r_arr_t.dt.dayofyear % sample_step == 0)]
    total, ok = 0, 0
    for day, gA in sub_arr.groupby("arr_date"):
        gD = sub_dep[sub_dep.dep_date == day]
        if len(gD) == 0: continue
        a_t = np.sort(gA.r_arr_t.values.astype("datetime64[s]").astype(np.int64))
        a_dom = (gA.arr.str.startswith("Z")).values
        d_t = np.sort(gD.r_dep_t.values.astype("datetime64[s]").astype(np.int64))
        d_dom = (gD.dep.str.startswith("Z")).values
        for t, dom_a in zip(a_t, a_dom):
            for_dom = d_dom if dom_a else ~d_dom
            # 简化：按 MCT=DD/DI 两档合并为最短 50/最长 360 窗口
            lo, hi = t + MCT["DD"]*60, t + MACT["DI"]*60
            l = np.searchsorted(d_t, lo); h = np.searchsorted(d_t, hi)
            ok += max(h - l, 0); total += len(d_t)
    ratio = ok/total if total else 0.0
    return ratio, ok, total

r_vals = {c: conn_density(c) for c in coupled}
# 年化衔接对数（每 7 天抽样 -> ×365/7）
Q_vals = {c: v[1] * (365.0/7.0) for c, v in r_vals.items()}
ratio_vals = {c: v[0] for c, v in r_vals.items()}
print("r_i / Q_i 计算完成，示例:", {k: (round(ratio_vals[k], 3), int(Q_vals.get(k, 0))) for k in list(ratio_vals)[:5]})

# ---------------------------------------------------------- 8. 输出
ap_all = sorted(set(agg.dep) | set(agg.arr))
of_name = {}
rows = []
for c in ap_all:
    la, lo = COORD.get(c, (np.nan, np.nan))
    is_china = int(c.startswith("Z") or c in CN_CODES)
    rows.append(dict(
        code=c, name=next((k for k, v in NAME2ICAO.items() if v == c), c),
        lat=la, lon=lo,
        is_china=is_china,
        in_dom=int(c in set(agg[agg.layer == "dom"].dep) or c in set(agg[agg.layer == "dom"].arr)),
        in_int=int(c in set(agg[agg.layer == "int"].dep) or c in set(agg[agg.layer == "int"].arr)),
        in_cargo=int(c in set(agg[agg.layer == "cargo"].dep) or c in set(agg[agg.layer == "cargo"].arr)),
        pax_year=AP.pax_year.get(c, np.nan), cargo_year=AP.cargo_year.get(c, np.nan),
        flights_year=AP.flights_year.get(c, np.nan),
        pax_dom=AP2.pax_dom.get(c, np.nan) if c in AP2.index else np.nan,
        pax_int=AP2.pax_int.get(c, np.nan) if c in AP2.index else np.nan,
        transfer_ratio=ratio_vals.get(c, np.nan),
        transfer_Q=Q_vals.get(c, np.nan),
        aci_supplemented=int(c in ACI["icao"].values) if len(ACI) else 0))
apdf = pd.DataFrame(rows)
apdf.to_csv(f"{OUT}/airports.csv", index=False, encoding="utf-8-sig")

for l, name in [("dom", "edges_dom"), ("int", "edges_int"), ("cargo", "edges_cargo")]:
    sub = agg[agg.layer == l][["dep", "arr", "freq", "time_h", "seats_sum", "flow", "fare", "distance_km"]]
    sub = sub.rename(columns={"dep": "src", "arr": "dst"})
    sub["flow"] = sub.flow.round(1); sub["time_h"] = sub.time_h.round(2)
    sub["seats_sum"] = sub.seats_sum.round(1)
    sub["fare"] = sub.fare.round(0); sub["distance_km"] = sub.distance_km.round(1)
    sub.to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name}: {len(sub)} 条航线, 节点 {len(set(sub.src)|set(sub.dst))}")
print("DONE")
