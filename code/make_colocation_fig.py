# -*- coding: utf-8 -*-
"""绘制 2.1.4 节"物理共址层间耦合机制"示意图（中英双版本，三层上下排列）。

要点：
  · 三层平面上下排列（国内客运 G_D / 国际客运 G_I / 货运 G_C），每层 8 个节点；
  · 同一机场在各层的拷贝**同 (u,v) 纵向对齐**，层间以虚线耦合边相连；
    共址形态：ZBAA 三层（红）/ ZGGG、ZUUU 国内—国际 / VHHH 国际—货运 / ZSPD 国内—货运（跨层弧线）；
  · 国际客运层与货运层均含国外机场（RJTT、KLAX、OMDB、RKSI；RJAA、KMEM、PANC、VHHH）；
  · 全部节点标注 ICAO 四字码；层内边取稀疏树状，消除线线交叉；
  · 不附公式与机理注记（交由图注说明）；**无图内标题**（标题交由图注）；
    图例置于图下方，**2 行 × 2 列等分拉伸**（列优先填充，传入序 [1,3,2,4] 以呈逐行阅读顺序）。

配色与全套实验图一致：层色取方法色板蓝/紫/绿（#2E86AB/#8E44AD/#27AE60），
焦点红 #C0392B（同 Proposed），层内航线边 #8fb8d8（同图 2）。

产出：图/pdf/fig_sec214_colocation_en.pdf(+png 300dpi)
      图/figures/fig_sec214_colocation_zh.png(300dpi)
运行：D:/Python/Python310/python.exe 实验材料/程序/make_colocation_fig.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PDF = os.path.join(BASE, "figures", "pdf")
OUT_FIG = os.path.join(BASE, "figures", "png")
os.makedirs(OUT_PDF, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

# ---------------- 几何：三层上下排列的等距平面 ----------------
SH, VS = 0.72, 0.95                    # 剪切 / 透视压缩
U_MAX, V_MAX = 13.5, 2.0
Y0 = {"dom": 5.4, "int": 2.7, "cargo": 0.0}   # 层间净距 0.8（原 0.6），三层不再显得拥挤


def P(l, u, v):
    return (u + SH * v, Y0[l] + VS * v)


COL = {"dom": "#2E86AB", "int": "#8E44AD", "cargo": "#27AE60"}
DARK = {"dom": "#1B4F72", "int": "#4A235A", "cargo": "#145A32"}
RED, EDGE_IN, EDGE_CPL = "#C0392B", "#8fb8d8", "#34495E"

# ---------------- 节点（同一机场各层取相同 (u,v) → 纵向对齐） ----------------
NODES = {
    "dom": [("ZBAA", 6.4, 0.95, "feat"), ("ZGGG", 10.2, 0.55, "norm"),
            ("ZUUU", 4.2, 0.30, "norm"), ("ZSPD", 8.2, 1.55, "norm"),
            ("ZUCK", 2.2, 1.25, "norm"), ("ZWWW", 0.6, 0.60, "norm"),
            ("ZPPP", 12.0, 1.15, "norm"), ("ZLXY", 11.2, 0.20, "norm")],
    "int": [("ZBAA", 6.4, 0.95, "feat"), ("ZGGG", 10.2, 0.55, "norm"),
            ("ZUUU", 4.2, 0.30, "norm"), ("VHHH", 12.2, 0.95, "norm"),
            ("RJTT", 8.6, 1.45, "norm"), ("KLAX", 2.0, 1.45, "norm"),
            ("OMDB", 0.6, 0.35, "norm"), ("RKSI", 13.2, 0.30, "norm")],
    "cargo": [("ZBAA", 6.4, 0.95, "feat"), ("ZSPD", 8.2, 1.55, "norm"),
              ("VHHH", 12.2, 0.95, "norm"), ("RJAA", 9.9, 0.25, "norm"),
              ("KMEM", 3.4, 1.45, "norm"), ("PANC", 1.0, 0.60, "norm"),
              ("ZSHC", 4.6, 0.25, "norm"), ("ZSCN", 12.8, 1.70, "norm")],
}
# 层内航线边（稀疏树状，避免交叉）
EDGES = {
    "dom": [("ZBAA", "ZGGG"), ("ZBAA", "ZUUU"), ("ZUUU", "ZWWW"),
            ("ZBAA", "ZSPD"), ("ZSPD", "ZPPP"), ("ZBAA", "ZUCK"),
            ("ZGGG", "ZLXY")],
    "int": [("ZBAA", "ZGGG"), ("ZBAA", "ZUUU"), ("ZUUU", "KLAX"),
            ("KLAX", "OMDB"), ("ZBAA", "RJTT"), ("ZGGG", "VHHH"),
            ("VHHH", "RKSI")],
    "cargo": [("ZBAA", "ZSPD"), ("ZSPD", "RJAA"), ("RJAA", "VHHH"),
              ("ZBAA", "ZSHC"), ("ZBAA", "KMEM"), ("KMEM", "PANC"),
              ("VHHH", "ZSCN")],
}


def node_xy(l, code):
    for c, u, v, _ in NODES[l]:
        if c == code:
            return P(l, u, v)
    raise KeyError(code)


# ---------------- 文案（中 / 英） ----------------
TXT = {
    "en": dict(
        plane={"dom": "Domestic passenger layer  $G_D$",
               "int": "International passenger layer  $G_I$",
               "cargo": "Cargo layer  $G_C$"},
        leg=["Route edge within a layer", "Inter-layer coupling edge ($c_i$)",
             "Node copy present in one layer",
             "Copies of the same physical airport"]),
    "zh": dict(
        plane={"dom": "国内客运层  $G_D$", "int": "国际客运层  $G_I$",
               "cargo": "货运层  $G_C$"},
        leg=["层内航线边", "层间耦合边（权重 $c_i$）", "单层节点拷贝",
             "同一物理机场的层拷贝"]),
}


def draw(lang):
    t = TXT[lang]
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    ax.set_xlim(-0.8, 15.6)
    ax.set_ylim(-2.02, 7.60)   # 上边界容纳拉大后的顶层；下边界收紧以减小图例与主图的间距
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- 三层平面 ----
    for l in ("dom", "int", "cargo"):
        pts = [P(l, 0, 0), P(l, U_MAX, 0), P(l, U_MAX, V_MAX), P(l, 0, V_MAX)]
        ax.add_patch(Polygon(pts, closed=True, fc=COL[l], ec=COL[l],
                             alpha=0.10, lw=1.5, zorder=1))
        lx, ly = P(l, 0.05, -0.05)
        ax.text(lx, ly, t["plane"][l], ha="left", va="top", fontsize=9.5,
                color=DARK[l], fontweight="bold", zorder=2)

    # ---- 层内航线边 ----
    for l in ("dom", "int", "cargo"):
        for a, b in EDGES[l]:
            (x1, y1), (x2, y2) = node_xy(l, a), node_xy(l, b)
            ax.plot([x1, x2], [y1, y2], color=EDGE_IN, lw=1.3, alpha=0.8,
                    zorder=2)

    # ---- 层间耦合边 ----
    z = {l: node_xy(l, "ZBAA") for l in ("dom", "int", "cargo")}
    for a, b in (("dom", "int"), ("int", "cargo")):
        ax.plot([z[a][0], z[b][0]], [z[a][1], z[b][1]], color=RED, lw=2.0,
                ls=(0, (5, 3)), zorder=4)
    ax.add_patch(FancyArrowPatch(z["dom"], z["cargo"],
                                 connectionstyle="arc3,rad=0.20", color=RED,
                                 lw=1.5, ls=(0, (5, 3)), alpha=0.9,
                                 arrowstyle="-", zorder=3))
    # 两层共址：相邻层直线，跨层用弧线
    for code, a, b, rad in (("ZGGG", "dom", "int", None),
                            ("ZUUU", "dom", "int", None),
                            ("VHHH", "int", "cargo", None),
                            ("ZSPD", "dom", "cargo", -0.16)):
        p1, p2 = node_xy(a, code), node_xy(b, code)
        if rad is None:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=EDGE_CPL, lw=1.5,
                    ls=(0, (5, 3)), alpha=0.9, zorder=4)
        else:
            ax.add_patch(FancyArrowPatch(p1, p2,
                                         connectionstyle="arc3,rad=%.2f" % rad,
                                         color=EDGE_CPL, lw=1.5,
                                         ls=(0, (5, 3)), alpha=0.9,
                                         arrowstyle="-", zorder=3))

    # ---- 节点与四字码 ----
    for l in ("dom", "int", "cargo"):
        for code, u, v, kind in NODES[l]:
            x, y = P(l, u, v)
            r = 0.28 if kind == "feat" else 0.22
            fc = RED if kind == "feat" else COL[l]
            ax.add_patch(Circle((x, y), r, fc=fc, ec="white", lw=1.2,
                                alpha=0.95, zorder=5))
            ax.text(x, y + r + 0.12, code, ha="center", va="bottom",
                    fontsize=8.0, color="#222222",
                    fontweight="bold" if kind == "feat" else "normal",
                    bbox=dict(fc="white", ec="none", pad=0.06, alpha=0.85),
                    zorder=6)

    # ---- 图例：图下方 2 行 × 2 列横排拉伸 ----
    handles = [
        Line2D([0], [0], color=EDGE_IN, lw=1.8),
        Line2D([0], [0], color=EDGE_CPL, lw=1.6, ls="--"),
        Line2D([0], [0], marker="o", color="none", mfc="white",
               mec=EDGE_CPL, ms=8, lw=0),
        Line2D([0], [0], marker="o", color="none", mfc=RED, mec=RED, ms=8,
               lw=0)]
    # 说明：第一版图例名称较长，一行四列（四等分）时每列仅 ~159px 而最长项需 ~252px，
    # 必然压字；改为 2 行 × 2 列等分拉伸后每列 ~340px，字号可保持 9 与节点标签协调。
    # matplotlib 图例按「列优先」填充；为让 2×2 呈现逐行阅读顺序（1 2 / 3 4），
    # 传入顺序改为 [1, 3, 2, 4]
    order = [0, 2, 1, 3]
    lg = ax.legend([handles[i] for i in order], [t["leg"][i] for i in order],
                   loc="lower center", ncol=2,
                   mode="expand", bbox_to_anchor=(0.0, 0.0, 1.0, 0.16),
                   fontsize=9, frameon=False, handlelength=1.8,
                   columnspacing=1.8, handletextpad=0.5)
    lg.set_zorder(8)
    return fig


def save_fig(fig, path, dpi=None):
    """保存；若目标被占用（如在阅读器中打开），退写 -new 副本并提示。"""
    kw = dict(bbox_inches="tight")
    if dpi:
        kw["dpi"] = dpi
    try:
        fig.savefig(path, **kw)
        print("[ok]", os.path.basename(path))
        return path
    except PermissionError:
        alt = path.replace(".pdf", "-new.pdf").replace(".png", "-new.png")
        fig.savefig(alt, **kw)
        print("[warn] %s 被占用，已另存 %s"
              % (os.path.basename(path), os.path.basename(alt)))
        return alt


# 英文版：PDF + PNG
fig = draw("en")
save_fig(fig, os.path.join(OUT_PDF, "fig_sec214_colocation_en.pdf"))
save_fig(fig, os.path.join(OUT_PDF, "fig_sec214_colocation_en.png"), dpi=300)
plt.close(fig)

# 中文版：PNG
fig = draw("zh")
save_fig(fig, os.path.join(OUT_FIG, "fig_sec214_colocation_zh.png"), dpi=300)
plt.close(fig)
print("DONE")
