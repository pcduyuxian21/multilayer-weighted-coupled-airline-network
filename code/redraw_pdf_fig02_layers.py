# -*- coding: utf-8 -*-
"""重绘论文图 2（三层加权航空网络拓扑）· 英文 PDF 版，每层一个文件。

绘图口径与 run_experiments_real.py 的图1（三层网络可视化）完全一致：
  节点位置 = 经纬度；节点大小 ∝ 加权度 flow_w（20 + 600·d/max_d）；
  边宽 = 0.3 + 2.0·flow_w；边色 #8fb8d8、alpha 0.45；
  标注节点大小前十的机场（英文图件注 ICAO 四字码，避免中文机场名）。

产出：figures/pdf/fig02a_domestic.pdf / fig02b_international.pdf / fig02c_cargo.pdf
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig02_layers.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import use_fontsize, post_layout
use_fontsize(14)                       # ★ 作者 2026-10-14 指令：全图 14 号字

# ★ 作者 2026-10-14 第三轮指令（12）：不再按“加权度前 15%”标注（数量过多且互相重叠），
#   改为只标注**节点大小前十**（即加权度最大的十个机场）的名称。
TOPN_LABEL = 10
FS_LABEL = 14          # 与 use_fontsize(14) 一致：避让度量必须用最终字号
from matplotlib.transforms import Bbox

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods_real import LAYERS, load_real_data, build_layers_real

OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)

ap, eds = load_real_data()
graphs = build_layers_real(ap, eds, a1=0.4, a2=0.6, b1=0.35, b2=0.35, b3=0.30)
pos = {c: (ap.lon.get(c, 0), ap.lat.get(c, 0)) for c in ap.index}

TITLE = {"dom": "(a) Domestic passenger layer",
         "int": "(b) International passenger layer",
         "cargo": "(c) Cargo layer"}
FNAME = {"dom": "fig02a_domestic.pdf",
         "int": "fig02b_international.pdf",
         "cargo": "fig02c_cargo.pdf"}

for l in LAYERS:
    g = graphs[l]
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for u, v, d in g.edges(data=True):
        if u in pos and v in pos:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color="#8fb8d8", lw=0.3 + 2.0 * d["flow_w"], alpha=0.45, zorder=1)
    degs = dict(g.degree(weight="flow_w"))
    if degs:
        maxd = max(degs.values())
        ax.scatter([pos[n][0] for n in g if n in pos],
                   [pos[n][1] for n in g if n in pos],
                   s=[20 + 600 * degs[n] / maxd for n in g if n in pos],
                   c="#c0392b", alpha=0.7, zorder=2,
                   edgecolors="white", linewidths=0.5)
    ax.set_title(TITLE[l] + "   (%d nodes, %d edges)"
                 % (g.number_of_nodes(), g.number_of_edges()), fontsize=11)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.25)
    # ⚠ 版式先定型，标注放到「写盘前」由 post_layout 回调放置：
    #   tight_layout 之后还会再算一次版式，脚本里提前排的位置会被打乱。
    fig.tight_layout()
    if degs:
        lab = [n for n in sorted(degs, key=degs.get, reverse=True)[:TOPN_LABEL]
               if n in pos]
        # 同城/近邻机场（如 ZBAA–ZBAD、VHHH–ZGSZ、ZGGG–ZGSZ）经纬度几乎重合，
        # 14 号字下必然压字：由 post_layout 回调在写盘前做像素级避让放置。

        def _place_labels(fig_, renderer):
            """逐个标签用「像素螺旋」候选位找第一个不与已放标签交叠的位置。

            之所以按像素而不是按经纬度给候选：网线图上同是 3° 经度偏移，
            在高纬与低纬的实际间距能差一倍以上，经纬度候选位不可靠。
            """
            ax_ = fig_.axes[0]
            for t in list(ax_.texts):
                t.remove()
            inv = ax_.transData.inverted()
            # 候选：半径 0→78 px × 每圈 12 个方向（由近及远逐一试）
            def _cand_px():
                yield (0, 0)
                for rad in (20, 30, 42, 56, 70, 78):
                    for k in range(12):
                        a = 2 * np.pi * k / 12.0
                        yield (rad * np.cos(a), rad * np.sin(a))

            def _hit(bb, boxes):
                for pb in boxes:
                    it = Bbox.intersection(bb, pb)
                    if it is None or it.width <= 0 or it.height <= 0:
                        continue
                    if it.width * it.height >= 0.06 * min(
                            bb.width * bb.height, pb.width * pb.height):
                        return True
                return False

            placed = []
            for n in lab:
                x0, y0 = pos[n]
                p0 = ax_.transData.transform((x0, y0))
                for dpx, dpy in _cand_px():
                    x1, y1 = inv.transform((p0[0] + dpx, p0[1] + dpy))
                    t = ax_.annotate(n, (x0, y0), xytext=(x1, y1),
                                     fontsize=FS_LABEL, zorder=3)
                    fig_.canvas.draw()
                    bb = t.get_window_extent(renderer)
                    if not _hit(bb, placed):
                        placed.append(bb)
                        break
                    t.remove()
                else:                           # 极端情况：回到原位
                    t = ax_.annotate(n, pos[n], fontsize=FS_LABEL, zorder=3)
                    placed.append(t.get_window_extent(renderer))

        post_layout(FNAME[l], _place_labels)
    fig.savefig(os.path.join(OUT, FNAME[l]), bbox_inches="tight")
    plt.close(fig)
    print("[ok]", FNAME[l])

print("DONE fig02")
