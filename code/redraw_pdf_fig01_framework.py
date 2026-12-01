# -*- coding: utf-8 -*-
"""重绘论文图 1（方法总体框架图）· 英文版（2026-10-19 第四版：14 号字 + 单倍行距）。

设计要求（作者 2026-10-19）：
  · 框内文字统一 14 号，其余文字（栏标题 / 节号 / 虚线框 / 输出框 / 面板字母）
    按同一比例相应放大（比例 K = 14 / 8.6，即上一版字号 × 1.63）；
  · 框内文字行间距 = 单倍行距（linespacing = 1.0，行高 = 字号）；
  · 框体尺寸按「文字实测宽度 × 行数 × 单倍行高 + 内边距」自动生成，
    不再手工硬编码坐标，保证 14 号字下不溢出、也不留大块空白；
  · 图中文字严格依据论文 §2 编写（含公式编号），风格配色沿用全文 NPG 色板。

坐标单位 = 印刷点（pt），1 数据单位 = 1 pt，故字号可直接参与几何计算。

结构（2026-10-19 起拆分，供 PPT 版共用）：
  build_layout() —— 文字量测 + 框体几何 + 行列布局（纯数据，不绘图）；
  draw(L)       —— 按 L 绘制 matplotlib 版并落盘；
  make_fig01_pptx.py 通过 `from redraw_pdf_fig01_framework import build_layout`
  复用同一份内容与几何，保证 PDF/PNG/PPT 三个版本永不漂移。

产出：
  figures/pdf/fig01_framework.pdf（矢量版）
  figures/pdf/fig01_framework.png（300 dpi 位图）
  paper_en_csf_latex/figures/fig01.png（同步覆盖，供 main.tex 引用）
运行：D:/Python/Python310/python.exe 实验材料/程序/redraw_pdf_fig01_framework.py
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_fig_style import C_HL, C_GRP3, NPG   # 全文统一色板

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = 实验材料/
ROOT = os.path.dirname(BASE)                                          # = 交付树根
OUT = os.path.join(BASE, "figures", "pdf")
os.makedirs(OUT, exist_ok=True)
TEX_FIG = os.path.join(BASE, "figures", "manuscript", "fig01.png")

# ------------------------------------------------------------- 字号（pt）
FS_BOX = 14.0            # 框内文字（作者指定）
K = FS_BOX / 8.6         # 相对上一版的放大比例
FS_HDR = round(10.0 * K)          # 栏标题       16
FS_SEC = round(7.4 * K)           # 节号         12
FS_DASH = round(7.6 * K, 1)       # 虚线说明框   12.4
FS_OUT = round(10.5 * K, 1)       # 输出框       17.5
FS_LET = FS_HDR + 2               # 面板字母     18

LINE_SP = 1.0            # 单倍行距
PADX = 0.55 * FS_BOX     # 框内左右留白
PADY = 0.42 * FS_BOX     # 框内上下留白

# ------------------------------------------------------------- 配色（NPG 系）
C_DATA = NPG[5]          # #8491B4 蓝灰   —— 数据
C_NET = "#2F8CA3"        # NPG[1] #4DBBD5 加深（保证白底可读）—— 网络模型
C_TOPO, C_FUNC, C_DYN = C_GRP3             # 三维：#3C5488 / #00A087 / #E64B35
C_FINAL = C_HL           # #C0392B        —— 综合评估与输出（本文方法高亮红）
C_NOTE = "#7F8C8D"       # 虚线说明框


def _tint(hexc, f=0.10):
    """把颜色向白色稀释到 f 比例，作为填充色。"""
    r = int(hexc[1:3], 16) / 255.0
    g = int(hexc[3:5], 16) / 255.0
    b = int(hexc[5:7], 16) / 255.0
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


# ============================================================= 文字量测
# 先在临时画布上量出每行文字的真实宽度（pt），再据此定框宽，避免 14 号字溢出。
_scratch = plt.figure(figsize=(8, 6), dpi=100)
_sax = _scratch.add_axes([0, 0, 1, 1])
_sax.axis("off")
_srend = _scratch.canvas.get_renderer()


def measure(s, fs, weight="normal"):
    """返回字符串 s 在 fs 号字下的渲染宽度（pt）。"""
    t = _sax.text(0.5, 0.5, s, fontsize=fs, weight=weight,
                  ha="center", va="center", linespacing=LINE_SP)
    _scratch.canvas.draw()
    w = t.get_window_extent(_srend).width / 100.0 * 72.0
    t.remove()
    return w


def block(text, fs, bold_first):
    """按单倍行距量出一段多行文字所需的 (宽, 高)，单位 pt。"""
    lines = text.split("\n")
    n = len(lines)
    w = max(measure(ln, fs, "bold" if (k == 0 and bold_first) else "normal")
            for k, ln in enumerate(lines))
    return w, n * fs * LINE_SP


class Box(object):
    """一个内容框（几何由文字实测结果决定）。"""

    def __init__(self, text, ec, fs=FS_BOX, bold_first=True, solid=False):
        self.text = text
        self.ec = ec
        self.fs = fs
        self.bold_first = bold_first
        self.solid = solid
        tw, th = block(text, fs, bold_first)
        self.w = tw + 2 * PADX
        self.h = th + 2 * PADY
        self.x = self.y = 0.0

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


# 栏首：面板字母 + 标题（彩色加粗，可两行）+ 灰色节号
HEADERS = [
    ("a", "Data and preprocessing", "Section 2.1.1", C_DATA),
    ("b", "Multilayer weighted coupled\nairline network model",
     "Sections 2.1.2–2.1.4", C_NET),
    ("c", "Three-dimensional evaluation", "Sections 2.2.1–2.2.3", "#444444"),
    ("d", "CRITIC–TOPSIS evaluation", "Section 2.2.4", C_FINAL),
]


# ============================================================= 布局（纯数据）
def build_layout():
    """内容 + 几何（单位 pt，y 轴向上）。供 matplotlib 版与 PPT 版共用。"""
    # ---- 内容（严格对应 main.tex §2，$...$ 为 mathtext 记号）----
    A1 = Box("Raw air transportation data\n"
             "flight schedules · airport throughput\n"
             "transfer connection standards\n"
             "(MCT–MACT) · aircraft seat bands", C_DATA)
    A2 = Box("Min–max normalization\n"
             "cost-type indicators (Eq. 1)\n"
             "benefit-type indicators (Eq. 2)", C_DATA)

    B1 = Box("Three-layer weighted network\n"
             "domestic passenger $G_D$\n"
             "international passenger $G_I$  ·  cargo $G_C$", C_NET)
    B2 = Box("Flow–cost dual-weight scheme\n"
             "flow weight $w^F_{ij}$ (Eq. 3)\n"
             "cost weight $w^C_{ij}$ (Eq. 4)", C_NET)
    B3 = Box("Inter-layer coupling mechanism\n"
             "co-located coupling edges\n"
             "weight $c_i$ (Eq. 5)\n"
             "supra-adjacency matrix $\\mathbf{A}$", C_NET)

    C1 = Box("Topology dimension\n"
             "MDC (Eq. 7) · MBC (Eq. 8) · MEC (Eq. 9)\n"
             "CRITIC $\\rightarrow$ topology score $T_i$", C_TOPO)
    C2 = Box("Function dimension\n"
             "pax · cargo · rev · share\n"
             "transfer · connect (Eqs. 10–14)\n"
             "CRITIC $\\rightarrow$ function score $F_i$", C_FUNC)
    C3 = Box("Dynamics dimension\n"
             "load–capacity cascading failure on the\n"
             "co-location coupled supra-graph (Eq. 15)\n"
             "$S$ · $R$ · $E_{\\mathrm{drop}}$ · $LCC_{\\mathrm{drop}}$ (Eqs. 16–22)\n"
             "CRITIC $\\rightarrow$ dynamics score $D_i$", C_DYN)

    D = Box("Evaluation matrix\n"
            "$X=[T_i,\\ F_i,\\ D_i]$\n"
            "CRITIC objective weighting (Eq. 23)\n"
            "validation-driven calibration\n"
            "$w_3=[w_T,w_F,w_D]=[0.1,\\ 0.1,\\ 0.8]$\n"
            "TOPSIS ranking\n"
            "relative closeness $CC_i$ (Eq. 24)", C_FINAL, bold_first=False)

    OUTB = Box("Final airport\nimportance ranking", C_FINAL,
               fs=FS_OUT, bold_first=False, solid=True)

    BENCH = Box("External validation benchmarks\n"
                "SIR spreading accuracy (Kendall $\\tau$)\n"
                "Top-35% node-removal robustness (AUC)", C_NOTE, fs=FS_DASH)

    # ---- 行列布局 ----
    GAP_X, GAP_Y = 46.0, 18.0          # 列间距 / 行间距
    MARGIN = 10.0
    HEADER_H = 2 * FS_HDR * LINE_SP + FS_SEC * LINE_SP + 30   # 栏首区高度
    BENCH_GAP = 26.0                   # 虚线框与主体之间

    cols = [[A1, A2], [B1, B2, B3], [C1, C2, C3], [D]]
    w_col = [max(b.w for b in c) for c in cols]
    w_col.append(OUTB.w)               # 末列为输出框

    # 行高 = 该行内最高框（三行：a1/b1/c1、a2/b2/c2、—/b3/c3）
    rows = [[A1, B1, C1], [A2, B2, C2], [None, B3, C3]]
    h_row = [max((b.h for b in r if b is not None), default=0.0) for r in rows]
    H_BODY = sum(h_row) + GAP_Y * (len(h_row) - 1)

    W = 2 * MARGIN + sum(w_col) + GAP_X * (len(w_col) - 1)
    H = 2 * MARGIN + HEADER_H + H_BODY + BENCH_GAP + BENCH.h

    # 列 x
    x_cols, x = [], MARGIN
    for w in w_col:
        x_cols.append(x)
        x += w + GAP_X

    # 行 y（自上而下）
    y_top = H - MARGIN - HEADER_H
    y_rows, y = [], y_top
    for h in h_row:
        y_rows.append(y - h)          # 该行底部 y
        y -= h + GAP_Y

    for ci, col in enumerate(cols):
        for b in col:
            b.x = x_cols[ci] + (w_col[ci] - b.w) / 2
    for ri, r in enumerate(rows):
        for b in r:
            if b is None:
                continue
            b.y = y_rows[ri] + (h_row[ri] - b.h) / 2      # 行内垂直居中

    # d 栏：单框贯通三行
    D.x = x_cols[3]
    D.y = y_rows[-1]
    D.h = H_BODY
    # 输出框：与 d 栏垂直居中
    OUTB.x = x_cols[4]
    OUTB.y = D.y + (H_BODY - OUTB.h) / 2
    # 虚线说明框：居 d 栏 + 输出框之下
    BENCH.x = (D.x + OUTB.x + OUTB.w) / 2 - BENCH.w / 2
    BENCH.y = MARGIN

    plt.close(_scratch)
    return dict(A1=A1, A2=A2, B1=B1, B2=B2, B3=B3, C1=C1, C2=C2, C3=C3,
                D=D, OUTB=OUTB, BENCH=BENCH, HEADERS=HEADERS,
                x_cols=x_cols, w_col=w_col, W=W, H=H, y_top=y_top,
                H_BODY=H_BODY, MARGIN=MARGIN)


# ============================================================= matplotlib 绘图
def draw(L):
    W, H = L["W"], L["H"]
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def draw_box(b, dashed=False):
        fc = b.ec if b.solid else ("#FAFAFA" if dashed else _tint(b.ec))
        ax.add_patch(FancyBboxPatch((b.x, b.y), b.w, b.h,
                                    boxstyle="round,pad=%.2f" % (0.35 * b.fs / 14.0),
                                    fc=fc, ec=b.ec, lw=1.6,
                                    ls=(0, (5, 3.5)) if dashed else "-"))
        lines = b.text.split("\n")
        n = len(lines)
        # 单倍行距：行高 = 字号，整块垂直居中
        y0 = b.cy + (n - 1) * b.fs * LINE_SP / 2.0
        tc = "#FFFFFF" if b.solid else ("#555555" if dashed else "#1a1a1a")
        for k, ln in enumerate(lines):
            ax.text(b.cx, y0 - k * b.fs * LINE_SP, ln,
                    ha="center", va="center", fontsize=b.fs, color=tc,
                    linespacing=LINE_SP,
                    weight=("bold" if (k == 0 and b.bold_first) else "normal"))

    def draw_header(x, w, letter, title, sec, ec):
        ax.plot([x, x + w], [H - L["MARGIN"] - 2, H - L["MARGIN"] - 2],
                color=ec, lw=2.8, solid_capstyle="butt")
        ax.text(x, L["y_top"] + 20, letter, ha="left", va="bottom",
                fontsize=FS_LET, weight="bold", color="#1a1a1a")
        ax.text(x + FS_LET * 0.85, L["y_top"] + 20, title, ha="left",
                va="bottom", fontsize=FS_HDR, weight="bold", color=ec,
                linespacing=LINE_SP)
        ax.text(x + FS_LET * 0.85, L["y_top"], sec, ha="left", va="bottom",
                fontsize=FS_SEC, color="#777777", linespacing=LINE_SP)

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=15, lw=1.6,
                                     color="#777777" if dashed else "#555555",
                                     linestyle=(0, (5, 3.5)) if dashed else "-"))

    for key in ("A1", "A2", "B1", "B2", "B3", "C1", "C2", "C3", "D", "OUTB"):
        draw_box(L[key])
    draw_box(L["BENCH"], dashed=True)

    for k, (xc, hd) in enumerate(zip(L["x_cols"], L["HEADERS"])):
        draw_header(xc, L["w_col"][k], hd[0], hd[1], hd[2], hd[3])

    # 连线：同行水平 / 同列竖直 / 三维收敛至 d / d 输出 / 外部验证虚线
    A1, A2 = L["A1"], L["A2"]
    B1, B2, B3 = L["B1"], L["B2"], L["B3"]
    D, OUTB, BENCH = L["D"], L["OUTB"], L["BENCH"]
    arrow(A1.x + A1.w, A1.cy, B1.x, B1.cy)
    arrow(A2.x + A2.w, A2.cy, B2.x, B2.cy)
    arrow(A1.cx, A1.y, A2.cx, A2.y + A2.h)
    arrow(B1.cx, B1.y, B2.cx, B2.y + B2.h)
    arrow(B2.cx, B2.y, B3.cx, B3.y + B3.h)
    arrow(B1.x + B1.w, B1.cy, L["C1"].x, L["C1"].cy)
    arrow(B2.x + B2.w, B2.cy, L["C2"].x, L["C2"].cy)
    arrow(B3.x + B3.w, B3.cy, L["C3"].x, L["C3"].cy)
    for cb in (L["C1"], L["C2"], L["C3"]):
        arrow(cb.x + cb.w, cb.cy, D.x, D.cy)
    arrow(D.x + D.w, D.cy, OUTB.x, OUTB.cy)
    arrow(BENCH.cx, BENCH.y + BENCH.h, BENCH.cx, D.y, dashed=True)

    pdf_path = os.path.join(OUT, "fig01_framework.pdf")
    png_path = os.path.join(OUT, "fig01_framework.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return pdf_path, png_path


def main():
    L = build_layout()
    draw(L)
    print("[ok] fig01_framework.pdf / .png   (%.2f x %.2f in)"
          % (L["W"] / 72.0, L["H"] / 72.0))
    print("     fonts: box=%.0f hdr=%.0f sec=%.0f dash=%.1f out=%.1f  linespacing=%.1f"
          % (FS_BOX, FS_HDR, FS_SEC, FS_DASH, FS_OUT, LINE_SP))
    # 同步覆盖 LaTeX 引用的位图（main.tex: figures/fig01.png）
    shutil.copyfile(os.path.join(OUT, "fig01_framework.png"), TEX_FIG)
    print("[ok] synced ->", TEX_FIG)


if __name__ == "__main__":
    main()
