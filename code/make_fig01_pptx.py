# -*- coding: utf-8 -*-
"""图 1（方法总体框架图）可编辑 PPT 版生成器（2026-10-19）。

作者要求：重新生成 PPT 格式文件，以便自行修改图中内容。

做法：
  · 布局与文案 100% 复用 `redraw_pdf_fig01_framework.build_layout()`（单一数据源，
    PDF / PNG / PPT 三版永不漂移）；
  · 每个内容框 = 圆角矩形自选图形（可改大小/颜色/文字），每条连线 = 直线连接符
    （带三角箭头），栏首 = 文本框 + 彩色横线 —— 全部为原生 PPT 对象，非图片；
  · $...$ 数学记号转为 PPT 原生上标/下标 run（baseline XML），
    如 G_D、w^F_ij、E_drop、LCC_drop、τ、→ 均可在 PPT 里直接编辑；
  · 字号/配色/单倍行距与 PDF 版一致（框内 14 号，栏标题 16，节号 12，
    虚线框 12.4，输出框 17.5，面板字母 18；linespacing = 1.0）。

产出：figures/fig01_framework.pptx
运行：C:/Users/pcduy/.workbuddy/binaries/python/envs/default/Scripts/python.exe
      实验材料/程序/make_fig01_pptx.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.ns import qn

from redraw_pdf_fig01_framework import (build_layout, _tint, PADX,
                                        FS_LET, FS_HDR, FS_SEC, LINE_SP,
                                        BASE)

FONT = "Arial"
OUT_PPTX = os.path.join(BASE, "figures", "fig01_framework.pptx")
os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)

C_TEXT = RGBColor(0x1A, 0x1A, 0x1A)
C_TEXT_DASH = RGBColor(0x55, 0x55, 0x55)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_GRAY = RGBColor(0x77, 0x77, 0x77)
C_ARROW = RGBColor(0x55, 0x55, 0x55)
C_ARROW_DASH = RGBColor(0x77, 0x77, 0x77)


def hex2rgb(h):
    return RGBColor(int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))


def tup2rgb(t):
    return RGBColor(int(round(t[0] * 255)), int(round(t[1] * 255)),
                    int(round(t[2] * 255)))


# ------------------------------------------------------------- 数学记号解析
# 把 mathtext 字符串解析成 (文字, 上标?, 下标?, 加粗?) 序列，供 PPT 原生 run 使用。
_CMD = [
    (r"\\mathbf\{([^}]*)\}", None, True),
    (r"\\mathrm\{([^}]*)\}", None, False),
    (r"\\rightarrow", "→", False),
    (r"\\tau", "τ", False),
    (r"\\,", " ", False),
    (r"\\ ", " ", False),
]


def parse_rich(s):
    s = s.replace("$", "")
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            for pat, rep, bold in _CMD:
                m = re.match(pat, s[i:])
                if m:
                    out.append((rep if rep is not None else m.group(1),
                                False, False, bold))
                    i += m.end()
                    break
            else:
                m = re.match(r"\\[A-Za-z]+", s[i:])
                if m:
                    out.append((m.group(0)[1:], False, False, False))
                    i += m.end()
                else:
                    out.append((c, False, False, False))
                    i += 1
        elif c in "^_":
            j = i + 1
            if j < n and s[j] == "{":
                k = s.index("}", j)
                frag, i = s[j + 1:k], k + 1
            elif j < n:
                frag, i = s[j], j + 1
            else:
                frag, i = "", i + 1
            frag = frag.replace("\\mathrm{", "").replace("}", "")
            out.append((frag, c == "^", c == "_", False))
        else:
            j = i
            while j < n and s[j] not in "\\^_":
                j += 1
            out.append((s[i:j], False, False, False))
            i = j
    return out


def add_runs(p, text, fs, color, bold_all=False):
    """向段落 p 写入带上下标格式的富文本。"""
    for txt, sup, sub, bold in parse_rich(text):
        r = p.add_run()
        r.text = txt
        f = r.font
        f.name = FONT
        f.size = Pt(round(fs * (0.72 if (sup or sub) else 1.0), 1))
        f.bold = bool(bold or bold_all)
        f.color.rgb = color
        if sup or sub:
            r._r.get_or_add_rPr().set("baseline",
                                      "30000" if sup else "-25000")


# ------------------------------------------------------------- 形状生成
def add_box(shapes, b, L, name, dashed=False):
    H = L["H"]
    sp = shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                          Inches(b.x / 72.0), Inches((H - b.y - b.h) / 72.0),
                          Inches(b.w / 72.0), Inches(b.h / 72.0))
    sp.name = name
    try:
        sp.adjustments[0] = 0.10
    except Exception:
        pass
    if b.solid:
        sp.fill.solid(); sp.fill.fore_color.rgb = hex2rgb(b.ec)
    elif dashed:
        sp.fill.solid(); sp.fill.fore_color.rgb = RGBColor(0xFA, 0xFA, 0xFA)
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = tup2rgb(_tint(b.ec))
    sp.line.color.rgb = hex2rgb(b.ec)
    sp.line.width = Pt(1.6)
    if dashed:
        sp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    try:
        sp.shadow.inherit = False
    except Exception:
        pass

    tf = sp.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Pt(PADX)
    tf.margin_top = tf.margin_bottom = Pt(2)
    tc = C_WHITE if b.solid else (C_TEXT_DASH if dashed else C_TEXT)
    for k, ln in enumerate(b.text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = LINE_SP
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        add_runs(p, ln, b.fs, tc, bold_all=(k == 0 and b.bold_first))
    return sp


def add_arrow(shapes, x1, y1, x2, y2, L, name, dashed=False):
    H = L["H"]
    c = shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1 / 72.0), Inches((H - y1) / 72.0),
        Inches(x2 / 72.0), Inches((H - y2) / 72.0))
    c.name = name
    c.line.color.rgb = C_ARROW_DASH if dashed else C_ARROW
    c.line.width = Pt(1.6)
    if dashed:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"),
                             {"type": "triangle", "w": "med", "len": "med"}))
    try:
        c.shadow.inherit = False
    except Exception:
        pass
    return c


def add_header(shapes, x, w, letter, title, sec, ec, L):
    H, y_top = L["H"], L["y_top"]
    # 栏顶彩色通栏横线
    rule = shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x / 72.0), Inches((L["MARGIN"] + 2) / 72.0),
        Inches((x + w) / 72.0), Inches((L["MARGIN"] + 2) / 72.0))
    rule.name = "header-rule-%s" % letter
    rule.line.color.rgb = hex2rgb(ec)
    rule.line.width = Pt(2.8)

    # 字母 + 标题（可两行） + 节号
    tb = shapes.add_textbox(Inches(x / 72.0),
                            Inches((H - y_top - 54) / 72.0),
                            Inches((w + 40) / 72.0), Inches(54 / 72.0))
    tb.name = "header-%s" % letter
    tf = tb.text_frame
    tf.word_wrap = False
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.LEFT
    p1.line_spacing = LINE_SP
    r = p1.add_run(); r.text = letter
    r.font.name = FONT; r.font.size = Pt(FS_LET); r.font.bold = True
    r.font.color.rgb = C_TEXT
    for k, tl in enumerate(title.split("\n")):
        if k:
            p1.add_line_break()
        r = p1.add_run(); r.text = ("  " if k == 0 else "  ") + tl
        r.font.name = FONT; r.font.size = Pt(FS_HDR); r.font.bold = True
        r.font.color.rgb = hex2rgb(ec)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.LEFT
    p2.line_spacing = LINE_SP
    r = p2.add_run(); r.text = " " * 3 + sec
    r.font.name = FONT; r.font.size = Pt(FS_SEC); r.font.bold = False
    r.font.color.rgb = C_GRAY


def main():
    L = build_layout()
    prs = Presentation()
    prs.slide_width = Inches(L["W"] / 72.0)
    prs.slide_height = Inches(L["H"] / 72.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])     # 空白版式
    shapes = slide.shapes

    # 栏首（规则线 + 文本框）
    for k, (xc, hd) in enumerate(zip(L["x_cols"], L["HEADERS"])):
        add_header(shapes, xc, L["w_col"][k], hd[0], hd[1], hd[2], hd[3], L)

    # 内容框
    names = {"A1": "box-a1-raw-data", "A2": "box-a2-normalization",
             "B1": "box-b1-three-layer", "B2": "box-b2-dual-weights",
             "B3": "box-b3-coupling", "C1": "box-c1-topology",
             "C2": "box-c2-function", "C3": "box-c3-dynamics",
             "D": "box-d-critic-topsis", "OUTB": "box-output-ranking"}
    for key, nm in names.items():
        add_box(shapes, L[key], L, nm)
    add_box(shapes, L["BENCH"], L, "box-benchmarks", dashed=True)

    # 连线
    A1, A2, B1, B2, B3 = L["A1"], L["A2"], L["B1"], L["B2"], L["B3"]
    C1, C2, C3 = L["C1"], L["C2"], L["C3"]
    D, OUTB, BENCH = L["D"], L["OUTB"], L["BENCH"]
    add_arrow(shapes, A1.x + A1.w, A1.cy, B1.x, B1.cy, L, "arrow-a1-b1")
    add_arrow(shapes, A2.x + A2.w, A2.cy, B2.x, B2.cy, L, "arrow-a2-b2")
    add_arrow(shapes, A1.cx, A1.y, A2.cx, A2.y + A2.h, L, "arrow-a1-a2")
    add_arrow(shapes, B1.cx, B1.y, B2.cx, B2.y + B2.h, L, "arrow-b1-b2")
    add_arrow(shapes, B2.cx, B2.y, B3.cx, B3.y + B3.h, L, "arrow-b2-b3")
    add_arrow(shapes, B1.x + B1.w, B1.cy, C1.x, C1.cy, L, "arrow-b1-c1")
    add_arrow(shapes, B2.x + B2.w, B2.cy, C2.x, C2.cy, L, "arrow-b2-c2")
    add_arrow(shapes, B3.x + B3.w, B3.cy, C3.x, C3.cy, L, "arrow-b3-c3")
    add_arrow(shapes, C1.x + C1.w, C1.cy, D.x, D.cy, L, "arrow-c1-d")
    add_arrow(shapes, C2.x + C2.w, C2.cy, D.x, D.cy, L, "arrow-c2-d")
    add_arrow(shapes, C3.x + C3.w, C3.cy, D.x, D.cy, L, "arrow-c3-d")
    add_arrow(shapes, D.x + D.w, D.cy, OUTB.x, OUTB.cy, L, "arrow-d-output")
    add_arrow(shapes, BENCH.cx, BENCH.y + BENCH.h, BENCH.cx, D.y, L,
              "arrow-bench-calibration", dashed=True)

    # 备注页写使用说明
    notes = slide.notes_slide.notes_text_frame
    notes.text = ("Editable Figure 1 (framework diagram). All boxes are "
                  "native rounded-rectangle shapes with editable text; "
                  "sub/superscripts (G_D, w^F_ij, E_drop, ...) are native "
                  "baseline runs - click the text to edit. Arrows are "
                  "straight connectors with triangle ends. Font sizes: box "
                  "14 pt, column header 16 pt, section tag 12 pt, dashed "
                  "note 12.4 pt, output 17.5 pt; single line spacing. "
                  "Source of truth: 实验材料/程序/redraw_pdf_fig01_framework.py")

    prs.core_properties.title = "Fig. 1 Overall framework (editable)"
    prs.save(OUT_PPTX)
    print("[ok] saved ->", OUT_PPTX)
    print("     slide: %.2f x %.2f in, shapes: %d"
          % (L["W"] / 72.0, L["H"] / 72.0, len(slide.shapes)))


if __name__ == "__main__":
    main()
