# -*- coding: utf-8 -*-
"""将 paper.md 转换为格式规范的 paper.docx（标题/正文/表格/插图/参考文献）"""
import re, os, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = sys.argv[1] if len(sys.argv) > 1 else f"{os.path.dirname(BASE)}/paper.md"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{os.path.dirname(BASE)}/paper.docx"

doc = Document()
# 全局样式: 中文宋体/西文 Times New Roman, 小四
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(12)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

def set_font(run, cn="宋体", en="Times New Roman", size=12, bold=False, color=None):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.bold = bold
    if color: run.font.color.rgb = color

def add_para(text, size=12, bold=False, cn="宋体", align=None, indent=True):
    p = doc.add_paragraph()
    if align is not None: p.alignment = align
    if indent: p.paragraph_format.first_line_indent = Pt(size*2)
    p.paragraph_format.line_spacing = 1.4
    # 处理 **bold** 片段
    for seg in re.split(r"(\*\*.+?\*\*)", text):
        if not seg: continue
        if seg.startswith("**") and seg.endswith("**"):
            set_font(p.add_run(seg[2:-2]), cn=cn, size=size, bold=True)
        else:
            set_font(p.add_run(seg), cn=cn, size=size, bold=bold)
    return p

def add_heading(text, level):
    sizes = {1: 16, 2: 14, 3: 12.5}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level > 1 else 6)
    p.paragraph_format.space_after = Pt(6)
    set_font(p.add_run(text), cn="黑体", size=sizes.get(level, 12), bold=True)
    return p

def add_table(rows):
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            txt = row[j] if j < len(row) else ""
            txt = txt.replace("**", "")
            set_font(p.add_run(txt), size=10, bold=(i == 0))
    doc.add_paragraph()

def add_image(path, caption=None):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(14.5))

lines = open(MD, encoding="utf-8").read().splitlines()
i = 0
while i < len(lines):
    line = lines[i].rstrip()
    if not line.strip():
        i += 1; continue
    if line.startswith("### "):
        add_heading(line[4:], 3); i += 1; continue
    if line.startswith("## "):
        add_heading(line[3:], 2); i += 1; continue
    if line.startswith("# "):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(line[2:]), cn="黑体", size=17, bold=True)
        i += 1; continue
    if line.startswith("!["):
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        cap, rel = m.group(1), m.group(2)
        img = os.path.join(BASE, rel.replace("/", os.sep))
        if os.path.exists(img):
            add_image(img)
            cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(cp.add_run(cap), cn="黑体", size=10, bold=True)
        i += 1; continue
    if line.strip().startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            i += 1
        add_table(rows); continue
    if line.startswith("  ") and not line.startswith("    ") and "=" in line:
        # 公式行: 居中, Cambria Math
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(line.strip()), cn="Cambria Math", en="Cambria Math", size=12)
        i += 1; continue
    add_para(line)
    i += 1

doc.save(OUT)
print("saved:", OUT)
