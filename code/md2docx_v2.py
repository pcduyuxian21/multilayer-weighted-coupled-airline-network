# -*- coding: utf-8 -*-
"""
paper.md -> paper.docx 高保真转换器（v3）

相对 v2 的关键修复：
  1) 行间公式：m:oMathPara 的直接子元素必须是 m:oMath（v2 直接塞 m:box，Word 无法渲染）；
  2) 行内公式：改用 code/math_phrases.json 的显式映射（原文片段 -> LaTeX），
     替代原先会把英文词误判为公式、或对长表达式漏判的启发式；
  3) 伪数学 -> LaTeX 的转写统一由 mathutil.ascii2latex 负责，
     并修复了 w^D_ij 被错误嵌套成 w^{D_{ij}}、E_drop_i 被拆成 E_{drop}_{i} 等缺陷；
  4) 图片宽度可调：图注末尾写 "|w=11.6" 即按 11.6 cm 插入（缺省 15.0 cm），
     供 §5.4.2 的 10 张差异种子对比子图使用。

用法：python md2docx_v2.py [input.md] [output.docx]
"""
import re, os, sys, json
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathutil import ascii2latex, omml_element

# ============================================================ 基础配置
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(BASE), "paper.md")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(BASE), "paper.docx")
MDIR = os.path.dirname(os.path.abspath(MD))

CN_FONT, EN_FONT, MATH_FONT = "宋体", "Times New Roman", "Cambria Math"

# 行内公式显式映射（由 build_math_phrases.py 生成）
_MP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "math_phrases.json")
MATH_MAP = {}
if os.path.exists(_MP_PATH):
    with open(_MP_PATH, "r", encoding="utf-8") as f:
        MATH_MAP = json.load(f)

# ============================================================ 显式公式表（编号 -> LaTeX）
EQ_LATEX = {
    1: ("x'_{ij}=\\frac{x_{\\max}-x_{ij}}{x_{\\max}-x_{\\min}}", '成本型指标（越小越优）'),
    2: ("x'_{ij}=\\frac{x_{ij}-x_{\\min}}{x_{\\max}-x_{\\min}}", '效益型指标（越大越优）'),
    3: ("w^{F}_{ij}=\\alpha_{1}f'_{ij}+\\alpha_{2}q'_{ij},\\quad \\alpha_{1}+\\alpha_{2}=1", None),
    4: ("w^{C}_{ij}=\\beta_{1}\\tilde{t}_{ij}+\\beta_{2}\\tilde{p}_{ij}+\\beta_{3}(1-f'_{ij}),\\quad \\beta_{1}+\\beta_{2}+\\beta_{3}=1", None),
    5: ('c_{i}=\\omega_{Q}\\,\\tilde{q}_{i}+\\omega_{r}\\,\\tilde{r}_{i}+\\omega_{M}\\,(1-\\tilde{mct}_{i})', None),
    6: ('\\omega_{dom}\\propto\\sum pax_{dom},\\quad \\omega_{int}\\propto\\sum pax_{int},\\quad\\omega_{cargo}\\propto\\lambda\\cdot\\sum cargo_{year}', None),
    # —— 2.2.1 拓扑维度（2026-09-21 (Z) 起：编号改按文档出现顺序）——
    7: ('MDC_{i}=\\sum_{l}\\omega_{l}\\frac{k^{l}_{i}}{N_{l}-1}+\\eta\\,c_{i}', None),
    8: ('BC^{l}_{i}=\\sum_{s\\neq i\\neq t}\\frac{\\sigma_{st}(i)}{\\sigma_{st}}', None),
    9: ('MEC_{i}=\\sum_{l}v_{(i,l)}', None),
    # —— 2.2.2 功能维度：六项子指标定义 + CRITIC 合成 —— 2026-09-20 (Y)
    #    2026-09-21 (Z)：删除原 (7)（pax/cargo 的孤立陈列式），本节省去一号
    10: ('rev_{i}=\\sum_{l}\\sum_{j\\in N_{l}(i)}freq_{ij}\\cdot fare_{ij}', '功能维度：航线收益'),
    11: ('share_{i}=\\frac{pax_{i}}{\\sum_{k\\in\\Pi_{CN}}pax_{k}}', '功能维度：市场份额（中国机场口径）'),
    12: ('transfer_{i}=\\frac{N^{c}_{i}}{N^{\\mathrm{tot}}_{i}}', '功能维度：衔接航班密度'),
    13: ('connect_{i}=\\sum_{l}\\sum_{j\\in N_{l}(i)}1', '功能维度：多层连接强度'),
    14: ('F_{i}=\\sum_{m=1}^{6}w^{(F)}_{m}\\cdot f^{(m)}_{i}', '功能维度：CRITIC 加权合成得分'),
    # —— 2.2.3 / 2.2.4 / 3.2 ——
    15: ("\\Delta L_{(j,l')}=\\frac{L_{(i,l)}\\cdot L_{(j,l')}}{\\sum_{(k,l'')\\in N(i,l)}L_{(k,l'')}}", None),
    # —— 2026-10-09 (AE)：2.2.3 补 A_i / E(H) / LCC(H) 三式，旧 (16)–(20) 顺延为 (19)–(23) ——
    # —— 2026-10-11 (AF)：式 (17) 改为**通用全局效率定义**（任意网络 𝒢，节点数 n），
    #    原 3.2 节的式 (21) E(G) 删除，改为在正文按「取 𝒢 = G_t」实例化式 (17)；
    #    旧 (22) ρ_t → (21)、旧 (23) AUC → (22)，总数 23 → 22 ——
    # —— 2026-10-12 (AH)：四项核心指标各补一条定义式（S_i / R_i / E_drop / LCC_drop），
    #    旧 (16)–(22) 顺延为 (19)–(26)，总数 22 → 26 ——
    16: ('S_{i}=\\frac{|\\Phi_{i}|}{N}', '动态维度：级联失效规模'),
    17: ('A_{i}=\\{i\\}\\cup\\{j\\in V\\mid\\sum_{t}\\sum_{l}\\Delta L^{(t)}_{(j,l)}>0\\}', '动态维度：受影响机场集合'),
    18: ('R_{i}=\\frac{|A_{i}|}{N}', '动态维度：受影响范围'),
    19: ('E(\\mathcal{G})=\\frac{1}{n(n-1)}\\sum_{u\\neq v\\in V_{\\mathcal{G}}}\\frac{1}{d^{\\mathcal{G}}_{uv}}',
         '通用全局效率定义（𝒢 分别取超图 H 与残留聚合网络 G_t）'),
    20: ('E_{drop,i}=1-\\frac{E(H_{i})}{E(H_{0})}', '动态维度：超图效率下降'),
    21: ('LCC(H)=\\frac{|C_{\\max}(H)|}{N}', '动态维度：超图最大连通分量规模'),
    22: ('LCC_{drop,i}=1-\\frac{|C_{\\max}(H_{i})|}{|C_{\\max}(H_{0})|}', '动态维度：最大连通分量下降'),
    23: ('C_{j}=\\sigma_{j}\\sum_{k}\\left(1-r_{jk}\\right),\\qquad w_{j}=\\frac{C_{j}}{\\sum_{k}C_{k}}', None),
    24: ('CC_{i}=\\frac{d^{-}_{i}}{d^{+}_{i}+d^{-}_{i}}', None),
    25: ('\\rho_{t}=\\frac{E(G_{t})}{E(G_{0})},\\quad x_{t}=\\frac{t}{N},\\quad t=0,1,\\ldots,K', None),
    26: ('\\mathrm{AUC}=\\int_{0}^{K/N}\\rho(x)\\,\\mathrm{d}x\\approx\\sum_{t=1}^{K}\\frac{\\rho_{t-1}+\\rho_{t}}{2}\\left(x_{t}-x_{t-1}\\right)', None),
}

# ============================================================ 行内数学片段识别
_LATIN = (r"A-Za-z0-9_\^{}()\[\]·×∝∈≠≤≥≈√"
          r"\u0391-\u03c9"
          r"\u0300-\u036f"          # 组合音标（t̃ 等）
          r"\u2212"                 # 减号 −
          r"'²³⁴⁻⁺₁₂₃₄|<>=+*/.,%\-–—\s")
_CHUNK_RE = re.compile(rf"([{_LATIN}]+)|([^{_LATIN}])")


def _lookup_math(core):
    """显式映射查表；未命中返回 None（保持纯文本）"""
    return MATH_MAP.get(core)


def add_rich_text(p, text, size=12, bold=False, cn=CN_FONT):
    """写入一段文本：处理 **加粗** 与行内公式"""
    for seg in re.split(r"(\*\*.+?\*\*)", text):
        if not seg:
            continue
        is_bold, body = bold, seg
        if body.startswith("**") and body.endswith("**") and len(body) > 4:
            body, is_bold = body[2:-2], True
        for m in _CHUNK_RE.finditer(body):
            latin, other = m.group(1), m.group(2)
            if latin:
                lead = latin[:len(latin) - len(latin.lstrip())]
                tail = latin[len(latin.rstrip()):]
                core = latin.strip()
                latex = _lookup_math(core) if core else None
                if lead:
                    _set_font(p.add_run(lead), size=size, bold=is_bold, cn=cn)
                if latex:
                    _add_math_run(p, latex, size, is_bold)
                else:
                    if core:
                        _set_font(p.add_run(core), size=size, bold=is_bold, cn=cn)
                if tail:
                    _set_font(p.add_run(tail), size=size, bold=is_bold, cn=cn)
            else:
                r = p.add_run(other)
                _set_font(r, size=size, bold=is_bold, cn=cn)


def _add_math_run(p, latex, size, bold):
    try:
        el = omml_element(latex, block=False)
        r = p.add_run()
        _set_font(r, size=size, bold=bold, en=MATH_FONT)
        r._r.append(el)
    except Exception as e:  # 转换失败则退回纯文本，保证不丢内容
        print(f"  [warn] 公式转换失败，按文本输出: {latex!r} ({e})")
        _set_font(p.add_run(latex), size=size, bold=bold, en=MATH_FONT)


def _set_font(run, cn=CN_FONT, en=EN_FONT, size=12, bold=False, color=None):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


# ============================================================ 文档骨架
doc = Document()
st = doc.styles["Normal"]
st.font.name = EN_FONT
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
st.paragraph_format.line_spacing = 1.45

for sec in doc.sections:
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(3.17)


def new_para(align=None, indent=0.0, space_after=0):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(indent)
    if space_after:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def add_heading(text, level):
    sizes = {1: 17, 2: 14, 3: 12.5, 4: 12, 5: 11.5}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level > 1 else 0)
    p.paragraph_format.space_after = Pt(6)
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(p.add_run(text), cn="黑体", size=sizes.get(level, 12), bold=True)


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
            p.paragraph_format.line_spacing = 1.0
            txt = (row[j] if j < len(row) else "").replace("**", "")
            _set_font(p.add_run(txt), size=10, bold=(i == 0))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_image(rel_path, caption, width_cm=15.0):
    img = rel_path.replace("/", os.sep)
    if not os.path.isabs(img):
        img = os.path.join(MDIR, img)
    if not os.path.exists(img):
        print(f"  [warn] 图片缺失: {img}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(img, width=Cm(width_cm))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(cp.add_run(caption), cn="黑体", size=10.5, bold=True)


def add_equation(latex, eq_no=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    try:
        p._p.append(omml_element(latex, block=True))
    except Exception as e:
        print(f"  [warn] 行间公式转换失败: {latex!r} ({e})")
        _set_font(p.add_run(latex), size=12, en=MATH_FONT)
    if eq_no is not None:
        p.paragraph_format.tab_stops.add_tab_stop(Cm(15.0), WD_TAB_ALIGNMENT.RIGHT)
        r = p.add_run("\t(" + str(eq_no) + ")")
        _set_font(r, size=11)


# ============================================================ 解析主循环
EQ_LINE = re.compile(r"^ {2}(\S.*?)\s{2,}\((\d+)\)\s*$")
IMG_LINE = re.compile(r"^!\[(.*?)\]\((.*?)\)\s*$")
# 图宽提示：图注末尾可写 "|w=11.6" 指定宽度（cm）；缺省 15.0 cm。子图用小宽度。
WIDTH_HINT = re.compile(r"\|\s*w\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*$")

lines = open(MD, encoding="utf-8").read().splitlines()
i, in_refs = 0, False
n_math_inline = 0
while i < len(lines):
    line = lines[i].rstrip()
    i += 1
    if not line.strip() or line.strip() in ("---", "***"):
        continue

    m_img = IMG_LINE.match(line)
    if m_img:
        cap, rel = m_img.group(1), m_img.group(2)
        mw = WIDTH_HINT.search(cap)
        wcm = 15.0
        if mw:
            wcm = float(mw.group(1))
            cap = cap[:mw.start()].rstrip()
        add_image(rel, cap, wcm)
        continue

    if line.startswith("##### "):
        add_heading(line[6:], 5); continue
    if line.startswith("#### "):
        add_heading(line[5:], 4); continue
    if line.startswith("### "):
        add_heading(line[4:], 3); continue
    if line.startswith("## "):
        add_heading(line[3:], 2)
        in_refs = ("参考文献" in line)
        continue
    if line.startswith("# "):
        add_heading(line[2:], 1); continue

    # 表格
    if line.strip().startswith("|"):
        rows = []
        while i <= len(lines):
            cur = lines[i - 1].strip()
            if not cur.startswith("|"):
                break
            cells = [c.strip() for c in cur.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            if i >= len(lines):
                break
            i += 1
            if i > len(lines) or not lines[i - 1].strip().startswith("|"):
                break
        add_table(rows)
        continue

    # 行间公式
    m_eq = EQ_LINE.match(line)
    if m_eq:
        no = int(m_eq.group(2))
        if no in EQ_LATEX:
            add_equation(EQ_LATEX[no][0], no)
        else:
            add_equation(ascii2latex(m_eq.group(1)), no)
        continue

    # 正文段落
    if in_refs:
        p = new_para(align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)
        p.paragraph_format.line_spacing = 1.25
        add_rich_text(p, line, size=10.5)
    elif line.startswith("**摘要") or line.startswith("**Abstract") or \
            line.startswith("**关键词") or line.startswith("**Keywords") or \
            re.match(r"^\*\*Evaluating", line) or re.match(r"^\*\*[A-Z]", line):
        p = new_para(indent=0)
        add_rich_text(p, line, size=10.5 if ("关键词" in line or "Keywords" in line)
                      else (11 if ("摘要" in line or "Abstract" in line) else 12))
    else:
        p = new_para(indent=24)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_rich_text(p, line, size=12)

doc.save(OUT)
print("saved:", OUT)
