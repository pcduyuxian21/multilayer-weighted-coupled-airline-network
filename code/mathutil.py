# -*- coding: utf-8 -*-
"""
数学工具模块：ASCII 伪数学 -> LaTeX -> OMML

被 md2docx_v2.py 与 build_math_phrases.py 共用。
设计原则：
  1) 行间公式由 md 中的"两空格缩进 + (编号)"识别，LaTeX 来自 EQ_LATEX 显式表；
  2) 行内公式由 math_phrases.json 的显式映射识别（键为 md 原文片段，值为 LaTeX），
     不再使用不可靠的启发式，避免出现"该转的没转、不该转的乱转"。
"""
import re
import latex2mathml.converter as mmlconv
import mathml2omml
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

# ---------------------------------------------------------------- 符号替换
GREEK_MAP = {
    "Γ": r"\Gamma ", "Δ": r"\Delta ", "Θ": r"\Theta ", "Λ": r"\Lambda ", "Ξ": r"\Xi ",
    "Π": r"\Pi ", "Σ": r"\Sigma ", "Φ": r"\Phi ", "Ψ": r"\Psi ", "Ω": r"\Omega ",
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ε": r"\varepsilon ",
    "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ", "ι": r"\iota ", "κ": r"\kappa ",
    "λ": r"\lambda ", "μ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ", "π": r"\pi ",
    "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ", "υ": r"\upsilon ", "φ": r"\varphi ",
    "χ": r"\chi ", "ψ": r"\psi ", "ω": r"\omega ",
}

# 需要直立排版的数学函数名
FUNC_MAP = {"ln": r"\ln ", "log": r"\log ", "max": r"\max ", "min": r"\min ",
            "exp": r"\exp ", "sin": r"\sin ", "cos": r"\cos "}

# 字母后紧跟的数字视为下标：α1 → α_{1}，w3 → w_{3}，β0 → β_{0}
_DIGIT_TAIL = re.compile(r"^(\D+)(\d+)$")

PRE_REPLACE = [
    ("∑", "Σ"),
    ("·", r" \cdot "),
    ("×", r" \times "),
    ("÷", r" \div "),
    ("−", "-"),          # U+2212 减号
    ("–", "-"),
    ("—", "-"),
    ("≠", r" \neq "),
    ("≤", r" \leq "),
    ("≥", r" \geq "),
    ("≈", r" \approx "),
    ("∝", r" \propto "),
    ("∈", r" \in "),
    ("∗", r" \ast "),
    ("²", "^{2}"),
    ("³", "^{3}"),
    ("⁻", "^{-}"),
    ("⁺", "^{+}"),
    ("⁴", "^{4}"),
    ("₁", "_{1}"), ("₂", "_{2}"), ("₃", "_{3}"), ("₄", "_{4}"),
]

SCRIPT_RE = re.compile(r"([_^])\{([^{}]*)\}$")


def _read_balanced(s, i, open_ch, close_ch):
    """s[i] == open_ch，返回 (含括号的子串, 结束下标+1)"""
    depth, j = 0, i
    while j < len(s):
        if s[j] == open_ch:
            depth += 1
        elif s[j] == close_ch:
            depth -= 1
            if depth == 0:
                return s[i:j + 1], j + 1
        j += 1
    return s[i:], len(s)


def _read_script(s, i):
    """s[i] ∈ {^,_}，返回 (LaTeX 片段, 新下标)"""
    op = s[i]
    i += 1
    if i < len(s) and s[i] == "{":
        tok, i = _read_balanced(s, i, "{", "}")
        inner = tok[1:-1]
    elif i < len(s) and s[i] == "(":
        tok, i = _read_balanced(s, i, "(", ")")
        inner = ascii2latex(tok[1:-1])
    else:
        j = i
        while j < len(s) and (s[j].isalnum() or s[j] == "'"):
            j += 1
        run = s[i:j]
        inner = ascii2latex(run)
        i = j
        # 多字符裸下标（E_drop_i / cargo_year）需把后续 _xxx 收进同一下标，
        # 否则会错误地拆成 E_{drop}_{i}；单字符下标（k^l_i / w^D_ij）保持独立。
        if len(run) > 1:
            while i < len(s) and s[i] in "_^":
                k = i + 1
                while k < len(s) and (s[k].isalnum() or s[k] == "'"):
                    k += 1
                if k == i + 1:
                    break
                inner += s[i] + ascii2latex(s[i + 1:k])
                i = k
    return op + "{" + inner + "}", i


def _combine(base, script):
    """上下标依次叠加到 base 之后（w^{D}_{ij}），不做嵌套"""
    return base + script


def _greekify(tok):
    if tok in FUNC_MAP:
        return FUNC_MAP[tok]
    return "".join(GREEK_MAP.get(c, c) for c in tok)


def ascii2latex(s):
    """把 w^F_ij / Σ_l / C_(i,l) 之类的 ASCII 伪数学转写为 LaTeX"""
    for a, b in PRE_REPLACE:
        s = s.replace(a, b)
    out, i, n = [], 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "Σ":
            j = i + 1
            scr = ""
            if j < n and s[j] in "^_":
                scr, j = _read_script(s, j)
            out.append(r"\sum " + scr)
            i = j
            continue
        if ch == "√":
            j = i + 1
            if j < n and s[j] == "(":
                tok, j = _read_balanced(s, j, "(", ")")
                out.append(r"\sqrt{" + ascii2latex(tok[1:-1]) + "}")
                i = j
            else:
                out.append(r"\sqrt ")
                i = j
            continue
        if ch.isalnum():
            k = i
            while k < n and s[k].isalnum():
                k += 1
            run = s[i:k]
            m = _DIGIT_TAIL.match(run)
            if m:                       # α1 / β1 / w3 → 数字作下标
                run = m.group(1) + "_{" + m.group(2) + "}"
            tok = _greekify(run)
            i = k
            if i < n and "\u0300" <= s[i] <= "\u036f":   # t̃ / p̃ / r̃
                i += 1
                tok = r"\tilde{" + tok + "}"
            while i < n and s[i] in "^_":
                scr, i = _read_script(s, i)
                tok = _combine(tok, scr)
            out.append(tok)
            continue
        if ch == "'":
            if out:
                out[-1] = out[-1] + "'"
            else:
                out.append("'")
            i += 1
            continue
        if ch in "^_" and out and out[-1].strip():
            scr, i = _read_script(s, i)
            out[-1] = _combine(out[-1].rstrip(), scr)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


# ---------------------------------------------------------------- OMML
def omml_element(latex, block=False):
    """LaTeX -> Word OMML 元素（block=True 时返回 m:oMathPara）"""
    s = mmlconv.convert(latex, display="block" if block else "inline")
    o = mathml2omml.convert(s)
    if not (o.startswith("<m:oMath>") and o.endswith("</m:oMath>")):
        raise ValueError("mathml2omml 输出格式异常")
    body = o[len("<m:oMath>"):-len("</m:oMath>")]
    if block:
        # 注意：m:oMathPara 的直接子元素必须是 m:oMath，不能是 m:box
        xml = ("<m:oMathPara " + nsdecls("m") + "><m:oMath>" + body +
               "</m:oMath></m:oMathPara>")
    else:
        xml = "<m:oMath " + nsdecls("m") + ">" + body + "</m:oMath>"
    return parse_xml(xml)


def latex_ok(latex):
    """校验 LaTeX 能否成功转成 OMML"""
    try:
        omml_element(latex)
        return True
    except Exception:
        return False
