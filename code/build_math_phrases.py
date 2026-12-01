# -*- coding: utf-8 -*-
"""
扫描 paper.md / experiments_report.md，把所有"ASCII 伪数学片段"转成 LaTeX，
生成 code/math_phrases.json 供 md2docx_v2.py 使用。

采用显式映射而非启发式：只有出现在映射表中的原文片段才会被渲染为 Word 公式对象，
其余内容保持纯文本，杜绝"该转没转 / 不该转乱转"。
"""
import os, sys, re, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathutil import ascii2latex, latex_ok

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDOCS = [os.path.join(os.path.dirname(BASE), "paper.md"),
         os.path.join(os.path.dirname(BASE), "experiments_report.md")]

_LATIN = (r"A-Za-z0-9_\^{}()\[\]·×∝∈≠≤≥≈√"
          r"\u0391-\u03c9"
          r"\u0300-\u036f"
          r"\u2212"
          r"'²³⁴⁻⁺₁₂₃₄|<>=+*/.,%\-–—\s")
_CHUNK_RE = re.compile(rf"([{_LATIN}]+)|([^{_LATIN}])")
_TRIGGER = re.compile(r"[_^]|[Σ√∈≠≤≥≈∝·×]|[\u0391-\u03c9]")
# 允许的"英文词"（既是公式成分，又不是自然语言）
ALLOWED_WORDS = {"max", "min", "log", "exp", "sin", "cos", "drop", "full",
                 "flow", "sup", "load", "pax", "cargo", "dom", "int", "year",
                 "mct", "rank", "node", "edge", "frac", "mean"}
# ≥4 个连续 ASCII 字母且不在白名单 → 判定为自然语言词，不是公式
_ENGLISH_WORD = re.compile(r"[A-Za-z]{4,}")

# 显式排除（这些含触发符但不是公式）
EXCLUDE_EXACT = {
    "results_real/sigma_real.csv",
    "rankings_real.csv",
    "sigma_real.csv",
    "MCT ≤", "≤ MACT",
    "Kendall τ", "Kendall τ**",
}
# 由前缀排除
EXCLUDE_PREFIX = ("Kendall",)


def iter_chunks(md_path):
    """产出 (行号, 片段) —— 跳过标题/图片/表格/参考文献区"""
    lines = open(md_path, encoding="utf-8").read().splitlines()
    in_refs = False
    for ln, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("## ") and "参考文献" in s:
            in_refs = True
        if in_refs or s.startswith("#") or s.startswith("![") or s.startswith("|"):
            continue
        line = raw.replace("*", "")   # 去掉加粗标记，与 md2docx 的切分保持一致
        for m in _CHUNK_RE.finditer(line):
            c = m.group(1)
            if not c:
                continue
            core = c.strip()
            if not core or len(core) > 90:
                continue
            if re.fullmatch(r"[\s\d.,%\-–—/()\[\]]*", core):
                continue
            yield ln, core


def main():
    mapping = {}
    rejected = []
    for md in MDOCS:
        if not os.path.exists(md):
            continue
        for ln, core in iter_chunks(md):
            if core in mapping:
                continue
            if core in EXCLUDE_EXACT or core.startswith(EXCLUDE_PREFIX):
                rejected.append((ln, core, "显式排除"))
                continue
            if not _TRIGGER.search(core):
                continue
            words = [w.lower() for w in _ENGLISH_WORD.findall(core)]
            if any(w not in ALLOWED_WORDS for w in words):
                rejected.append((ln, core, f"含英文单词 {words}"))
                continue
            if "%" in core:            # LaTeX 中 % 是注释符，会导致后半段丢失
                rejected.append((ln, core, "含百分号"))
                continue
            latex = ascii2latex(core).strip()
            if not latex_ok(latex):
                rejected.append((ln, core, "LaTeX 转换失败"))
                continue
            mapping[core] = latex

    out = os.path.join(BASE, "code", "math_phrases.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=1, sort_keys=True)

    print(f"已写入 {out}：{len(mapping)} 条公式映射\n")
    print("=" * 100)
    print("【采纳的公式映射】原文  ->  LaTeX")
    print("=" * 100)
    for k in sorted(mapping, key=lambda x: (-len(x), x)):
        print(f"  {k!r:60s} -> {mapping[k]}")
    print("\n" + "=" * 100)
    print("【未采纳（保持纯文本）】")
    print("=" * 100)
    for ln, core, why in rejected:
        print(f"  [{ln}] {core!r}  ({why})")


if __name__ == "__main__":
    main()
