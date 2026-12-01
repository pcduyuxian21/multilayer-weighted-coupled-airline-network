# -*- coding: utf-8 -*-
"""统计 docx 结构：段落数 / 表格数 / 图片数 / OMML 公式数 / 表格行数合计。
用法：python docx_stats.py file1.docx [file2.docx ...]
"""
import sys
import zipfile
import os

from docx import Document

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def stats(path):
    d = Document(path)
    paras = len(d.paragraphs)
    tabs = len(d.tables)
    rows = sum(len(t.rows) for t in d.tables)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        imgs = [n for n in names if n.startswith("word/media/")]
        doc = z.read("word/document.xml").decode("utf-8")
    omml = doc.count("<m:oMath")
    print("%-40s bytes=%9d paras=%4d tables=%2d rows=%3d images=%2d oMath=%3d"
          % (os.path.basename(path), os.path.getsize(path), paras, tabs, rows,
             len(imgs), omml))


for p in sys.argv[1:]:
    if os.path.exists(p):
        stats(p)
    else:
        print("MISSING", p)
