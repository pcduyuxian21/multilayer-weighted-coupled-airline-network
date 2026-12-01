# -*- coding: utf-8 -*-
"""绘制方法总体框架图 fig0"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fig, ax = plt.subplots(figsize=(11.5, 6.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

def box(x, y, w, h, text, fc="#eaf2fa", ec="#2c5f8a", fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, color="#555", lw=1.3))

# 输入层
box(2, 46, 22, 10, "航空运输原始数据\n航班时刻表 / 票价 / 客货流量\n机场吞吐量与中转数据", "#fdf3e7", "#c0392b")
box(2, 30, 22, 10, "数据预处理\n极差归一化\n(成本型 / 效益型)", "#fdf3e7", "#c0392b")

# 模型构建
box(30, 46, 26, 10, "三层加权网络构建\n国内客运层 / 国际客运层 / 货运层", "#eaf2fa")
box(30, 32, 26, 10, "流量-费用双权重体系\n流量权重 w_F = a1·f + a2·q\n费用权重 w_C = b1·t + b2·p + b3·(1-f)", "#eaf2fa")
box(30, 18, 26, 10, "层间耦合机制\n机场物理共址耦合边\n耦合权重 c = g1·规模 + g2·中转率", "#eaf2fa")

# 三维评估
box(62, 46, 22, 10, "拓扑维度\n多层度中心性 MDC\n多层介数中心性 MBC\n超矩阵特征向量中心性 MEC", "#e9f7ef", "#1e8449")
box(62, 32, 22, 10, "功能维度\n吞吐量 / 航线收益 / 市场份额\n衔接密度 / 多层连接强度", "#e9f7ef", "#1e8449")
box(62, 18, 22, 10, "动态维度\n级联失效规模 S\n传播范围 R / 恢复难度 H", "#e9f7ef", "#1e8449")

# 综合评价
box(88, 32, 11, 10, "CRITIC\n客观赋权\n+\nTOPSIS\n综合排序", "#f4ecf7", "#7d3c98", fs=9)
box(88, 16, 11, 10, "灵敏度分析\n节点重要性\n排序输出", "#f4ecf7", "#7d3c98", fs=9)

arrow(24, 51, 30, 51); arrow(24, 35, 30, 37)
arrow(24, 51, 30, 51)
arrow(13, 46, 13, 40)
arrow(43, 46, 43, 42); arrow(43, 32, 43, 28)
arrow(56, 51, 62, 51); arrow(56, 37, 62, 37); arrow(56, 23, 62, 23)
arrow(84, 51, 88, 39); arrow(84, 37, 88, 37); arrow(84, 23, 88, 33)
arrow(93.5, 32, 93.5, 26)

ax.text(50, 58.5, "多层加权耦合航空网络节点重要性评估方法总体框架", ha="center", fontsize=13, weight="bold")
plt.tight_layout()
plt.savefig(f"{BASE}/figures/figures/fig0_framework.png", dpi=200)
print("OK")
