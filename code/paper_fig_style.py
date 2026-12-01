# -*- coding: utf-8 -*-
"""实验图统一字号 + 图例自动避让的共用工具（2026-10-14 引入）。

作者要求（2026-10-14）：
  · 指定实验图的所有文字统一为同一字号（14 或 16）；
  · 有图例者，图例框必须完整落在主图（坐标框）内部，且尽量不遮挡任何数据图元；
  · 其余内容（数据、配色、线型、画布尺寸）不变。

用法：在每个 `redraw_pdf_fig*.py` 的 `import matplotlib.pyplot as plt` 之后加两行

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paper_fig_style import use_fontsize
    use_fontsize(14)            # fig08 用 16

实现原理：monkeypatch `matplotlib.figure.Figure.savefig`，在真正落盘之前
  (1) 遍历 figure 内所有可见 Text，统一字号；
  (2) 对每个图例，在「原位置 → best → 九宫格位置」×「列数」的候选集中搜索：
      完全落在主图框内 + 覆盖数据点最少的组合（必要时用 y/x 轴留白换空间）；
  (3) 重新 `tight_layout()` 后写盘。

为什么用 monkeypatch 而不是逐个改 `fontsize=` 参数：原脚本十余处硬编码字号，
逐个改容易遗漏且难以维护；统一在后处理阶段兜底才能保证「所有文字」。
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.text as mtext
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

# ---------------------------------------------------------------- 配色
# 《Nature》系配色（ggsci::npg，Nature Publishing Group 常用色板），
# 与全文共用的「本文方法」高亮红 #C0392B 组合使用。
C_HL = "#C0392B"                                   # 本文方法 / 高亮（与其它图一致）
NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
       "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"]
C_GRP3 = ["#3C5488", "#00A087", "#E64B35"]         # 三序列并列（事件组 / 业务层）
C_SEQ4 = ["#8491B4", "#4DBBD5", "#3C5488", C_HL]  # 消融四组（末组为本文方案，高亮）

# ---------------------------------------------------------------- 方法配色（跨图统一）
# ★ 作者 2026-10-14 第三轮指令：图 6 / 图 8 / 图 9 / 图 10 中「同一方法必须用同一颜色」，
#   以图 8（多源传播曲线）的用色为准，其余三图向它对齐。图例顺序也统一为 METHOD_ORDER。
C_METHOD = {
    "OURS":    C_HL,        # Proposed
    "DC":      "#1F6F3F",
    "BC":      "#E67E22",
    "CC":      "#8E44AD",
    "EC":      "#16A085",
    "PR":      "#2980B9",
    "WKS":     "#F1C40F",
    "EDCC":    "#7F8C8D",
    "DCC":     "#D35400",
    "PC":      "#9B59B6",
    "FTOPSIS": "#34495E",
}
METHOD_ORDER = ["OURS", "DC", "BC", "CC", "EC", "PR", "WKS",
                "EDCC", "DCC", "PC", "FTOPSIS"]


def method_label(m):
    """方法名 → 图例文字（OURS 统一显示为 Proposed）。"""
    return "Proposed" if m == "OURS" else m


def ticks(lo, hi, step, ndec=10):
    """闭区间刻度序列 lo, lo+step, …, ≤ hi（避免浮点尾巴导致的丢最后一根）。"""
    n = int(np.floor((hi - lo) / step + 1e-9))
    return [round(lo + step * i, ndec) for i in range(n + 1)]

# ---------------------------------------------------------------- 内部状态
_ORIG_SAVEFIG = Figure.savefig
_ACTIVE_FS = None
DEBUG = False          # True 时打印每个候选位置的评分（调试用）
REPORT = []


# ---------------------------------------------------------------- 工具函数
def _inside_ratio(a: Bbox, b: Bbox) -> float:
    """a 有多少比例落在 b 内（面积比）。"""
    inter = Bbox.intersection(a, b)
    if inter is None or inter.width <= 0 or inter.height <= 0:
        return 0.0
    area = max(1e-9, float(a.width) * float(a.height))
    return float(inter.width) * float(inter.height) / area


def _data_points(ax):
    """主图内所有数据点的显示坐标（折线点 / 散点 / 柱体角点 / 误差棒端点）。"""
    pts = []
    for l in ax.lines:
        try:
            xy = np.asarray(l.get_xydata(), dtype=float)
        except Exception:
            continue
        if len(xy):
            pts.append(ax.transData.transform(xy))
    for c in ax.collections:
        try:
            offs = np.asarray(c.get_offsets(), dtype=float)
        except Exception:
            continue
        if len(offs):
            pts.append(ax.transData.transform(offs))
    for p in ax.patches:
        try:
            v = p.get_patch_transform().transform(p.get_path().vertices)
            pts.append(ax.transData.transform(v))
        except Exception:
            pass
    return pts


def _text_boxes(ax, renderer, skip):
    """标注文字的显示坐标包围盒（图例自身的文字用 skip 排除）。"""
    out = []
    for t in ax.texts:
        if t in skip:
            continue
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width > 0 and bb.height > 0:
            out.append(bb)
    return out


def _ncol_of(lg, default=1):
    for attr in ("_ncols", "ncols"):
        v = getattr(lg, attr, None)
        if isinstance(v, int) and v >= 1:
            return v
    return default


# ---------------------------------------------------------------- 核心：单个图例的避让
# 实现要点：matplotlib 的 Legend 在 __init__ 里就把内容盒打包好，事后改 `_ncols`
# 或 `_init_legend_box` 都会留下“旧盒子”残留 —— 这些残留会被 `tight_layout` 计入，
# 导致主图被反复压缩。因此这里一律**用公开接口重建图例**（先 remove 再 ax.legend），
# 绝不手动调用私有排版函数。
EXPAND_FACTORS = (1.06, 1.12, 1.20, 1.30, 1.45, 1.65, 1.90, 2.20)

_COMPACT = dict(handlelength=0.9, handletextpad=0.35, columnspacing=0.7,
                labelspacing=0.22, borderpad=0.25, borderaxespad=0.30)


def _legend_props(lg):
    """读出原图例的观感属性，重建时原样保留（只改位置/列数字号）。"""
    prop = dict(frameon=bool(lg.get_frame_on()))
    try:
        a = lg.get_frame().get_alpha()
        if a is not None:
            prop["framealpha"] = a
    except Exception:
        pass
    try:
        t = lg.get_title().get_text()
        if t:
            prop["title"] = t
    except Exception:
        pass
    # 观感细节一并保留（否则“原地重建图例”会把原脚本设定的间距吃掉）
    for attr in ("handlelength", "handletextpad", "columnspacing",
                 "labelspacing", "borderpad", "borderaxespad",
                 "markerscale"):
        try:
            prop[attr] = getattr(lg, attr)
        except Exception:
            pass
    return prop


def _handles_labels(lg):
    """取出图例自身的 handles / labels（保留原图例的自定义顺序）。

    ⚠ 不能用 `ax.get_legend_handles_labels()`：它按 artists 的创建顺序返回，
      会把脚本里显式指定的图例顺序（如 Proposed→DC→BC→…）打乱。
    """
    try:
        labels = [t.get_text() for t in lg.get_texts()]
    except Exception:
        labels = []
    handles = getattr(lg, "legend_handles", None) or \
        getattr(lg, "legendHandles", None) or []
    if handles and labels and len(handles) == len(labels):
        return list(handles), labels
    return [], []


def _make_legend(ax, handles, labels, nc, loc, prop, fs, compact=False):
    cur = ax.get_legend()
    if cur is not None:
        try:
            cur.remove()
        except Exception:
            pass
    kw = dict(loc=loc, ncols=nc)
    kw.update(prop)
    if compact:
        kw.update(_COMPACT)
    lg = ax.legend(list(handles), list(labels), **kw)
    plt.setp(lg.get_texts(), fontsize=fs)
    if lg.get_title() is not None:
        lg.get_title().set_fontsize(fs)
    return lg


def _place_legend(lg0, ax, renderer, fname, fs):
    if ax is None:                       # 图级图例：本项目暂未用到，保持原样
        return None
    fig = ax.figure
    # ⚠ 优先用图例自身的顺序：脚本里显式指定的图例顺序必须保留。
    handles, labels = _handles_labels(lg0)
    if not handles:
        handles, labels = ax.get_legend_handles_labels()
    n_entry = max(1, len(labels))
    prop = _legend_props(lg0)
    orig_label = _loc_name(lg0)
    orig_ncol = _ncol_of(lg0)

    ncols = [orig_ncol] + [k for k in (1, 2, 3, 4, 6)
                           if 1 <= k <= n_entry and k != orig_ncol]
    # 刻意不使用 loc=0（“best”）：它每次 draw 都重算，无法保证“量到的位置 == 落盘位置”。
    locs = ([lg0._loc] if lg0._loc != 0 else []) + [k for k in range(1, 11)]

    def _measure(lg):
        lg.draw(renderer)               # 只重绘图例即可刷新包围盒（比全图重绘快百倍）
        bb = lg.get_window_extent(renderer)
        frame = ax.patch.get_window_extent(renderer)
        skip = set(lg.get_texts())
        boxes = _text_boxes(ax, renderer, skip)
        covered = 0
        # ⚠ 必须在每次度量时重算：坐标范围一旦调整，数据点的显示坐标随之改变，
        #   用度量前的缓存会得到“改善为零”的假象。
        for P in _data_points(ax):
            if P.size == 0:
                continue
            covered += int(((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) &
                            (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)).sum())
        ntxt = sum(1 for b in boxes if Bbox.intersection(b, bb) is not None)
        return bb, covered, ntxt, _inside_ratio(bb, frame)

    def _search(compact):
        found = []
        for nc in ncols:
            for lc in locs:
                try:
                    lg = _make_legend(ax, handles, labels, nc, lc, prop, fs, compact)
                    bb, cov, ntxt, r_in = _measure(lg)
                except Exception:
                    continue
                if bb.width <= 0 or bb.height <= 0:
                    continue
                tier = 0 if r_in >= 0.999 else 1
                cand = (tier, cov + 3 * ntxt, -int(nc == orig_ncol), nc, lc,
                        dict(bb=bb, cov=cov, ntxt=ntxt, tier=tier,
                             compact=compact))
                if DEBUG:
                    print("    [cand%s] ncol=%d loc=%-4s tier=%d cov=%d/%d "
                          "size=%.0fx%.0f in=%.3f"
                          % ("*compact*" if compact else "", nc, lc, tier,
                             cov, ntxt, bb.width, bb.height, r_in))
                found.append(cand)
        return found

    cands = _search(False)
    if cands and min(c[0] for c in cands) > 0:   # 常规排布放不进主图框 -> 紧凑排布
        cands += _search(True)
    if not cands:
        return None

    base = dict(xlim=ax.get_xlim(), ylim=ax.get_ylim())
    # 只在“最接近无遮挡”的若干候选上再做留白微调，避免无效搜索
    seen, order = set(), []
    for c in sorted(cands, key=lambda c: (c[0], c[1], c[2])):
        key = (c[3], c[4], c[5]["compact"])
        if key in seen:
            continue
        seen.add(key)
        order.append(c)
        if len(order) >= 8:
            break

    best_cfg = None
    for cand in order:
        tier, score, _, nc, lc, info = cand
        _restore_limits(ax, base)
        lg = _make_legend(ax, handles, labels, nc, lc, prop, fs, info["compact"])
        bb, cov, ntxt, r_in = _measure(lg)
        cur = (0 if r_in >= 0.999 else 1, cov + 3 * ntxt)
        used = 0
        if cur[1] > 0:                            # 坐标留白换空间
            for fact in EXPAND_FACTORS:
                state = _expand_limits(ax, lg, fact)
                if state is None:
                    continue
                bb2, cov2, ntxt2, r2 = _measure(lg)
                new = (0 if r2 >= 0.999 else 1, cov2 + 3 * ntxt2)
                if new < cur:
                    cur, used, bb, cov, ntxt = new, fact, bb2, cov2, ntxt2
                    if cur[1] == 0 and cur[0] == 0:
                        break
                else:
                    _restore_limits(ax, state)
        if best_cfg is None or cur < best_cfg[0]:
            best_cfg = (cur, nc, lc, info["compact"], used,
                        dict(bb=bb, cov=cov, ntxt=ntxt, tier=cur[0],
                             expand=used or None))
        if best_cfg[0][1] == 0 and best_cfg[0][0] == 0:
            break

    _restore_limits(ax, base)
    cur, nc, lc, compact, used, info = best_cfg
    lg = _make_legend(ax, handles, labels, nc, lc, prop, fs, compact)
    for fact in EXPAND_FACTORS:                   # 重放留白（逐级累乘）
        if _expand_limits(ax, lg, fact) is None:
            break
        if abs(fact - used) < 1e-9:
            break

    return dict(file=fname, loc=_loc_name(lg), ncol=nc, tier=int(cur[0]),
                covered=int(info["cov"]), orig=orig_label,
                expand=info.get("expand"),
                bbox=tuple(round(float(v), 1) for v in info["bb"].bounds))


def _loc_name(lg):
    lc = lg._loc
    names = {0: "best", 1: "upper right", 2: "upper left", 3: "lower left",
             4: "lower right", 5: "right", 6: "center left", 7: "center right",
             8: "lower center", 9: "upper center", 10: "center"}
    return names.get(int(lc), str(lc))


def _expand_limits(ax, lg, fact):
    """按图例所在方位把坐标范围放大 fact 倍，返回可还原的状态。"""
    try:
        bb = lg.get_window_extent()
        fr = ax.patch.get_window_extent()
    except Exception:
        return None
    if bb.width <= 0 or fr.width <= 0:
        return None
    up = (bb.y0 + bb.y1) / 2 > (fr.y0 + fr.y1) / 2
    right = (bb.x0 + bb.x1) / 2 > (fr.x0 + fr.x1) / 2
    st = dict(xlim=ax.get_xlim(), ylim=ax.get_ylim(),
              xscale=ax.get_xscale(), yscale=ax.get_yscale())
    if _stretch(ax, "y", up, fact, st["ylim"], st["yscale"]):
        return st
    if _stretch(ax, "x", right, fact, st["xlim"], st["xscale"]):
        return st
    return None


def _stretch(ax, which, hi, fact, lim, scale):
    lo_v, hi_v = lim
    if not (np.isfinite(lo_v) and np.isfinite(hi_v)) or hi_v == lo_v:
        return False
    if scale == "log":
        l0, l1 = np.log10(max(lo_v, 1e-12)), np.log10(max(hi_v, 1e-12))
        span = l1 - l0
        if hi:
            l1 = l0 + span * fact
        else:
            l0 = l1 - span * fact
        try:
            ax.set_ylim(10 ** l0, 10 ** l1) if which == "y" else ax.set_xlim(10 ** l0, 10 ** l1)
        except Exception:
            return False
    else:
        span = hi_v - lo_v
        if hi:
            hi_v = lo_v + span * fact
        else:
            lo_v = hi_v - span * fact
        try:
            if which == "y":
                ax.set_ylim(lo_v, hi_v)
            else:
                ax.set_xlim(lo_v, hi_v)
        except Exception:
            return False
    return True


def _restore_limits(ax, st):
    try:
        ax.set_xlim(*st["xlim"]); ax.set_ylim(*st["ylim"])
    except Exception:
        pass


def _wrap_long_titles(fig, renderer):
    """字号调大后长标题会溢出画布（bbox_inches='tight' 会把画布一并拉宽）。

    这里只做「按词折行」，不改任何文字内容：当某条标题的渲染宽度超过其主图宽度时，
    二分搜索一个最大行宽，把它拆成多行。
    """
    import textwrap
    n = 0
    for ax in fig.axes:
        t = ax.title
        s = t.get_text()
        if not s or len(s) < 12:
            continue
        limit = ax.patch.get_window_extent(renderer).width
        if limit <= 0 or t.get_window_extent(renderer).width <= limit:
            continue
        # 二分找「最宽且仍不超界」的行宽 —— 使折行数最少（保留最大的可读性）
        best, best_w = None, None
        lo, hi = 12, len(s)
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = "\n".join(textwrap.wrap(
                s, mid, break_long_words=False, break_on_hyphens=False))
            t.set_text(cand)
            if t.get_window_extent(renderer).width <= limit:
                best, best_w = cand, mid
                lo = mid + 1          # 还能再宽一点 -> 折行更少
            else:
                hi = mid - 1
        t.set_text(best if best is not None else s)
        if best is not None:
            n += 1
    return n


# ---------------------------------------------------------------- 逐图配置
# ★ 作者 2026-10-14 第三轮指令：坐标范围 / 刻度 / 图例位置按图指定，不再由算法自由选择。
#
#     from paper_fig_style import configure, ticks
#     configure("fig04a_distinct_ranks.pdf",
#               ylim=(0, 400), yticks=ticks(0, 400, 50),
#               legend=dict(loc="upper center", ncols=3, framealpha=1.0))
#
# legend 一旦给出，就用 `_pin_legend` 定点放置：不动坐标范围、不做留白微调。
_OVERRIDES = {}
_POST_LAYOUT = {}


def post_layout(name, func):
    """登记一个「最终版式定型后、写盘前」执行的回调 func(fig, renderer)。

    适用对象：像素位置敏感的标注（例如地图上十个机场名标按占位避让摆放）。
    这类标注若在脚本里排，tight_layout 之后再一次版式计算就会把它打乱，
    因而必须放到最后一刻执行。
    """
    _POST_LAYOUT.setdefault(name, []).append(func)


def configure(name, ylim=None, yticks=None, yticklabels=None,
              xlim=None, xticks=None, xticklabels=None, legend=None):
    ov = _OVERRIDES.setdefault(name, {})
    for k, v in dict(ylim=ylim, yticks=yticks, yticklabels=yticklabels,
                     xlim=xlim, xticks=xticks, xticklabels=xticklabels,
                     legend=legend).items():
        if v is not None:
            ov[k] = v


def text_size(name, pred, size):
    """把某张图里**满足条件的一小类文字**设为单独字号（全局统一字号之外的例外）。

    典型用途：热图格内数字。格子尺寸有限，跟着全局 14 号走会溢出格子，
    作者要求单独降到 13 号。`pred(t)` 为 True 的文字才改用 `size`。

        text_size("fig05_kendall_heatmap.pdf",
                  lambda t: re.fullmatch(r"-?\\d\\.\\d\\d", t.get_text()) is not None,
                  13)
    """
    ov = _OVERRIDES.setdefault(name, {})
    ov.setdefault("textsizes", []).append((pred, size))


def _apply_axis_spec(fig, ov):
    for ax in fig.axes:
        if ov.get("ylim") is not None:
            ax.set_ylim(*ov["ylim"])
        if ov.get("yticks") is not None:
            ax.set_yticks(list(ov["yticks"]))
            if ov.get("yticklabels") is not None:
                ax.set_yticklabels(list(ov["yticklabels"]))
        if ov.get("xlim") is not None:
            ax.set_xlim(*ov["xlim"])
        if ov.get("xticks") is not None:
            ax.set_xticks(list(ov["xticks"]))
            if ov.get("xticklabels") is not None:
                ax.set_xticklabels(list(ov["xticklabels"]))


def _pin_legend(lg0, ax, renderer, spec, fs, fname):
    """按作者指定位置放置图例（不动坐标范围、不搜索候选位置）。"""
    if ax is None:
        return None
    handles, labels = _handles_labels(lg0)
    if not handles:
        handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    prop = _legend_props(lg0)
    for k in ("frameon", "framealpha", "title"):
        if k in spec:
            prop[k] = spec[k]
    nc_req = spec.get("ncols", _ncol_of(lg0))
    orig = _loc_name(lg0)

    def _eval(nc, compact):
        lg = _make_legend(ax, handles, labels, nc, spec["loc"], prop, fs, compact)
        lg.draw(renderer)
        bb = lg.get_window_extent(renderer)
        frame = ax.patch.get_window_extent(renderer)
        skip = set(lg.get_texts())
        boxes = _text_boxes(ax, renderer, skip)
        covered = 0
        for P in _data_points(ax):
            if P.size == 0:
                continue
            covered += int(((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) &
                            (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)).sum())
        ntxt = sum(1 for b in boxes if Bbox.intersection(b, bb) is not None)
        return dict(lg=lg, bb=bb, frame=frame, covered=covered, ntxt=ntxt,
                    inside=_inside_ratio(bb, frame), nc=nc, compact=compact)

    # 位置严格按指令，但“必须完整落在主图框内”是硬约束：
    # 在保留请求列数的前提下依次尝试 常规/紧凑 排布；都放不下时再微调列数。
    ncs = [nc_req] + [k for k in (1, 2, 3, 4, 5, 6)
                      if 1 <= k <= len(labels) and k != nc_req]
    cands = []
    for nc in ncs:
        for compact in (False, True):
            if compact and nc != nc_req:      # 紧凑排布是最后的退路
                continue
            try:
                cands.append(_eval(nc, compact))
            except Exception:
                continue
    if not cands:
        return None
    # 方位完全按指令；在“都完整落在框内”的前提下，优先级依次为
    # ① 遮挡最少（延续 2026-10-14 第二轮的硬约束） ② 列数最接近请求值 ③ 非紧凑排布。
    cands.sort(key=lambda d: (0 if d["inside"] >= 0.999 else 1,
                              d["covered"] * 1000 + d["ntxt"] * 1000,
                              abs(d["nc"] - nc_req), int(d["compact"])))
    best = cands[0]
    # ⚠ 上面只是“试排”：最后留在图上的必须是选中的那一版，否则落盘的是最后一个候选。
    lg = _make_legend(ax, handles, labels, best["nc"], spec["loc"], prop, fs,
                      best["compact"])
    lg.draw(renderer)
    bb = lg.get_window_extent(renderer)
    frame = ax.patch.get_window_extent(renderer)
    return dict(file=fname, loc=_loc_name(lg), ncol=best["nc"],
                tier=0 if best["inside"] >= 0.999 else 1,
                covered=int(best["covered"]), orig=orig, expand=None,
                pinned=True, compact=best["compact"],
                bbox=tuple(round(float(v), 1) for v in bb.bounds))


# ---------------------------------------------------------------- savefig 钩子
def _apply(fig, fs, fname):
    for t in fig.findobj(mtext.Text):
        t.set_fontsize(fs)
    ov = _OVERRIDES.get(fname, {})
    # 例外字号（如热图格内数字）：必须在 draw / tight_layout 之前改，版式才会按它排版
    for pred, sz in ov.get("textsizes", []):
        for t in fig.findobj(mtext.Text):
            try:
                if pred(t):
                    t.set_fontsize(sz)
            except Exception:
                pass
    fig.canvas.draw()
    _apply_axis_spec(fig, ov)
    renderer = fig.canvas.get_renderer()
    _wrap_long_titles(fig, renderer)
    # 顺序很关键：tight_layout 让坐标几何定型 -> 再搜索图例位置 -> 之后不再触碰
    # 任何会改变几何的调用（否则“量到的位置 ≠ 落盘的位置”）。
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    res = []
    lgspec = ov.get("legend")
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is None:
            continue
        if lgspec:                     # 作者指定位置 -> 定点放置，不再搜索
            r = _pin_legend(lg, ax, renderer, lgspec, fs, fname)
        else:
            r = _place_legend(lg, ax, renderer, fname, fs)
        if r:
            res.append(r)
    # 兜底：任何情况都以作者设定的坐标范围/刻度为准（自动搜索可能改过 ylim）
    if ov:
        _apply_axis_spec(fig, ov)
    # 像素敏感的标注：放到版式全部定型之后再排（见 post_layout 的说明）
    renderer = fig.canvas.get_renderer()
    for cb in _POST_LAYOUT.get(fname, []):
        try:
            cb(fig, renderer)
        except Exception as exc:
            print("[style][post_layout] %s: %s" % (fname, exc))
    REPORT.extend(res)
    fig.canvas.draw()
    return res


def _patched(self, fname, *a, **k):
    if _ACTIVE_FS:
        try:
            _apply(self, _ACTIVE_FS, str(fname).replace("\\", "/").split("/")[-1])
        except Exception as exc:          # 样式失败不应阻断出图
            print("[style][warn] %s: %s" % (fname, exc))
    return _ORIG_SAVEFIG(self, fname, *a, **k)


def use_fontsize(fs):
    """安装全局钩子：此后所有 Figure.savefig 都按 fs 号字排版。"""
    global _ACTIVE_FS
    _ACTIVE_FS = fs
    Figure.savefig = _patched
    return fs


def uninstall():
    global _ACTIVE_FS
    _ACTIVE_FS = None
    Figure.savefig = _ORIG_SAVEFIG


def report_lines():
    out = []
    for r in REPORT:
        out.append("[style] %-32s loc=%-12s ncol=%d tier=%d covered=%d%s"
                   % (r["file"], r["loc"], r["ncol"], r["tier"], r["covered"],
                      "  ylim/xlim x%.2f" % r["expand"] if r["expand"] else ""))
    return out
