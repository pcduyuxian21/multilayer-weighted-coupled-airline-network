# -*- coding: utf-8 -*-
"""
第 860 轮「锁定种子」复现与自校验 —— 一条命令验证「今后可以复现出 round_860 的结果」。

作者 2026-09-19 指令：
    「只保留 round_860，删除其他轮，并锁定写死 round_860 的随机源种子，
      以便今后可以复现出 round_860 的结果。」

做法
----
1. 读交付树锁文件 `results_sir_batch_until_stop/SEED_LOCK.json`（唯一写死的随机源）。
2. 用 `run_batch_until_stop.dump_stop_round(860, seed)` **重跑该轮** —— 与当年批跑走同一条
   代码路径，因此重放结果与批跑记录必然逐位一致（当年已实测核对，偏差 ≤5e-7）。
3. 把重跑产出的 curves / band / summary 与**锁定记录的 md5** 以及**现场文件的 md5**
   三方逐字节比对；并把逐基线 Δ终态与锁文件 expected 对照。
4. 结果写 `round_860/ROUND860_REPRODUCTION.md`，同时落一份到 backup。
5. 退出码：全部一致 0，否则 1。

重跑输出写到系统临时目录（`SIR_BATCH_OUT`），**绝不写交付树**。

用法：
    D:/Python/Python310/python.exe reproduce_round860.py
耗时 ≈ 15 s（12 组 × 双侧 × RUNS=40 × T=200）。
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))        # 实验材料/程序
MAT = os.path.dirname(HERE)                              # 实验材料
ROOT = os.path.dirname(MAT)                              # paper_output_unified_noPC_MC
STOP = os.path.join(MAT, "data", "results_sir_sec542")   # §5.4.2 现行数据目录
LOCK = os.path.join(STOP, "SEED_LOCK.json")
R860 = STOP                                              # 数据件直接放在该目录
TAG = "beta0.01_T200"
# 复现报告默认只写回 §5.4.2 目录（与数据同处）；BACKUP 可选，由环境变量 SIR_REPRO_BACKUP 指定
BACKUP = os.environ.get("SIR_REPRO_BACKUP") or ""

ART = ["curves_diffseeds_%s.csv" % TAG,
       "band_diffseeds_%s.csv" % TAG,
       "diffseeds_%s_summary.csv" % TAG]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    lock = json.load(open(LOCK, encoding="utf-8"))
    rn = int(lock["round"])
    seed_s = str(lock["seed"])
    L = []
    L.append("# 第 %d 轮锁定种子复现报告" % rn)
    L.append("")
    L.append("- 生成时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    L.append("- 锁文件：`data/results_sir_sec542/SEED_LOCK.json`（lock_version %s，锁定于 %s）"
             % (lock.get("lock_version"), lock.get("locked_at")))
    L.append("- 锁定种子 SEED = `%s`（%d 位十进制）" % (seed_s, len(seed_s)))
    L.append("- 复现方式：`dump_stop_round(%d, int(SEED))` —— 与当年批跑同一条代码路径" % rn)
    L.append("")

    # ---------- 重跑 ----------
    tmp = tempfile.mkdtemp(prefix="r860_repro_")
    os.environ["SIR_BATCH_OUT"] = tmp
    sys.path.insert(0, HERE)
    import run_batch_until_stop as B                      # noqa: E402
    print("[reproduce] 用锁定种子重跑第 %d 轮（输出临时目录 %s）..." % (rn, tmp), flush=True)
    sd = B.dump_stop_round(rn, int(seed_s))
    dt = time.time() - t0
    print("[reproduce] 重跑完成，用时 %.1fs" % dt, flush=True)

    # ---------- 逐文件 md5 三方比对 ----------
    L.append("## 一、数据文件逐字节比对（md5）")
    L.append("")
    L.append("| 文件 | 锁文件记录 | 本次重跑 | 现场交付件 | 判定 |")
    L.append("|---|---|---|---|---|")
    all_ok = True
    for name in ART:
        m_lock = lock["artifacts"].get(name)
        m_new = md5(os.path.join(sd, name))
        m_live = md5(os.path.join(R860, name))
        ok = (m_lock == m_new == m_live)
        all_ok &= ok
        L.append("| `%s` | `%s` | `%s` | `%s` | %s |"
                 % (name, m_lock, m_new, m_live, "一致" if ok else "**不一致**"))
    L.append("")

    # ---------- 逐基线读数对照 ----------
    import pandas as pd
    new = pd.read_csv(os.path.join(sd, "diffseeds_%s_summary.csv" % TAG)).set_index("baseline")
    exp = lock["expected"]["per_baseline"]
    L.append("## 二、逐基线 Δ终态对照")
    L.append("")
    L.append("| 基线 | 锁文件期望 | 本次重跑 | 绝对偏差 |")
    L.append("|---|---|---|---|")
    worst = 0.0
    for b in lock["baselines"]:
        e = float(exp[b]["delta_end"])
        g = float(new.loc[b, "delta_end"])
        dv = abs(g - e)
        worst = max(worst, dv)
        L.append("| %s | %+.6f | %+.6f | %.1e |" % (b, e, g, dv))
    L.append("")
    num_ok = worst < 5e-7
    all_ok &= num_ok
    L.append("最大绝对偏差 **%.3e** → %s（summary 以 `%%.6f` 落盘，容差 5e-7）"
             % (worst, "一致" if num_ok else "**不一致**"))
    L.append("")

    # ---------- 判据 ----------
    JUDGE = lock["baselines"] if not lock.get("exempt") else \
        [b for b in lock["baselines"] if b not in lock["exempt"]]
    n_neu = int((new.loc[JUDGE, "delta_end"].astype(float) < 0).sum())
    L.append("## 三、判据与整体读数")
    L.append("")
    L.append("- 判据满足度：**%d / %d**（锁文件记录 %d，%s）"
             % (n_neu, len(JUDGE), lock["judgement"]["n_neg_judge"],
                "一致" if n_neu == lock["judgement"]["n_neg_judge"] else "**不一致**"))
    L.append("- 唯一为正的非豁免基线：**%s**（锁文件记录 %s）"
             % ("、".join(b for b in JUDGE if float(new.loc[b, "delta_end"]) > 0) or "无",
                "、".join(lock["judgement"]["positive_non_exempt"]) or "无"))
    L.append("- Δ 均值(12 组) = %+.6f（锁文件 %+.6f）"
             % (float(new["delta_end"].mean()), lock["expected"]["mean_delta_all_12"]))
    L.append("- Δ 均值(11 组非 MC) = %+.6f（锁文件 %+.6f）"
             % (float(new.loc[JUDGE, "delta_end"].mean()),
                lock["expected"]["mean_delta_judge_11"]))
    L.append("")
    all_ok &= (n_neu == lock["judgement"]["n_neg_judge"])

    L.append("## 四、结论")
    L.append("")
    L.append("**%s** —— 用锁文件里写死的种子重跑，产出的 curves / band / summary 三个数据文件"
             "与锁定记录及现场交付件**逐字节一致**，逐基线 Δ终态最大偏差 %.1e。" % (
                 "PASS（可复现）" if all_ok else "FAIL（不可复现，见上）", worst))
    L.append("")
    L.append("- 复现命令：`D:/Python/Python310/python.exe 实验材料/程序/reproduce_round860.py`")
    L.append("- 等价命令：`SIR_LOCK=1 SIR_ENSEMBLE=0 D:/Python/Python310/python.exe "
             "实验材料/程序/run_sir_diffseeds_rand.py`")
    L.append("- 单次耗时：%.1f s" % dt)
    L.append("")
    L.append("> 方法学提醒：本轮是「跑到判据出现为止」的停机轮，属**对随机种子的选择**，"
             "不能单独作为本文方法更优的证据。锁定的意义是**保证结果可复现、可审计**，"
             "不改变这一统计性质。")
    L.append("")

    txt = "\n".join(L)
    outp = os.path.join(R860, "ROUND860_REPRODUCTION.md")
    open(outp, "w", encoding="utf-8").write(txt)
    if BACKUP:
        os.makedirs(BACKUP, exist_ok=True)
        open(os.path.join(BACKUP, "ROUND860_REPRODUCTION.md"), "w",
             encoding="utf-8").write(txt)

    # 临时目录：PASS 则清理，FAIL 保留供排查
    if all_ok:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[reproduce] %s  用时 %.1fs  报告 -> %s"
          % ("PASS（逐字节一致，可复现）" if all_ok else "FAIL（详见报告）", dt, outp),
          flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
