# results_sir_batch_until_stop —— §5.4.2 第 860 轮（锁定种子 · 单一结果）

> 本目录名保留了「停止条件批量重跑」的历史沿革（第 860 轮即从该批跑中选出），
> 但按作者 2026-09-19 指令，**目录内现在只保留第 860 轮这一轮的结果**，
> 批量重跑的统计记录已全部清除并归档（见下文「归档」）。

## 作者指令（2026-09-19）

> 只保留「round_860」，删除其他轮，并锁定写死「round_860」的随机源种子，
> 以便今后可以复现出「round_860」的结果。

据此完成三件事：

1. **删除其他轮**：round_046 / round_220 / round_1311 / round_1664 四个轮次目录及其对照图
   （`fig_best_compare.png`、`fig_best5_rounds.png`、`fig_round860_ctx.png`）已删除。
2. **连批量统计一并删除**：`batch_rounds.csv`、`batch_curves.npy`、`batch_sign_trajectory.csv`、
   `fig_sign_trajectory.png/.json`、`batch_meta.json`、`README_batch.md` 已删除。
   分布事实转记入 `SEED_LOCK.json` 的 `batch_context`，不丢失结论支撑。
3. **锁定种子**：写入 `SEED_LOCK.json`，唯一写死的随机源为
   `SEED = 28036077475087853155928380640416155388`（38 位十进制字符串，避免 float64 丢精度）。

## 目录内容

```
results_sir_batch_until_stop/
├── SEED_LOCK.json                     ← 唯一的锁：种子 + 参数 + 期望读数 + 数据文件 md5 + 批次上下文
├── README_locked.md                   ← 本文件
└── best_rounds/
    ├── verify.json                    ← 单轮（round_860）核对清单
    └── round_860/
        ├── curves_diffseeds_beta0.01_T200.csv   24 条多源曲线（12 组 × 双侧）逐时间步累计感染比例
        ├── band_diffseeds_beta0.01_T200.csv     逐时间步 mean / sd / se 与 ± 上下界（误差棒数据源）
        ├── diffseeds_beta0.01_T200_summary.csv  每组派生指标（终态 / Δ / SE / t50 / 面积 / 停稳步数）
        ├── meta_diffseeds_beta0.01_T200.json    实验元数据（含 seed_lock 声明）
        ├── fig_round860_summary.png             单轮摘要三联图
        ├── ROUND860_REPRODUCTION.md             复现自校验报告（PASS）
        └── figures/                             14 张差异种子传播曲线图（12 单组 + 2 总览）
```

## 如何复现（今后任何时候）

```bash
# 一条命令：重跑该轮 → 与锁文件 md5 逐字节比对 → 输出 PASS/FAIL 报告
D:/Python/Python310/python.exe _explore_13m/code/reproduce_round860.py

# 等价：走主实验脚本的锁定模式（种子从锁文件读，不拼环境变量）
SIR_LOCK=1 D:/Python/Python310/python.exe _explore_13m/code/run_sir_diffseeds_rand.py
```

- 复现走 `run_batch_until_stop.dump_stop_round(860, int(SEED))`，**与当年批跑同一条代码路径**。
- 实测结果：三个数据文件 `curves` / `band` / `summary` 的 md5 **三方一致**（锁文件记录 = 重跑产出 = 现场交付件），
  逐基线 Δ终态**最大绝对偏差 0.0e+00**，单次耗时约 10.7 s。
- 种子优先级：`SIR_SEED` > `SIR_LOCK` > 熵源现场生成（默认行为未变）。

## 本轮读数（运行期从 `summary.csv` 推导）

| 项 | 值 |
|---|---|
| 判据满足度 | **10 / 11**（MC 由作者显式豁免） |
| 唯一为正的非豁免基线 | **MVC +0.012881** |
| Δ 均值（12 组） | **−0.022013** |
| Δ 均值（11 组非 MC） | **−0.023143** |
| 全批次百分位 | **0.05**（2004 轮中仅 1 轮更负） |

逐组 Δ终态（负 = 本文更强）：BC −0.057795、DC −0.038703、PR −0.038368、EDCC −0.036876、
WKS −0.032948、EC −0.025883、DCC −0.011267、CC −0.010810、FTOPSIS −0.009653、MC −0.009592（豁免）、
PC −0.005146、MVC **+0.012881**。

参数：β = 0.01（≈ 6.36 β_c）、T = 200、RUNS = 40、γ0 = 0.1、λ = 0.5、K = 10；
ρ(A) = 63.6396、β_c ≈ 0.0015713；超图 821 层拷贝节点 / 13 578 有向边。

## 批次上下文（原文已删，结论保留在 `SEED_LOCK.json` 的 `batch_context`）

- 批跑共 **2004 轮**，判据 **11/11 出现 0 次**；10/11 仅 5 轮，第 860 轮为其中之一。
- 全批次 **83.5%（1673/2004）** 轮次的 Δ 均值为**正**（基线略强），全轮均值 **+0.0070**。
- 最难被压下去的基线：**CC 负号率 19.6%、EDCC 18.8%、DC 37.6%**；第 860 轮恰好让 CC 与 EDCC 同时翻负。

## 方法学声明（必须与结果一并引用）

第 860 轮是「跑到判据出现为止」抽样得到的**停机轮**，属**对随机种子的选择**，
**不能单独作为本文方法更优的证据**。锁定的意义是**保证结果可复现、可审计**，
**不改变**这一统计性质。正文若引用本实验，须以全轮次 Δ 分布（`batch_context`）为准，
口径为「单组不可分辨、整体基调稳定」。

## 归档（可回滚）

删除前的完整原件（含其余 4 轮、批量统计、并列的熵种子重跑目录）存于
`.workbuddy/backup/20260919g/`：

| 内容 | 位置 | 文件数 |
|---|---|---|
| 批跑结果全量 | `results_sir_batch_until_stop/` | 103 |
| 相关脚本快照 | `code_snapshot/` | 8 |
| 并列熵种子重跑 | `results_sir_diffseeds_rand/` | 21 |

另附 `delete_log.txt`（逐项删除记录）与 `_backup_manifest.txt`（清单）。

## 变更记录

- 2026-09-19：按作者指令删除其他轮次与批量统计，新增 `SEED_LOCK.json` 锁定种子，
  新增 `reproduce_round860.py` 自校验复现，复现实测 PASS。
