# MolOpt-Agentic-RL v1 复现

上游项目：[TashanGKD/MolOpt-Agentic-RL](https://github.com/TashanGKD/MolOpt-Agentic-RL) · 上游教程：[docs/tutorial.md](docs/tutorial.md)

本仓库是对上游 **v1 最小闭环**（`docs/tutorial.md` + `configs/v1.yaml`）的完整复现：使用 `uv` 管理依赖，在本地 CPU 上通过 **PyTRIO** 完成 `Qwen/Qwen3.5-4B` 的 20 步 PPO Agentic RL 训练，并在 40 道盲测题上完成四组评测与图表重生成。

- 复现日期：2026-12-18
- 环境：Windows + Git Bash，`uv 0.9.18`，锁文件锁定 `pytrio==0.2.11`、`rdkit 2026.9.3`、`swanlab 0.10.6`
- 硬件：无 CUDA / 无独立 GPU，全部本地计算为 CPU 上的 RDKit 工具调用
- 详细记录（含改动说明与逐项对比）：[REPRODUCTION.md](REPRODUCTION.md)

## 复现结果

40 题盲测（temperature=0.2，最多 4 次 RDKit 工具调用）：

| 指标 | Base Text-Only | Base + RDKit | Step 10 | Step 20 |
|-|-|-|-|-|
| 5 项全达标 (`strict_success_rate`) | 0.0% | 0.0% | 22.5% | **25.0%** (10/40) |
| 合法 SMILES 产出 (`format_valid_rate`) | 0.0% | 5.0% | 37.5% | **55.0%** (22/40) |
| 平均 Reward | -0.500 | -0.443 | +0.017 | **+0.214** |
| 平均 QED（有效分子） | — | 0.872 | 0.841 | 0.803 |
| 平均 ΔQED | — | +0.362 | +0.327 | +0.291 |
| 平均 Tanimoto | — | 0.449 | 0.508 | 0.483 |
| 平均 SA Score | — | 3.06 | 2.07 | 2.31 |
| 平均工具调用次数 | 0.00 | 3.60 | 2.80 | 2.75 |
| 截断率 (`truncated_rate`) | 0.0% | 77.5% | 17.5% | **17.5%** |

![MolOptBench 40 题四维性能榜单](docs/images/benchmark_leaderboard.png)

交叉评测：Step 20 模型在上游自带测试集上 5 项全达标 **20.0%**（8/40）、合法 SMILES 产出 55.0%、平均 Reward **+0.155**、截断率 15.0%，见 `outputs/eval_cross/molopt-rl-ppo-on-shipped-test/summary.json`。

与上游教程 Step 20 数值对比：

| 指标 | 上游教程 Step 20 | 本次 Step 20 |
|-|-|-|
| 5 项全达标 | 15.0% | **25.0%** |
| 有效修改分子 | 90.0% | 55.0% |
| 显著提 QED | 47.5% | 40.0% |
| 警示基团清除 | 55.6% | 35.0% (7/20) |
| 截断率 | 0.0% | 17.5% |
| 平均 Reward | +0.589 | +0.214 |

结论：训练链路完整跑通，5 项全达标率与平均 Reward 显著高于 Base（0% → 25%，-0.443 → +0.214）；但末步在「稳定交付合法分子 / 不截断」上不及教程，训练过程 reward 波动较大（Step 18 达 +0.274，Step 19 回落至 -0.206），末步不是最优步。

## 复现流程

```bash
# 1. 安装依赖（锁文件版本；国内可加 --default-index https://mirrors.aliyun.com/pypi/simple/）
uv sync --extra dev

# 2. 本地验证（无需 API Key）
uv run pytest -v                  # 27 passed
uv run python demo_visualize.py   # 生成 outputs/demo/ 下 3 个离线可视化产物

# 3. 准备数据（ModelScope testUser/zinc250k，切分 200 / 30 / 40）
uv run python prepare_data.py --config configs/v1.yaml

# 4. 20 步 PPO 训练（Qwen3.5-4B，LoRA r=32，batch=4 × group=6，max_tool_calls=4）
uv run trio login                 # 首次使用
uv run python train.py --config configs/v1.yaml --save-state-every 5 --swanlab-mode offline

# 5. 四组评测（输出到 outputs/eval/）
uv run python eval.py --config configs/v1.yaml --mode text-only --run-name base-text-only --output-dir outputs/eval
uv run python eval.py --config configs/v1.yaml --mode tool-use  --run-name base-tool-use  --output-dir outputs/eval
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "trio://run_9ckjcgbsthfw/sampler_weights/v1-step10" --run-name molopt-rl-step10 --output-dir outputs/eval
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "trio://run_9ckjcgbsthfw/sampler_weights/v1" --run-name molopt-rl-ppo --output-dir outputs/eval

# 6. 重生成教程图表（基于本次实测数据，写入 docs/images/）
uv run python scripts/generate_tutorial_figures.py
```

训练配置（`configs/v1.yaml`）：`loss_fn=ppo`，Clip-Higher `0.8 / 1.28`，恒定 LR `3e-5`，`max_tokens_per_turn=768`，`max_trajectory_tokens=6144`，`save_every=10`，`vis_every=5`。20 步实际耗时 **6383.3 s（约 106 分钟）**（当晚 PyTRIO 服务较拥堵，单步 130–660 s）。

训练权重：

- Step 10 sampler：`trio://run_9ckjcgbsthfw/sampler_weights/v1-step10`
- Step 20 sampler：`trio://run_9ckjcgbsthfw/sampler_weights/v1`
- 可恢复训练状态：`trio://run_9ckjcgbsthfw/weights/v1-state-step{5,10,15,20}`

## 复现产物

| 路径 | 内容 |
|-|-|
| `REPRODUCTION.md` | 完整复现记录：环境、命令、指标、与教程对比、本地改动 |
| `data/v1/` | 本次复现用 ZINC-250k 切分（`train=200 / dev=30 / test=40`）与 `dataset_stats.json` |
| `outputs/v1/` | 20 步训练指标 `train_metrics.jsonl`、检查点清单 `checkpoints.json`、训练期分子进化图 `visuals/` |
| `outputs/eval/` | 四组 40 题评测的 `summary.json`、`trajectories.jsonl` 与可视化（`base-text-only` / `base-tool-use` / `molopt-rl-step10` / `molopt-rl-ppo`） |
| `outputs/eval_cross/` | Step 20 模型在上游自带测试集上的交叉评测结果 |
| `outputs/demo/` | 离线 2D/3D 可视化演示产物 |
| `outputs/train_v1.log`、`outputs/eval_all.log`、`outputs/eval_cross.log` | 训练与评测原始日志 |
| `docs/images/` | 基于本次实测数据重新生成的榜单、训练曲线、帕累托迁移图等 |

## 相对上游代码的本地改动

1. **`train.py`**：新增 `_save_weights_with_retry()`。每步同步临时 LoRA 权重到 sampler 时，偶发 `checkpoint_not_found (404)`；首次训练因此在 Step 7 中断并丢失 7 步进度，加入线性退避重试（最多 6 次）后完整跑完 20 步。
2. **`scripts/generate_tutorial_figures.py`**：
   - 字体候选加入 Windows `msyh.ttc / msyhbd.ttc / simhei.ttf`，修复中文渲染；
   - `_load_eval_runs()` 优先读取 `data/v1/test.jsonl`，与本次评测口径一致；
   - `generate_before_after_same_molecules()` 在硬编码测试分子 ID 不存在时，自动挑选「Base 失败、RL 成功」的 3 个分子生成对照图。
3. **运行参数**：`--save-state-every 5` 增加中间断点；`--swanlab-mode offline`（未登录 SwanLab，本地记录在 `swanlog/`，未入库）。

## 说明

- 数据源：`prepare_data.py --source auto` 优先走 ModelScope `testUser/zinc250k`，重新生成的 `data/v1/` 与仓库自带的 `data/{train,dev,test}.jsonl` 不是同一批分子；四组主评测统一使用 `data/v1/test.jsonl`，仓库自带测试集仅用于上述交叉评测。
- 仓库仅复现 v1 最小闭环；上游的 v2–v5 实验配置与报告未在本次复现范围内，相关文件保留以便代码与单测完整运行。
