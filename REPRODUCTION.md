# MolOpt-Agentic-RL v1 复现记录

- 复现日期：2026-12-18
- 项目路径：`D:\project\MolOpt-Agentic-RL`
- 依据：`docs/tutorial.md`（v1 最小闭环）+ `configs/v1.yaml`
- 平台：PyTRIO（`https://pytrio.com`），账号 `wzx`，Workspace `wzx`
- 依赖管理：`uv 0.9.18`，锁文件 `uv.lock` 锁定 `pytrio==0.2.11`（`uv run` 自动使用 Python 3.12.12 虚拟环境 `.venv`）

## 1. 环境与依赖

```bash
uv sync --extra dev    # 使用阿里云 PyPI 镜像（UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/）
uv run pytest -v       # 27 passed
uv run python demo_visualize.py   # 生成 outputs/demo/ 3 个离线可视化产物
```

- 关键依赖版本：`pytrio 0.2.11`、`rdkit 2026.9.3`、`swanlab 0.10.6`、`transformers 5.26.0`。
- 本机无 CUDA，全流程 CPU + 远端 PyTRIO 推理/训练。

## 2. 数据准备

```bash
uv run python prepare_data.py --config configs/v1.yaml
```

- 数据源：ModelScope `testUser/zinc250k`（`prepare_data.py` 的 `source: auto` 优先走 ModelScope，69.3MB，约 40MB/s）。
- 输出：`data/v1/{train,dev,test}.jsonl` = 200 / 30 / 40（随机切分，seed=42）。
- 说明：重新生成的数据集与仓库自带的 `data/*.jsonl` 不是同一批分子（行序不同）。评测统一使用 `data/v1/test.jsonl`；仓库自带的 `data/test.jsonl` 保持原样，出图脚本已改为优先读取 `data/v1/test.jsonl`。

## 3. 训练（v1：20 步 PPO）

```bash
uv run python train.py --config configs/v1.yaml --save-state-every 5 --swanlab-mode offline
```

- 实际配置：`Qwen/Qwen3.5-4B`，LoRA rank 32，`batch_size=4`、`group_size=6`、`max_tool_calls=4`、`max_trajectory_tokens=6144`，`loss_fn=ppo`，Clip-Higher `0.8 / 1.28`，LR `3e-5`。
- 结果：20 步完成，总耗时 **6383.3 s（约 106 分钟）**（服务端当日晚间较拥堵，单步 130–660 s，教程参考为 23.6 分钟）。
- 训练产物：`outputs/v1/train_metrics.jsonl`、`outputs/v1/visuals/`、`outputs/v1/checkpoints.json`。
- 权重：
  - Step 10 sampler：`trio://run_9ckjcgbsthfw/sampler_weights/v1-step10`
  - Step 20 sampler：`trio://run_9ckjcgbsthfw/sampler_weights/v1`
  - 可恢复训练状态：`trio://run_9ckjcgbsthfw/weights/v1-state-step{5,10,15,20}`

训练过程 reward 波动较大（Step 0 `-0.408` → Step 6 `+0.002` → Step 10 `+0.138` → Step 15 `+0.176` → Step 18 `+0.274` → Step 19 `-0.206`），末步不是最优步。

## 4. 评测（40 题盲测，temperature=0.2，max 4 次 RDKit 调用）

```bash
uv run python eval.py --config configs/v1.yaml --mode text-only --run-name base-text-only --output-dir outputs/eval
uv run python eval.py --config configs/v1.yaml --mode tool-use  --run-name base-tool-use  --output-dir outputs/eval
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "trio://run_9ckjcgbsthfw/sampler_weights/v1-step10" --run-name molopt-rl-step10 --output-dir outputs/eval
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "trio://run_9ckjcgbsthfw/sampler_weights/v1" --run-name molopt-rl-ppo --output-dir outputs/eval
```

| 指标 | Base Text-Only | Base + RDKit | Step 10 | Step 20 |
|-|-|-|-|-|
| 5 项全达标 (`strict_success_rate`) | 0.0% | 0.0% | 22.5% | **25.0%** (10/40) |
| 格式/合法 SMILES 产出 (`format_valid_rate`) | 0.0% | 5.0% | 37.5% | **55.0%** (22/40) |
| 平均 Reward | -0.500 | -0.443 | +0.017 | **+0.214** |
| 平均 QED（有效分子） | — | 0.872 | 0.841 | 0.803 |
| 平均 ΔQED | — | +0.362 | +0.327 | +0.291 |
| 平均 Tanimoto | — | 0.449 | 0.508 | 0.483 |
| 平均 SA Score | — | 3.06 | 2.07 | 2.31 |
| 平均工具调用次数 | 0.00 | 3.60 | 2.80 | 2.75 |
| 平均轮数 | 1.00 | 4.60 | 3.80 | 3.75 |
| 截断率 (`truncated_rate`) | 0.0% | 77.5% | 17.5% | **17.5%** |

图表复现：`uv run python scripts/generate_tutorial_figures.py` 已重新生成 `docs/images/` 下的榜单、堆叠图、训练曲线、帕累托迁移图等（基于本次实测数据）。

## 5. 与教程结果的对比

| 指标 | 教程 Step 20 | 本次 Step 20 |
|-|-|-|
| 5 项全达标 | 15.0% | **25.0%** |
| 有效修改分子 | 90.0% | 55.0% |
| 显著提 QED | 47.5% | 40.0% |
| 警示基团清除 | 55.6% | 35.0% (7/20) |
| 截断率 | 0.0% | 17.5% |
| 平均 Reward | +0.589 | +0.214 |

结论：链路完整跑通，5 项全达标率与平均 Reward 明显高于 Base（0% → 25%，-0.443 → +0.214），但末步在「稳定交付合法分子 / 不截断」上不如教程，且测试集为重新采样的 40 题、训练随机性较大（末步 Step 19 训练 reward 转负）。若要贴近教程数值，可评测训练中更好的检查点或延长训练步数。

## 6. 相对原仓库的本地改动

1. **`train.py`**：新增 `_save_weights_with_retry()`，在每步 `save_weights_and_get_sampling_client_async()` 遇到瞬时 `checkpoint_not_found (404)` 时线性退避重试（最多 6 次）。首次训练在 Step 7 因该 404 中断并丢失 7 步进度；加入重试后完整跑完 20 步（重试未实际触发，但用于兜底）。
2. **`scripts/generate_tutorial_figures.py`**：
   - 字体候选加入 Windows `msyh.ttc / msyhbd.ttc / simhei.ttf`，修复中文渲染；
   - `generate_before_after_same_molecules()` 在硬编码测试分子 ID 不存在时，自动从本次评测中挑选「Base 失败、RL 成功」的 3 个分子生成对照图；
   - `_load_eval_runs()` 优先读取 `data/v1/test.jsonl`，与本次评测口径一致。
3. **运行参数**：`--save-state-every 5`（教程配置为 0，增加中间断点）、`--swanlab-mode offline`（未登录 SwanLab，本地记录在 `swanlog/`）。

## 7. 常用复现命令速查

```bash
cd D:\project\MolOpt-Agentic-RL
uv sync --extra dev
uv run pytest -v
uv run python prepare_data.py --config configs/v1.yaml
uv run python train.py --config configs/v1.yaml --swanlab-mode offline
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "trio://run_9ckjcgbsthfw/sampler_weights/v1" --run-name molopt-rl-ppo --output-dir outputs/eval
uv run python scripts/generate_tutorial_figures.py
```
