# HAMH-PPO: original and corrected recurrent implementation

[中文版](#中文版) | [English version](#english-version)

---

## 中文版

### 概述

这个仓库是 **HAMH-PPO**（Hyper-Action Multi-Head Proximal Policy Optimization）的干净代码包，只包含两个版本：

- **原版 HAMH-PPO**：`agent/hamhppo.py`。保留原始实现中的 recurrent hidden-state 行为，用于透明复现。
- **HAMHRec（修复版）**：`agent/hamhppo_rec.py`。把行为策略的 hidden state 存入 replay，并在 PPO 重算时一致地使用。actor、K 个 critic heads、hyper-action 结构、PPO 目标和训练预算均不变。

原论文为：

Kailing Zhou, Chengwei Zhang, Furui Zhan, Wanting Liu, Yihong Li:
Using a single actor to output personalized policy for different intersections. Neural Networks 201: 108909 (2026)

> Kailing Zhou, Chengwei Zhang, Furui Zhan, Wanting Liu, Yihong Li.  
> *Using a single actor to output personalized policy for different intersections.*  
> Neural Networks 201: 108909 (2026).  
> [DOI: 10.1016/j.neunet.2026.108909](https://www.sciencedirect.com/science/article/pii/S0893608026003709)

### 方法概要

HAMH-PPO 使用一个共享 actor 和一个集中式 graph-attention critic。critic 输出 K 个 value heads，actor 输出相位动作分布以及一个 hyper-action 权重向量；这些权重把 K 个 value heads 组合成 PPO/GAE 使用的标量值，使同一个共享 actor 能为不同路口提供个性化的价值估计。

原版实现有一个 recurrent-state 不一致问题：行为策略的 `get_action()` 使用携带的 GRU hidden state，而 `train()` 中 PPO 重算从零 hidden state 开始。**HAMHRec** 只修复这个问题：每个 transition 保存动作前的 `h_in` 和动作后的 `h_out`；当前 PPO log-probability、当前 actor 权重和当前 value 使用 `h_in`，下一状态 actor 和 bootstrap target 使用 `h_out`。

HAMHRec 是 **correctness baseline**，不是性能改进声明。300 episodes、3 seeds 的结果中，未修复的原版 HAMH-PPO 在五个环境上都优于 HAMHRec；这说明修复 bug 和提升性能是两个不同的问题。

### 仓库结构

| 路径 | 内容 |
|---|---|
| `agent/hamhppo.py` | 原版 HAMH-PPO；保留 hidden-state 问题 |
| `agent/hamhppo_rec.py` | HAMHRec 修复版 |
| `agent/base.py`, `rl_agent.py`, `utils.py` | agent 基类和工具 |
| `trainer/`, `task/`, `world/`, `generator/`, `dataset/`, `utils/`, `common/` | 训练循环、CityFlow 环境、观测/奖励生成器和工具 |
| `run.py` | 训练和评估入口 |
| `configs/tsc/` | 五个环境的原版与 HAMHRec 配置 |
| `configs/sim/` | CityFlow 场景配置 |
| `models/` | HAMHRec seed-1 预训练 checkpoints 和校验和 |
| `results/` | 300-episode 结果 CSV |
| `docs/` | 方法、复现和验证说明 |
| `scripts/` | 冒烟测试/评估辅助脚本和仓库检查 |

原始的 `data/` 目录约 254 GB，没有提交。完整数据布局见下面的“数据”部分。

### 安装

实验使用 Python 3.9 和 CUDA 12.1。创建环境并安装依赖：

```bash
conda create -n hamh python=3.9 -y
conda activate hamh
pip install -r requirements.txt
```

请先安装与你的 CUDA/CPU 平台匹配的 PyTorch 和 `torch-scatter`，再安装其余依赖。原始运行环境为 PyTorch 2.1.0 + CUDA 12.1、CityFlow 0.1，每个进程使用一张 GPU。

### 数据

把原始 CityFlow 数据放在：

```text
data/raw_data/
```

`configs/sim/` 中的配置引用诸如 `raw_data/3_4/roadnet_3_4.json`、`raw_data/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json` 的路径，请保持原始布局。`data/` 目录被 Git 忽略，仓库中只保留占位说明。

### 快速开始

在仓库根目录运行：

```bash
# 原版 HAMH-PPO（保留 bug），300 episodes，mydata4x4，seed 1
python run.py -a hamhppo300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMH300_mydata_s1 --seed 1 --ngpu 0 --debug False

# HAMHRec（修复版），300 episodes，mydata4x4，seed 1
python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMHREC300_mydata_s1 --seed 1 --ngpu 0 --debug False
```

五个环境的 alias：

| 环境 | 原版 HAMH | HAMHRec | `-n` network 参数 |
|---|---|---|---|
| mydata4x4 | `hamhppo300` | `hamhppo_rec300` | `cityflow_mydata4x4` |
| Jinan 3×4 | `hamhppo300_jinan` | `hamhppo_rec300_jinan` | `cityflow3x4` |
| Hangzhou 4×4 | `hamhppo300_hz` | `hamhppo_rec300_hz` | `cityflow_hamhppo_hz` |
| Manhattan 16×3 | `hamhppo300_m16` | `hamhppo_rec300_m16` | `cityflow_hamhppo_m16` |
| NewYork16 | `hamhppo300_ny16` | `hamhppo_rec300_ny16` | `cityflow_hamhppo_ny16` |

训练每 20 个 episode 和训练结束时保存 `actor`、`critic` checkpoint，写入每个 run 的 `model/` 目录（位于 `data/output_data/tsc/` 下）。

### 预训练 HAMHRec 模型

本仓库包含三个代表性网络的 seed-1、300-episode **HAMHRec** checkpoint，均使用本仓库代码训练。

| 环境 | 文件 | 训练末尾 ATT | 重新加载评估 ATT |
|---|---|---:|---:|
| mydata4x4 | `models/hamhrec/mydata4x4_seed1.pt` | 472.39 | 504.98 |
| Jinan 3×4 | `models/hamhrec/jinan3x4_seed1.pt` | 406.75 | 411.65 |
| Hangzhou 4×4 | `models/hamhrec/hangzhou4x4_seed1.pt` | 332.48 | 330.60 |

没有包含原版 HAMH-PPO 的 checkpoint：原版 trainer 的 `save_model` 调用被注释掉了，原版 300-episode 运行没有留下模型状态。原版的结果在 `results/` 中。

评估一个 HAMHRec checkpoint：

```bash
python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 \
  --prefix EVAL_HAMHREC_mydata --seed 1 --ngpu 0 --debug False \
  --eval_only --checkpoint models/hamhrec/mydata4x4_seed1.pt
```

Jinan 使用 `-a hamhppo_rec300_jinan -n cityflow3x4`；Hangzhou 使用 `-a hamhppo_rec300_hz -n cityflow_hamhppo_hz`。校验和在 `models/SHA256SUMS`。

评估采用原版 HAMH 的采样策略，不是 argmax；因此重新加载后的评估结果可能与训练末尾打印的结果略有不同。比较时请固定 seed 并说明评估协议。

### 结果

300 episodes、seeds 1–3，final average travel time（均值 ± 样本标准差，越低越好）：

| 环境 | 原版 HAMH-PPO（保留 bug） | HAMHRec |
|---|---:|---:|
| mydata4x4 | 399.40 ± 73.23 | 527.71 ± 53.45 |
| Jinan 3×4 | 407.43 ± 19.20 | 411.29 ± 34.50 |
| Hangzhou 4×4 | 326.96 ± 1.89 | 327.72 ± 2.49 |
| Manhattan 16×3 | 177.84 ± 0.70 | 178.57 ± 0.85 |
| NewYork16 | 635.90 ± 69.38 | 636.64 ± 21.35 |

这组结果中，未修改的原版 HAMH-PPO 在五个环境上都好于 HAMHRec。因此 hidden-state 修复是 **correctness** 改变，不是已证明的性能提升。HAMHRec 应作为一致的 recurrent baseline，而不是“更强算法”。

### 帮助脚本

`scripts/check_repo.py` 是只依赖标准库的语法和必要文件检查脚本。`scripts/run_examples.ps1` 和 `scripts/run_examples.sh` 是 mydata4x4、seed 1 上的便捷启动脚本，分别启动 HAMHRec 和原版 HAMH-PPO（需要先设置 `NGPU` 并恢复 `data/raw_data`）。

### 文档

- `docs/HAMH-VARIANTS.md`：原版 vs HAMHRec、bug、设计和研究问题
- `docs/REPRODUCE.md`：运行与结果复现
- `docs/VALIDATION.md`：冒烟测试记录
- `CHANGELOG.md`：维护历史
- `CITATION.cff`：机器可读引用

### 论文引用

```bibtex
@article{ZHOU2026108909,
title = {Using a single actor to output personalized policy for different intersections},
journal = {Neural Networks},
volume = {201},
pages = {108909},
year = {2026},
issn = {0893-6080},
doi = {https://doi.org/10.1016/j.neunet.2026.108909},
url = {https://www.sciencedirect.com/science/article/pii/S0893608026003709},
author = {Kailing Zhou and Chengwei Zhang and Furui Zhan and Wanting Liu and Yihong Li},
keywords = {Multi-agent reinforcement learning, Adaptive traffic signal control, Personalization policy, Execution efficiency}
}
```

---

## English version

### Overview

This is the clean code package for **HAMH-PPO** (Hyper-Action Multi-Head Proximal Policy Optimization). It contains exactly two versions:

- **Original HAMH-PPO** — `agent/hamhppo.py`. The original implementation, including its recurrent hidden-state behavior, is kept for transparent reproduction.
- **HAMHRec (corrected)** — `agent/hamhppo_rec.py`. Behavior hidden states are stored in replay and used consistently during PPO re-evaluation. The actor, K critic heads, hyper-action structure, PPO objective and training budget are otherwise the same.

The original paper is:

> Kailing Zhou, Chengwei Zhang, Furui Zhan, Wanting Liu, Yihong Li.  
> *Using a single actor to output personalized policy for different intersections.*  
> Neural Networks 201: 108909 (2026).  
> [DOI: 10.1016/j.neunet.2026.108909](https://www.sciencedirect.com/science/article/pii/S0893608026003709)

### Method summary

HAMH-PPO uses a shared actor and a centralized graph-attention critic. The critic outputs K value heads. The actor outputs a phase-action distribution and a hyper-action weight vector; the weights combine the K heads into the scalar value used by PPO/GAE. This lets one shared actor provide personalized value estimates for different intersections.

The original implementation has a recurrent-state inconsistency: behavior `get_action()` uses the carried GRU hidden state, while PPO re-evaluation in `train()` starts from a zero hidden state. **HAMHRec** fixes only this: each transition stores `h_in` (before the action) and `h_out` (after the action); current PPO log-probability and current actor/value use `h_in`, while next-state actor and bootstrap target use `h_out`.

HAMHRec is a **correctness baseline**, not a performance-improvement claim. In the 300-episode, 3-seed results here, the unmodified original HAMH-PPO is better than HAMHRec on all five environments. Correctness and performance are separate questions.

### Repository layout

| Path | Contents |
|---|---|
| `agent/hamhppo.py` | original HAMH-PPO, with the retained hidden-state issue |
| `agent/hamhppo_rec.py` | HAMHRec corrected version |
| `agent/base.py`, `rl_agent.py`, `utils.py` | agent base classes and utilities |
| `trainer/`, `task/`, `world/`, `generator/`, `dataset/`, `utils/`, `common/` | training loop, CityFlow environment, observation/reward generators and utilities |
| `run.py` | training and evaluation entry point |
| `configs/tsc/` | original and HAMHRec configs for five environments |
| `configs/sim/` | CityFlow scenario configs |
| `models/` | HAMHRec seed-1 checkpoints and checksums |
| `results/` | 300-episode result CSVs |
| `docs/` | method, reproduction and validation notes |
| `scripts/` | smoke/evaluation helpers and repository check |

The original `data/` tree is about 254 GB and is not committed. See the Data section below.

### Installation

The experiments used Python 3.9 and CUDA 12.1. Create an environment and install dependencies:

```bash
conda create -n hamh python=3.9 -y
conda activate hamh
pip install -r requirements.txt
```

Install PyTorch and a `torch-scatter` build matching your CUDA/CPU platform first, then install the remaining requirements. The original runs used PyTorch 2.1.0 + CUDA 12.1, CityFlow 0.1, and one GPU per process.

### Data

Place the raw CityFlow data at:

```text
data/raw_data/
```

Configs under `configs/sim/` refer to paths such as `raw_data/3_4/roadnet_3_4.json` and `raw_data/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json`. Keep the original layout. `data/` is ignored by Git; only a placeholder note is tracked.

### Quick start

Run from the repository root:

```bash
# Original HAMH-PPO (bug retained), 300 episodes, mydata4x4, seed 1
python run.py -a hamhppo300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMH300_mydata_s1 --seed 1 --ngpu 0 --debug False

# HAMHRec (corrected), 300 episodes, mydata4x4, seed 1
python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMHREC300_mydata_s1 --seed 1 --ngpu 0 --debug False
```

Environment aliases:

| Environment | Original HAMH | HAMHRec | `-n` network argument |
|---|---|---|---|
| mydata4x4 | `hamhppo300` | `hamhppo_rec300` | `cityflow_mydata4x4` |
| Jinan 3×4 | `hamhppo300_jinan` | `hamhppo_rec300_jinan` | `cityflow3x4` |
| Hangzhou 4×4 | `hamhppo300_hz` | `hamhppo_rec300_hz` | `cityflow_hamhppo_hz` |
| Manhattan 16×3 | `hamhppo300_m16` | `hamhppo_rec300_m16` | `cityflow_hamhppo_m16` |
| NewYork16 | `hamhppo300_ny16` | `hamhppo_rec300_ny16` | `cityflow_hamhppo_ny16` |

Training saves `actor` and `critic` checkpoints every 20 episodes and at the end, under each run's `model/` directory in `data/output_data/tsc/`.

### Pretrained HAMHRec checkpoints

Seed-1, 300-episode **HAMHRec** checkpoints are included for three representative networks. They were trained with the code in this repository.

| Environment | File | Training final ATT | Eval-only ATT |
|---|---|---:|---:|
| mydata4x4 | `models/hamhrec/mydata4x4_seed1.pt` | 472.39 | 504.98 |
| Jinan 3×4 | `models/hamhrec/jinan3x4_seed1.pt` | 406.75 | 411.65 |
| Hangzhou 4×4 | `models/hamhrec/hangzhou4x4_seed1.pt` | 332.48 | 330.60 |

Original HAMH-PPO checkpoints are not included because the original trainer's `save_model` call is commented out and its 300-episode runs did not leave model states. Original results are in `results/`.

Evaluate a HAMHRec checkpoint:

```bash
python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 \
  --prefix EVAL_HAMHREC_mydata --seed 1 --ngpu 0 --debug False \
  --eval_only --checkpoint models/hamhrec/mydata4x4_seed1.pt
```

For Jinan use `-a hamhppo_rec300_jinan -n cityflow3x4`; for Hangzhou use `-a hamhppo_rec300_hz -n cityflow_hamhppo_hz`. Checksums are in `models/SHA256SUMS`.

Evaluation uses the original HAMH sampling policy rather than argmax, so a fresh evaluation can differ slightly from the training-time final value. Fix the seed and report the protocol when comparing.

### Results

300 episodes, seeds 1–3, final average travel time (mean ± sample standard deviation, lower is better):

| Environment | Original HAMH-PPO (bug retained) | HAMHRec |
|---|---:|---:|
| mydata4x4 | 399.40 ± 73.23 | 527.71 ± 53.45 |
| Jinan 3×4 | 407.43 ± 19.20 | 411.29 ± 34.50 |
| Hangzhou 4×4 | 326.96 ± 1.89 | 327.72 ± 2.49 |
| Manhattan 16×3 | 177.84 ± 0.70 | 178.57 ± 0.85 |
| NewYork16 | 635.90 ± 69.38 | 636.64 ± 21.35 |

In this run, the unmodified original HAMH-PPO is better than HAMHRec on all five environments. The hidden-state fix is therefore a **correctness** change, not a demonstrated performance improvement. HAMHRec is the consistent recurrent baseline, not a “stronger algorithm” claim.

### Helper scripts

`scripts/check_repo.py` is a stdlib-only syntax and required-file check. `scripts/run_examples.ps1` and `scripts/run_examples.sh` are convenience launchers for HAMHRec and original HAMH-PPO on mydata4x4 seed 1 (set `NGPU` and restore `data/raw_data` first).

### Documentation

- `docs/HAMH-VARIANTS.md` — original vs HAMHRec, the bug, design and research questions
- `docs/REPRODUCE.md` — training and result reproduction
- `docs/VALIDATION.md` — smoke-test record
- `CHANGELOG.md` — maintenance history
- `CITATION.cff` — machine-readable citation

### Citation

```bibtex
@article{ZHOU2026108909,
title = {Using a single actor to output personalized policy for different intersections},
journal = {Neural Networks},
volume = {201},
pages = {108909},
year = {2026},
issn = {0893-6080},
doi = {https://doi.org/10.1016/j.neunet.2026.108909},
url = {https://www.sciencedirect.com/science/article/pii/S0893608026003709},
author = {Kailing Zhou and Chengwei Zhang and Furui Zhan and Wanting Liu and Yihong Li},
keywords = {Multi-agent reinforcement learning, Adaptive traffic signal control, Personalization policy, Execution efficiency}
}
```
