# V2.1 集中式学习基线冻结记录

冻结日期：2026-12-17。本记录对应 Coursework V2.3 开始前的集中式基线状态，后续联邦学习的数据预处理、模型结构、基础训练函数与评价指标都以这里列出的内容为准。

## 版本与代码

| 项目 | 内容 |
| --- | --- |
| 冻结版本 | V2.1 集中式学习基线 |
| Git 分支 | `main` |
| Git Commit | `78ab926a7f3c8ccf9f9f141fc0516a739f654e3d`（短 SHA `78ab926`） |
| Git Tag | `v2.1-centralized-baseline`（附注标签，指向上述 Commit，标签对象 `4eb2653`） |
| 正式实验 | `results/centralized/run_20261213_220357_seed42_2zz_9_ye/` |
| 冻结时工作区 | 干净，无未提交修改 |

正式实验在 2026-12-13 22:03:57 开始，292.32 秒后结束，随后于 22:12:45 以同一工作区内容提交为 `78ab926`。提交后工作区没有改动，因此该 Commit 就是产生正式实验结果的代码版本。

### 冻结范围内的文件（SHA-256）

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `config.py` | 3092 | `033a3207541c0c0f96b766f3d8d1202d7c27d37e050ba5554ebbe6656af46c55` |
| `main.py` | 5473 | `834b3c406a3ad1dc87b1d6caf5d25d5c3e81ba94b793cd2699488d0a33510ce3` |
| `src/dataset.py` | 2117 | `e37583f443526dcf6a0fc5ccd0a88a6a1782e4d9b53ee721e3fd88fd15b7b52d` |
| `src/model.py` | 448 | `ae59c41b32d99d49b056948865f3e49dbfe2efa22150ad7659a1527da845bb49` |
| `src/trainer.py` | 1868 | `d2b2e9f7eaf4f17b8ec9b635896697d09c0c36d62a9d2392850851724a0bb9b8` |
| `centralized_learning/centralized.py` | 7510 | `969035bf469e011859174ca8c4f6eeab14c72e905b6cfbe70ba72c08b789122c` |
| `federated_learning/__init__.py` | 100 | `9331c3e0ec606d3d78320511e0463a0f143b7c9e3b4de4998d61ce965fc538fb` |

## 模型结构

- 类名：`MNISTMLP`（`src/model.py`），两层隐藏层的 2NN。
- 结构：Flatten → Linear(784, 200) → ReLU → Linear(200, 200) → ReLU → Linear(200, 10)。
- 参数量：199,210。
- 优化器：SGD，固定学习率 0.01，无动量与权重衰减。
- 损失函数：CrossEntropyLoss。
- 数据预处理：ToTensor 后按均值 0.1307、标准差 0.3081 归一化（`MNIST_MEAN`、`MNIST_STD`）。

## 正式实验配置

| 参数 | 值 |
| --- | --- |
| Batch Size | 64 |
| Epochs | 30 |
| Seed | 42 |
| Validation Ratio | 0.1 |
| Target Accuracy | 0.95 |
| 计算设备 | CPU（`requested_device=auto`，`cuda_available=false`） |
| OMP / MKL 线程数 | 2 / 2 |

## 数据集划分

| Dataset | Samples |
| --- | ---: |
| Training | 54,000 |
| Validation | 6,000 |
| Test | 10,000 |

训练集与验证集由 `split_train_validation` 对官方 60,000 张训练图按种子 42 拆分产生，二者互斥且并集为完整训练集。测试集为官方 MNIST 独立测试集，只在训练结束后评估一次。

## 正式实验结果

| Metric | 实际值 |
| --- | ---: |
| Final Train Accuracy | 99.26%（0.992574074074074） |
| Final Train Loss | 0.030695（0.030694790481417267） |
| Final Validation Accuracy | 97.32%（0.9731666666666666） |
| Final Validation Loss | 0.087864（0.087864281848073） |
| Final Test Accuracy | 97.80%（0.978） |
| Final Test Loss | 0.072737（0.0727369987920858） |
| Target Reached Epoch | 7（第 7 轮验证准确率 95.02%） |
| Training Time | 292.32 s |
| Test Samples Evaluated | 10,000 |

摘要中的 `final_*` 数值与 `history.csv` 第 30 行逐项一致；`target_reached_epoch` 与 CSV 中首个达到 0.95 的轮次一致。同目录下的 `run_20261213_220332_seed42_y6ng205l` 是 1 轮快速验证（验证准确率 89.55%，未评估测试集），不作为基线结果。

## 实验产物与校验值

产物目录：`results/centralized/run_20261213_220357_seed42_2zz_9_ye/`

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `history.csv` | 3274 | `4ac49eaa62d74dc651d6059752b40c4a68ba8ec839ff124d245af51ef270f56f` |
| `summary.json` | 1010 | `87ececde048fac246fb9dc6373163b47dd256f00bb3f4b2acefabec7f5117f6e` |
| `model.pt` | 799701 | `155c8b099c8e78ec03af6811e1e67b1549720f0561989f729a4766da1f3af9fc` |
| `accuracy.png` | 58649 | `875f81c291919173d7ee4fdf66f694417618a4d56c9af221b5967d0e45f44027` |
| `loss.png` | 51643 | `f994afecc4f62b841e6c845c2df692311779a7e9b74f01f78a588f969e02940c` |

`results/` 在 `.gitignore` 中，实验产物只保存在本地。冻结后这些文件不再重新生成，也不参与后续联邦实验的写入。

## 运行环境

| 组件 | 版本 |
| --- | --- |
| Python | 3.13.7 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| NumPy | 2.5.4 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

## 后续联邦学习需要保持一致的条件

1. 训练集、验证集、测试集的样本数量与拆分方式不变：`split_train_validation(official_train, 0.1, 42)` 给出同一组 54,000 / 6,000 样本。
2. 输入归一化沿用 `src/dataset.py` 中的 ToTensor 与 (0.1307, 0.3081) 标准化，不新增数据增强。
3. 模型结构与参数量不变，仍为 199,210 参数的 `MNISTMLP`。
4. 损失函数为 CrossEntropyLoss，指标复用 `src/trainer.py` 的 `train_one_epoch` 与 `evaluate`，损失按样本数加权，准确率以 0–1 比例保存。
5. 联邦实验的全局测试评估使用同一份 10,000 张官方测试集，且只在实验结束后评估。
6. 对比时使用的种子、批量大小与学习率等公共超参数保持可追溯；联邦侧特有的配置（客户端数量、划分方式、本地轮次、通信轮次）单独记录在各自实验摘要中。

## 集中式学习收敛分析

分析由 `experiments/convergence.py` 完成，只读取本节列出的 `history.csv` 与 `summary.json`，没有向原始实验目录写入文件。结果保存在 `results/analysis/centralized_baseline/`，包含 `convergence_summary.json`、`convergence_accuracy.png` 与 `convergence_loss.png`。

| Metric | Actual Result |
| --- | --- |
| Total Epochs | 30 |
| Target Reached Epoch | 7 |
| Near-Convergence Epoch | 14（连续 3 轮，确认于第 16 轮） |
| Plateau Start Epoch | Not Confirmed |
| Plateau Confirmation Status | Not Confirmed |
| Best Validation Accuracy | 97.40%（Epoch 26） |
| Best Accuracy Epoch | 26 |
| Best Validation Loss | 0.087359（Epoch 29） |
| Best Loss Epoch | 29 |
| Final Validation Accuracy | 97.32% |
| Final Test Accuracy | 97.80% |
| Overfitting Status | 未检测到 |
| Time to Target | 69.53 s |
| Time to Near Convergence | 158.40 s |
| Total Training Time | 292.32 s |

判断口径：目标为验证准确率首次达到 0.95；趋近收敛阈值为本实验最高验证准确率的 99%（0.974 × 0.99 = 0.96426），要求连续 3 轮达到，第 14–16 轮首次满足，之后直到第 30 轮都保持在该阈值以上；平台期要求 5 轮窗口内验证准确率极差不超过 0.002 且验证损失相对极差不超过 0.02，本实验没有窗口同时满足两项，因此不认定平台期；过拟合判据要求连续 3 轮的训练指标改善伴随验证指标恶化，本实验未出现。

补充观察：

- 最佳验证准确率在第 26 轮，最佳验证损失在第 29 轮，不是同一轮，因此分开记录。冻结的最终模型仍为第 30 轮权重，未因分析而改动。
- 第 16 轮确认趋近收敛后又训练了 14 轮，验证准确率由 96.82% 升至 97.32%（+0.50 个百分点），额外耗时 133.91 s。训练损失仍在下降，验证损失到第 29 轮仍有改善，这与“未出现平台期”一致。
- 末轮泛化差距（训练准确率 − 验证准确率）为 0.0194，是全程最大值；训练损失持续下降，但验证损失没有连续 3 轮上升，按当前判据不构成过拟合。该判据只看逐轮聚合指标，对单轮波动不敏感。
- 指标来自单次种子 42 训练，验证集 6,000 张。验证准确率相邻轮次之间可波动约 0.2–0.3 个百分点，平台期判据对阈值较敏感；这些局限已写入 `convergence_summary.json` 的 `analysis_limitations`。

## 冻结后的兼容性修改

冻结后只有四处兼容性修改，均不改变基线实验条件：

| 文件 | 冻结时 SHA-256 | 当前 SHA-256 | 修改内容 |
| --- | --- | --- | --- |
| `src/dataset.py` | `e37583f443526dcf...` | `07c74daf068b5644...` | 新增公共 `get_targets()` 与 `get_original_indices()`；旧 `_targets` 保留为别名，`inspect_dataset` 输出不变 |
| `src/model.py` | `ae59c41b32d99d49...` | `e18bd993e71e4ab9...` | 新增 `state_dict_copy`、`validate_state_dict`、`state_dict_digest` 与 `PARAMETER_COUNT`；`MNISTMLP` 结构与 199,210 参数量不变 |
| `federated_learning/partition.py` | 冻结时尚未创建 | `95e318d8328ad1ed...` | V2.3 数据划分模块；V2.5 公开 `index_digest()` 并保留 `_index_digest` 别名，划分算法与输出不变 |
| `main.py` | `834b3c406a3ad1dc...` | `3238ecb9cba5d120...` | 新增 `--mode partition`、`--mode federated-check`、`--mode federated`、`--communication-rounds`、`--smoke-test`、`--experiment-suite`、`--experiment-id`、`--plan-only` 等参数与分派逻辑，标题版本号改为 v2.6；`check` 与集中式训练分支未改动 |
| `centralized_learning/centralized.py` | `969035bf469e0118...` | `f5ba2e96d308f35f...` | V2.6 增加实验生命周期字段（running/completed/failed、failed_stage）与 `analysis/` 收敛分析调用；训练循环、优化器与超参数未变 |

`config.py`、`src/trainer.py` 的 SHA-256 与冻结时一致；`src/model.py` 只新增公共函数，模型结构未变。`centralized.py` 只改变运行后的记录方式，不改变训练。2026-12-17 复核时，`results/centralized/` 下正式实验五个文件的 SHA-256 与上表一致；V2.3 数据划分、V2.4 训练框架检查、V2.5 联邦实验与 V2.6 实验都没有覆盖冻结文件。V2.5 之后联邦相关模块（client/server/aggregation/federated）与新增的 experiments 调度、对比模块属于新增能力，不计入 V2.1 基线的兼容性表。

## 版本标签

| Tag | Commit | 说明 |
| --- | --- | --- |
| `v2.1-centralized-baseline` | `78ab926` | V2.1 集中式基线冻结 |
| `v2.4-federated-framework` | `d488be0` | V2.4 Client / Server 单轮训练框架 |
| `v2.5-federated-learning` | `d86ca2b` | V2.5 FedAvg 与多轮联邦训练 |

## 本次核验

- `python main.py --mode check --device cpu --no-download` 通过（Python 3.13.7、PyTorch 2.15.0+cpu、CPU），输出参数量 199,210，检查点回读一致。
- 2026-12-17 的测试记录：V2.3 完成时 98 项通过，V2.4 完成时 137 项通过，V2.5 完成时 185 项通过，V2.6 完成时 `python -m pytest -q` 为 205 项通过（新增 `tests/test_experiments.py` 20 项），0 失败，0 跳过。冻结当天的基线为 29 项通过。
- 已重新计算上表全部 SHA-256，并核对 `summary.json`、`history.csv` 与历史开发记录中的数值。
- 2026-12-17 运行 `python -m experiments.convergence --run-dir results/centralized/run_20261213_220357_seed42_2zz_9_ye --output-dir results/analysis/centralized_baseline`，生成收敛摘要与两张图；分析前后 `history.csv` 与 `summary.json` 哈希不变。
- 冻结时 `git status --porcelain` 为空，`v2.1-centralized-baseline` 标签指向冻结 Commit；当前工作区的后续提交未移动该标签。

## 缺失或尚未验证的产物

- GPU 训练未实测，正式结果只覆盖 CPU。
- PyCharm 图形界面的 Run 操作未实测。
- 本轮不重新训练集中式模型，因此没有新的训练日志或权重；`model.pt` 仅做哈希校验，未重新评估测试准确率。
- MNIST 原始文件位于 `data/`，不纳入 Git，也未记录哈希；数据一致性依赖官方下载文件。
- `accuracy.png`、`loss.png` 只确认文件存在与哈希一致，未重新打开核对绘图数据。
- 平台期未得到确认，这是判据未满足的结果，不代表训练已经停止改善。
- 收敛分析只覆盖这一次运行与验证集指标；趋势判断不能替代多随机种子的重复实验。

## V2.6 十组正式实验冻结及 V2.7 核验

本地标签 `v2.6-experiment-baseline` 指向 `5a95acdb1452add53003440537c96a876dff4699`。V2.1、V2.4、V2.5 标签保留。正式对比目录为 `results/comparison/run_20261217_203512_6o2fr0tv`，其中的 Manifest 给出实际配置、来源目录及原始文件哈希。[SHA-256 清单](V2.6_SHA256SUMS.txt)覆盖 136 个原始运行、分析、分区及对比文件。

| ID | Run ID | Test | Samples | SGD steps | Near (confirmed) | Plateau |
| --- | --- | ---: | ---: | ---: | --- | --- |
| E01 | `run_20261213_220357_seed42_2zz_9_ye` | 97.80% | 1620000 | 25320 | 14 (16) | Not Confirmed |
| E02 | `run_20261217_193307_iid_clients5_seed42_vsnq6i4e` | 95.30% | 1620000 | 25350 | 23 (25) | Not Confirmed |
| E03 | `run_20261217_181503_iid_clients10_seed42_lkv5vfs_` | 93.54% | 1620000 | 25500 | 22 (24) | Not Confirmed |
| E04 | `run_20261217_193739_iid_clients20_seed42_jw0yl1_h` | 91.64% | 1620000 | 25800 | 23 (25) | Not Confirmed |
| E05 | `run_20261217_182001_non-iid_clients10_seed42_qxphas6n` | 83.92% | 1620000 | 25500 | 28 (30) | Not Confirmed |
| E06 | `run_20261217_194219_non-iid_clients5_seed42_kgcaj4sb` | 84.70% | 1620000 | 25350 | 27 (29) | Not Confirmed |
| E07 | `run_20261217_194658_non-iid_clients20_seed42_z3jc97yh` | 86.15% | 1620000 | 25800 | 28 (30) | Not Confirmed |
| C01 | `run_20261217_195129_seed42_x_9npakq` | 97.93% | 5400000 | 84400 | 16 (18) | Confirmed |
| C02 | `run_20261217_200602_iid_clients10_seed42_2hfv_gex` | 96.53% | 5400000 | 85000 | 73 (75) | Confirmed |
| C03 | `run_20261217_202039_non-iid_clients10_seed42_fhp9abfv` | 91.12% | 5400000 | 85000 | 83 (85) | Not Sustained |

十组运行通过原 Manifest 哈希校验、模型键名、形状、dtype、有限值和参数量检查。联邦模型摘要与权重一致，六组客户端分区索引摘要与训练记录一致。按历史判据复算收敛，核对最终指标及 SGD 步数。五张 CSV 与历史表一致，十一张对比图从原始 CSV 重绘后逐像素一致。上述测试准确率来自冻结实验摘要，本次检查没有重新评估完整测试集。

V2.7 加固实验产物复用和清单校验，单组对比只使用清单内该次完成的实验。集中式与联邦流程共用权重回读验证。原始训练和聚合参数保持冻结代码版本所用定义。
