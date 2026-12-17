# JC4001 Distributed Systems

**Distributed Systems: Centralized and Federated Learning**（V2.6）

项目在单机上以集中式学习为基线，后续将研究客户端数量和数据分布对联邦学习的影响。当前版本支持环境检查、集中式训练、IID 与 Shard-based Non-IID 数据划分、收敛分析、Client / Server 单轮框架检查、FedAvg 多轮联邦训练，以及 V2.6 自动化实验矩阵与对比分析；V2.1 集中式基线已冻结。

## 安装

在项目目录打开 PowerShell。指引推荐 Python 3.11，本地验证使用 Python 3.13.7。已有 `.venv` 时可直接使用现有解释器。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

该命令安装 CPU 版 PyTorch。使用 CUDA 时可按 PyTorch 官方安装说明选择对应构建。PyCharm 中选择 `.venv\Scripts\python.exe` 作为项目解释器，然后运行 `main.py`。

## 运行和测试

```powershell
.\.venv\Scripts\python.exe main.py --mode check
.\.venv\Scripts\python.exe main.py --device cpu --no-download
.\.venv\Scripts\python.exe -m pytest -v
```

`main.py` 默认执行 `check`。首次运行时会在 `data/MNIST/` 缓存数据，后续可用 `--no-download` 离线检查。可用 `--seed`、`--device`、`--batch-size`、`--data-dir` 和 `--results-dir` 覆盖本次检查的配置。相对数据和结果路径以项目目录为基准。

默认使用 54,000 张训练图、6,000 张验证图和 10,000 张官方测试图。检查会输出实际运行结果，并用临时检查点验证参数回读。首次下载完成后，pytest 会同时验证真实 MNIST。

## 集中式训练

完成首次数据下载后，在项目根目录运行。第一条命令执行单轮 Smoke Test，第二条命令运行正式基线。

```powershell
.\.venv\Scripts\python.exe main.py --mode centralized --epochs 1 --device auto --no-download
.\.venv\Scripts\python.exe main.py --mode centralized --epochs 30 --device auto --seed 42 --no-download
```

在 PyCharm 的 Run/Debug Configurations 中，将脚本设为根目录的 `main.py`，工作目录设为项目根目录，解释器选项目虚拟环境。参数栏填写 `--mode centralized --epochs 30 --device auto --seed 42 --no-download`。参数留空时执行基础检查。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--epochs` | 30 | 完成全部轮次，设为 1 时仅作快速验证，跳过测试集评估 |
| `--device` | auto | 优先使用 CUDA，否则使用 CPU。可指定 cpu 或 cuda，强制使用不可用的 CUDA 时会报错 |
| `--seed` | 42 | 控制模型初始化、训练验证拆分和训练集打乱顺序 |
| `--batch-size` | 64 | 每批样本数，末批按实际数量计入 |
| `--learning-rate` | 0.01 | SGD 固定学习率 |

使用交叉熵损失。训练准确率累计每批更新前的预测，验证准确率使用当轮结束的模型。损失按样本数加权，准确率存为 0–1 的比例。首次达到 95% 验证准确率的轮次记入摘要，未达到时为 `null`。正式运行在最后一轮后用最终模型评估一次独立测试集。

每次运行在 `results/centralized/run_<时间>_seed<种子>_<随机后缀>/` 独立保存。每轮写入 `history.csv`。完成后读取 CSV 绘制 `accuracy.png` 与 `loss.png`，保存最终权重 `model.pt` 和实验摘要 `summary.json`。摘要中的模型路径相对于该次运行目录。总训练时间含逐轮验证，单独排除最终测试、模型回读及绘图用时。

## 基线冻结与收敛分析

V2.1 集中式基线已冻结：Commit、模型与训练配置、数据集划分、正式实验结果以及关键文件的 SHA-256 都记录在 [report/BASELINE_FREEZE.md](report/BASELINE_FREEZE.md)。冻结后不再重训基线，正式实验产物也不改写；公共模块只做兼容性修改，并在冻结记录中登记。

收敛分析读取实验目录中的 `history.csv` 与 `summary.json`，结果写到独立目录：

```powershell
.\.venv\Scripts\python.exe -m experiments.convergence --run-dir results/centralized/run_20261213_220357_seed42_2zz_9_ye --output-dir results/analysis/centralized_baseline
```

`experiments/convergence.py` 计算首次达到 95% 验证准确率的轮次与耗时、趋近收敛（本轮最高验证准确率的 99%，连续 3 轮确认）、平台期（5 轮窗口，验证准确率极差不超过 0.002、验证损失相对极差不超过 0.02）、最佳验证准确率与最佳验证损失，以及过拟合迹象；输出 `convergence_summary.json`、`convergence_accuracy.png` 与 `convergence_loss.png`。模块不依赖模型或训练代码，联邦实验只需把历史列名换成通信轮次并设置 `step_label="Round"` 即可复用同一判据。本次基线分析中，第 7 轮达到 95%，第 14–16 轮确认趋近收敛，平台期未获确认，未检测到过拟合。

## 数据划分

V2.3 复用 V2.1 的训练集拆分，在 54,000 张训练图上做客户端划分；划分只生成索引，不复制 MNIST 图片，也不执行任何模型训练。

```powershell
.\.venv\Scripts\python.exe main.py --mode partition --partition-type iid --num-clients 5 --seed 42 --no-download
.\.venv\Scripts\python.exe main.py --mode partition --partition-type non-iid --num-clients 10 --shards-per-client 2 --seed 42 --no-download
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--num-clients` | 10 | 客户端数量，不能超过训练样本数 |
| `--partition-type` | iid | `iid` 随机均匀划分；`non-iid` 为 Shard-based 划分 |
| `--shards-per-client` | 2 | 每个客户端分到的分片数；客户端数 × 分片数不能超过样本数 |
| `--seed` | 42 | 数据划分与训练拆分共用，相同种子得到相同划分 |

IID 打乱全部训练索引后按客户端数平均分配，余数依次多分一个样本。Non-IID 先按标签排序，切成 `客户端数 × 每客户端分片数` 个分片，再用种子打乱分片顺序分给各客户端；分片边界可能跨越不同数字，因此客户端实际拥有的类别数不一定等于分片数。每次运行写入 `results/federated/partitions/run_<时间>_<类型>_clients<数量>_seed<种子>_<后缀>/`：

| 文件 | 内容 |
| --- | --- |
| `partition_summary.json` | 划分配置、样本完整性统计、总体与汇总类别分布、平均 TVD、校验结果 |
| `client_distribution.csv` | 每个客户端的样本数、类别数、0–9 计数、主导类别及其比例、TVD |
| `client_indices.json` | 各客户端的训练子集局部索引，附训练子集索引序列的 SHA-256 |
| `label_distribution.png` | 客户端类别堆叠柱状图，颜色按类别固定 |
| `label_heatmap.png` | 客户端 × 类别的比例热力图，统一 0–1 色阶 |

`label_distribution.png` 的第 k 个柱子对应客户端 k，柱子总高度就是该客户端样本数；`label_heatmap.png` 每一行是一个客户端，格子越深表示该数字占比越高。`mean_total_variation_distance` 是各客户端标签分布与总体分布的平均总变差距离，IID 应接近 0，Non-IID 会明显偏高。重新加载 `client_indices.json` 前应核对其中记录的配置与校验值，避免把索引套用到别的数据集或划分配置上。六组真实 MNIST 划分的结果见 [report/DEVELOPMENT_LOG.md](report/DEVELOPMENT_LOG.md)。

## 联邦学习训练框架（V2.4）

Client 与 Server 已经能完成一轮独立本地训练，但还没有参数聚合。`--mode federated-check` 只验证框架是否串通，不代表联邦学习模型的效果。

| 角色 | 职责 |
| --- | --- |
| `Client` | 持有 Client ID、本地 `Subset` 和独立 `MNISTMLP`；接收全局参数后重新创建 SGD 优化器与本地 DataLoader，执行 `local_epochs` 轮本地训练，返回参数副本与样本数 |
| `Server` | 用 `config.seed` 重新初始化全局模型；导出独立参数快照；登记本轮客户端与预期样本数；校验并保存客户端结果；用 `evaluate` 评估全局模型；提供 `load_global_parameters` 供后续 FedAvg 安装新参数 |

参数通过 `state_dict` 在内存中传递：`Server.get_global_parameters()` 返回 CPU 上的独立副本，同一轮的所有客户端使用同一份快照；客户端加载前核对参数名称、形状、dtype 与数值，加载后重新校验；返回的 `model_state` 脱离计算图、不含梯度和优化器状态，客户端继续训练不会改写它。全局模型不使用集中式训练好的 `model.pt`，而是按相同结构和 `seed` 重新初始化，与集中式基线的初始权重一致。

本地训练复用 `src/trainer.py` 的 `train_one_epoch` 与 `src/dataset.py` 的 `create_dataloader`，默认 1 个本地 epoch、batch 64、SGD 学习率 0.01、CrossEntropyLoss、DataLoader 打乱。每个客户端每一轮的 DataLoader 种子由 SHA-256 从 `seed:client_id:round_id` 派生，不依赖 Python `hash()`，也不改动全局随机状态。结果中的 `num_samples` 是客户端持有的样本数，后续 FedAvg 用它加权；`processed_samples = num_samples × local_epochs` 只用于统计本轮计算量。

```powershell
.\.venv\Scripts\python.exe main.py --mode federated-check --partition-type iid --num-clients 10 --local-epochs 1 --device cpu --no-download
.\.venv\Scripts\python.exe main.py --mode federated-check --partition-type non-iid --num-clients 10 --local-epochs 1 --device cpu --no-download
```

`--local-epochs` 默认为 1，其余参数与 `partition` 模式共用。每次检查在 `results/federated/framework_checks/run_<时间>_<类型>_clients<数量>_seed<种子>_<后缀>/` 保存 `client_training.csv`（每个客户端一行本地指标与参数是否变化）和 `framework_summary.json`（客户端数量、样本数、全局参数是否不变、结果是否全部通过校验）。检查不执行 FedAvg，不保存客户端权重，也不会把本地训练准确率当作联邦学习结果。下一阶段的 FedAvg 从 `Server.get_round_results()` 取结果，以 `num_samples` 为权重对 `model_state` 加权求和，再交给 `Server.load_global_parameters()`。

## 完整联邦学习训练（V2.5）

`--mode federated` 执行完整的多轮联邦学习：每轮 Server 导出同一份全局参数快照，全部客户端顺序执行本地训练（逻辑上同步），Server 收齐并校验全部结果后执行 FedAvg，再评估聚合后的全局模型。任一客户端失败会终止本轮、保留已完成轮次的记录，并把摘要标记为 failed。

### 运行机制

| 阶段 | 说明 |
| --- | --- |
| 全局初始化 | `Server` 按相同结构和种子重新初始化 `MNISTMLP`，与集中式基线初始权重一致，不使用训练好的 `model.pt` |
| 参数分发 | `Server.get_global_parameters()` 返回 CPU 独立副本，本轮所有客户端共用同一份 |
| 本地训练 | `Client.train_local(global_state, round_id)` 重新加载全局参数、重建 SGD 优化器与 DataLoader，执行 `local_epochs` 轮 |
| 结果收集 | `Server.receive_client_result()` 校验客户端、轮次、样本数、本地轮数、逐轮指标、参数结构与起始参数摘要，状态由 COLLECTING 变为 READY |
| FedAvg | `Server.aggregate_round()` 调用 `aggregation.fedavg()`，按 `num_samples` 加权后加载新参数，状态变为 AGGREGATED |
| 全局评估 | 每轮结束后用统一验证集评估聚合后的全局模型；正式实验全部轮次结束后再评估一次独立测试集 |

轮次状态为 `IDLE → COLLECTING → READY → AGGREGATED`：未聚合时不能开新轮、不能替换全局参数，同一轮只能聚合一次，失败时可用 `abort_round` 显式终止。

### FedAvg 与指标口径

FedAvg 对每个参数执行 `Σ (n_k / Σn) · w_k`，`n_k = ClientResult.num_samples`；`processed_samples = num_samples × local_epochs` 只统计训练量，不参与聚合。每轮的 `train_accuracy` 与 `train_loss` 按各客户端 `processed_samples` 加权，`validation_accuracy` 与 `validation_loss` 来自聚合后的全局模型，二者不是同一模型状态的指标。

`local_epochs` 是客户端收到一次全局参数后的本地训练轮数，`communication_rounds` 是全局模型的聚合次数。默认 10 客户端、5,400 张/客户端、批大小 64、1 个本地 epoch：每客户端 85 次 SGD 更新，每轮 850 次，30 轮共 25,500 次，累计处理 1,620,000 个样本。

### 命令

```powershell
# 正式实验（30 轮）
.\.venv\Scripts\python.exe main.py --mode federated --partition-type iid --num-clients 10 --local-epochs 1 --communication-rounds 30 --device cpu --seed 42 --no-download
.\.venv\Scripts\python.exe main.py --mode federated --partition-type non-iid --num-clients 10 --shards-per-client 2 --local-epochs 1 --communication-rounds 30 --device cpu --seed 42 --no-download

# 快速验证（3 轮，不评估测试集）
.\.venv\Scripts\python.exe main.py --mode federated --partition-type iid --num-clients 10 --local-epochs 1 --communication-rounds 3 --device cpu --seed 42 --smoke-test --no-download
```

`--communication-rounds` 映射到 `Config.communication_rounds`；`--smoke-test` 只控制是否评估独立测试集以及摘要中的实验类型，不根据轮数推断。当前版本只支持 `client_fraction = 1.0`，其他取值会明确报错。

### 实验结果与收敛分析

每次运行写入 `results/federated/run_<时间>_<划分>_clients<数量>_seed<种子>_<后缀>/`：`history.csv`（每轮指标）、`client_history.csv`（每客户端每轮摘要）、`summary.json`、`model.pt`、`accuracy.png`、`loss.png`，以及 `analysis/` 下的收敛摘要与两张收敛图。收敛分析直接复用 `experiments/convergence.py`，以 `round` / `round_time_seconds` 读取历史并设置 `step_label="Round"`；平台期与趋近收敛阈值与集中式相同，但本地训练指标来自多个本地模型，不能按传统泛化差距解释。

本轮正式结果：IID-10 最终验证 92.57%、测试 93.54%，Non-IID-10 最终验证 83.12%、测试 83.92%；两组都未达到 95% 目标，平台期均未确认。详细记录见 [report/DEVELOPMENT_LOG.md](report/DEVELOPMENT_LOG.md)。

## V2.6 自动化实验与对比分析

`--mode experiment` 运行实验调度器：先核验并复用已有正式实验，再补跑缺失实验，最后生成对比表与图。固定预算 7 组（E01–E07，30 步）与延长训练 3 组（C01–C03，100 步）保持同一模型、数据、种子与预算口径。

| Group | ID | Method | Clients | Partition | Steps |
| --- | --- | --- | ---: | --- | ---: |
| Fixed | E01 | Centralized | — | — | 30 |
| Fixed | E02 | FedAvg | 5 | IID | 30 |
| Fixed | E03 | FedAvg | 10 | IID | 30 |
| Fixed | E04 | FedAvg | 20 | IID | 30 |
| Fixed | E05 | FedAvg | 10 | Non-IID | 30 |
| Fixed | E06 | FedAvg | 5 | Non-IID | 30 |
| Fixed | E07 | FedAvg | 20 | Non-IID | 30 |
| Extended | C01 | Centralized | — | — | 100 |
| Extended | C02 | FedAvg | 10 | IID | 100 |
| Extended | C03 | FedAvg | 10 | Non-IID | 100 |

```powershell
# 查看计划（只做校验，不训练）
.\\.venv\\Scripts\\python.exe main.py --mode experiment --experiment-suite all --plan-only
# 运行固定预算 / 延长训练 / 全部
.\\.venv\\Scripts\\python.exe main.py --mode experiment --experiment-suite fixed --device cpu --seed 42 --no-download
.\\.venv\\Scripts\\python.exe main.py --mode experiment --experiment-suite extended --device cpu --seed 42 --no-download
.\\.venv\\Scripts\\python.exe main.py --mode experiment --experiment-suite all --device cpu --seed 42 --no-download
# 只跑单个实验
.\\.venv\\Scripts\\python.exe main.py --mode experiment --experiment-id E02 --device cpu --seed 42 --no-download
```

调度器按明确登记的 Run ID 复用 E01、E03、E05，并校验配置（模型、优化器、学习率、种子、轮数、客户端数、划分、样本数、设备）、逐轮历史完整性、模型权重摘要与收敛分析文件；验证通过则在 manifest 中标记 `source=reused` 且不重训。不匹配配置、失败状态、Smoke Test 或缺失产物的结果不会复用。`results/comparison/experiment_registry.json` 记录已核验的 run 映射。

实验生命周期统一为 `running → completed`：训练结束后先写入 `running` 摘要，完成最终测试（Smoke Test 跳过）、模型保存与回读验证、训练图表、收敛分析、产物完整性检查后才写 `completed`。任一步异常会写 `experiment_status=failed`、`failed_stage` 与 `error`，并保留已有的历史记录。

每次调度输出到 `results/comparison/run_<timestamp>_<suffix>/`：`experiment_manifest.json`（实验索引、原始文件 SHA-256）、`fixed_budget_summary.csv`、`extended_training_summary.csv`、`convergence_comparison.csv`、`accuracy_thresholds.csv`、`training_budget_comparison.csv`、`comparison_summary.json` 和 `figures/`（11 张对比图，含客户端数量影响、IID vs Non-IID 的训练/验证曲线、固定预算最终测试准确率、按累计样本的集中式 vs 联邦收敛、延长训练、共同准确率阈值、训练成本）。

共同阈值分析记录 80/85/90/92/95/97% 验证准确率首次达到的 step、累计处理样本与耗时；`training_budget_comparison.csv` 记录第 10/20/30/50/75/100 步的验证指标与较上一阶段的边际变化。集中式的累计样本和 SGD 步数由逐 epoch 的 `train_samples` 与 batch size 推导并在 `derived_fields` 中标注；联邦为记录值。所有训练时间都是单机顺序模拟的墙钟时间，不代表分布式或并行性能。

本轮结果概览：固定预算下 E01 测试 97.80%；IID 5/10/20 客户端为 95.30% / 93.54% / 91.64%；Non-IID 5/10/20 为 84.70% / 83.92% / 86.15%。延长到 100 步后 C01 测试 97.93%、C02 96.53%（第 73 轮达到 95%）、C03 91.12%（未达到 95%，平台期 Not Sustained）。完整结果与图表在 `results/comparison/run_20261217_203512_6o2fr0tv/`。

## 目录与后续阶段

| 路径 | 用途 |
| --- | --- |
| `config.py` | 路径和实验默认参数 |
| `main.py` | 参数解析、运行模式选择和基础检查 |
| `centralized_learning/centralized.py` | 集中式训练、最终测试、权重校验与实验记录 |
| `federated_learning/partition.py` | IID / Non-IID 数据划分、完整性校验、分布统计与可视化 |
| `federated_learning/client.py` | 客户端：独立模型、全局参数加载、本地 SGD 训练与结果导出 |
| `federated_learning/server.py` | 服务端：全局模型、轮次状态、结果校验、FedAvg 聚合入口与全局评估 |
| `federated_learning/aggregation.py` | FedAvg：仅按 `num_samples` 做样本加权参数聚合 |
| `federated_learning/federated.py` | 联邦学习业务入口：多轮训练、失败处理、实验记录与框架检查 |
| `experiments/run_experiments.py` | V2.6 实验调度：实验矩阵、历史复用、状态与 manifest |
| `experiments/comparison.py` | V2.6 对比分析：统一结果、阈值/阶段统计与图表 |
| `federated_learning/` | 联邦学习流程，V2.6 在其上做多实验对比 |
| `src/dataset.py` | MNIST 预处理、拆分、统计和 DataLoader |
| `src/model.py` | 199,210 参数的 MNIST 2NN |
| `src/trainer.py` | 公共单轮训练和评估 |
| `tests/test_core.py`、`tests/test_training.py` | 基础检查、指标、训练入口和实验产物测试 |
| `tests/test_partition.py`、`tests/test_convergence.py` | 数据划分完整性与统计测试、收敛分析测试 |
| `tests/test_federated.py`、`tests/test_aggregation.py` | Client、Server 生命周期、多轮训练与 FedAvg 测试 |
| `tests/test_experiments.py` | 实验矩阵、复用校验、生命周期、对比与 CLI 测试 |
| `experiments/convergence.py` | 读取训练历史，计算目标达成、趋近收敛、平台期与过拟合指标 |
| `experiments/` | 后续统一实验脚本目录 |
| `results/centralized/`、`results/federated/` | 分别存放集中式训练结果与联邦数据划分结果 |
| `results/federated/run_*/` | 联邦训练结果：历史、摘要、模型、图表与收敛分析 |
| `results/federated/framework_checks/` | 单轮训练框架检查的 CSV 与 JSON 记录 |
| `results/comparison/run_*/` | 实验 manifest、对比表、对比图与 comparison_summary.json |
| `results/analysis/` | 收敛分析等派生结果，不写入冻结实验目录 |
| `results/comparison/` | 后续集中式与联邦对比结果 |
| `report/DEVELOPMENT_LOG.md` | 开发与验证记录 |

客户端复用 `src/` 的数据、模型与训练函数，服务端复用 `evaluate`；两者只通过 `state_dict` 参数副本与 `ClientResult` 交互，服务端不读取客户端原始图片。

| 版本 | 开发计划 | 入口 |
| --- | --- | --- |
| V2.1 | 共享训练与评估、集中式基线（已实现） | `python main.py --mode centralized` |
| V2.3 | 基线冻结、收敛分析与 IID / Non-IID 客户端数据划分（已实现） | `python main.py --mode partition` |
| V2.4 | Client 与 Server、单轮训练框架检查（已实现） | `python main.py --mode federated-check` |
| V2.5 | FedAvg 聚合、多轮通信与正式联邦训练（已实现） | `python main.py --mode federated` |
| V2.6 | 自动化实验、延长训练与性能对比（已实现） | `python main.py --mode experiment` |
| V2.7 | 图表、文档及最终验收 | 实验与报告目录 |

`federated-check` 只验证单轮框架，不等同于联邦训练；`experiment` 模式现已接入 V2.6 实验调度。V2.7 为最终验收、代码精简与报告整理阶段。
