# JC4001 Distributed Systems

**Distributed Systems: Centralized and Federated Learning**（V2.3）

项目在单机上以集中式学习为基线，后续将研究客户端数量和数据分布对联邦学习的影响。当前版本支持环境检查、完整的 MNIST 集中式训练、IID 与 Shard-based Non-IID 客户端数据划分，以及集中式训练历史的收敛分析；V2.1 集中式基线已冻结。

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

## 目录与后续阶段

| 路径 | 用途 |
| --- | --- |
| `config.py` | 路径和实验默认参数 |
| `main.py` | 参数解析、运行模式选择和基础检查 |
| `centralized_learning/centralized.py` | 集中式训练、最终测试、权重校验与实验记录 |
| `federated_learning/partition.py` | IID / Non-IID 数据划分、完整性校验、分布统计与可视化 |
| `federated_learning/` | 联邦学习流程，计划管理数据划分、客户端、服务端和 FedAvg |
| `src/dataset.py` | MNIST 预处理、拆分、统计和 DataLoader |
| `src/model.py` | 199,210 参数的 MNIST 2NN |
| `src/trainer.py` | 公共单轮训练和评估 |
| `tests/test_core.py`、`tests/test_training.py` | 基础检查、指标、训练入口和实验产物测试 |
| `tests/test_partition.py`、`tests/test_convergence.py` | 数据划分完整性与统计测试、收敛分析测试 |
| `experiments/convergence.py` | 读取训练历史，计算目标达成、趋近收敛、平台期与过拟合指标 |
| `experiments/` | 后续统一实验脚本目录 |
| `results/centralized/`、`results/federated/` | 分别存放集中式训练结果与联邦数据划分结果 |
| `results/analysis/` | 收敛分析等派生结果，不写入冻结实验目录 |
| `results/comparison/` | 后续集中式与联邦对比结果 |
| `report/DEVELOPMENT_LOG.md` | 开发与验证记录 |

后续客户端可复用 `src/` 的数据与模型定义，向 `train_one_epoch` 传入本地模型、数据加载器、优化器、损失函数和设备。全局评估复用 `evaluate`。

| 版本 | 开发计划 | 入口 |
| --- | --- | --- |
| V2.1 | 共享训练与评估、集中式基线（已实现） | `python main.py --mode centralized` |
| V2.3 | 基线冻结、收敛分析与 IID / Non-IID 客户端数据划分（已实现） | `python main.py --mode partition` |
| V2.4 | Client 与 Server | 联邦学习模块 |
| V2.5 | FedAvg 聚合与多轮通信 | `python main.py --mode federated` |
| V2.6 | 自动化实验与性能对比 | `python main.py --mode experiment` |
| V2.7 | 图表、文档及最终验收 | 实验与报告目录 |

预留的 `federated` 和 `experiment` 模式提示尚未实现并返回退出码 2。
