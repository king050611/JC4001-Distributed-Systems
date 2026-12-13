# JC4001 Distributed Systems

**Distributed Systems: Centralized and Federated Learning**（V2.1）

项目在单机上以集中式学习为基线，后续将研究客户端数量和数据分布对联邦学习的影响。当前版本支持环境检查和完整的 MNIST 集中式训练。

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

## 目录与后续阶段

| 路径 | 用途 |
| --- | --- |
| `config.py` | 路径和实验默认参数 |
| `main.py` | 参数解析、运行模式选择和基础检查 |
| `centralized_learning/centralized.py` | 集中式训练、最终测试、权重校验与实验记录 |
| `federated_learning/` | 联邦学习流程，计划管理数据划分、客户端、服务端和 FedAvg |
| `src/dataset.py` | MNIST 预处理、拆分、统计和 DataLoader |
| `src/model.py` | 199,210 参数的 MNIST 2NN |
| `src/trainer.py` | 公共单轮训练和评估 |
| `tests/test_core.py`、`tests/test_training.py` | 基础检查、指标、训练入口和实验产物测试 |
| `experiments/` | 后续统一实验脚本目录 |
| `results/centralized/`、`results/federated/`、`results/comparison/` | 分别存放集中式、联邦学习和对比实验结果 |
| `report/DEVELOPMENT_LOG.md` | 开发与验证记录 |

后续客户端可复用 `src/` 的数据与模型定义，向 `train_one_epoch` 传入本地模型、数据加载器、优化器、损失函数和设备。全局评估复用 `evaluate`。

| 版本 | 开发计划 | 入口 |
| --- | --- | --- |
| V2.1 | 共享训练与评估、集中式基线（已实现） | `python main.py --mode centralized` |
| V2.3 | IID 和 Non-IID 客户端数据划分 | 联邦学习模块 |
| V2.4 | Client 与 Server | 联邦学习模块 |
| V2.5 | FedAvg 聚合与多轮通信 | `python main.py --mode federated` |
| V2.6 | 自动化实验与性能对比 | `python main.py --mode experiment` |
| V2.7 | 图表、文档及最终验收 | 实验与报告目录 |

预留的 `federated` 和 `experiment` 模式提示尚未实现并返回退出码 2。
