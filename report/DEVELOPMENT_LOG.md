# 开发记录

## 2026-11-27 · Step 1 V1

- 初始化 Windows 本地 Git 和独立虚拟环境。使用 Python 3.13.7、PyTorch 2.15.0+cpu 和 Torchvision 0.29.2+cpu。
- 下载并读取官方 MNIST，验证默认数据划分、199,210 参数的 MLP、真实批次前向传播和权重回读，19 项测试通过。
- 首轮子进程测试遇到 Windows 沙箱临时路径过长，改用项目下的短路径后通过。历史检查结果存于 `results/development/`。

## 2026-11-27 · Step 1 V2

### 目标与变更

- 将配置、数据及模型扁平化至 `config.py`、`src/dataset.py` 和 `src/model.py`。 `main.py` 的默认入口完成整套 Step 1 验证，测试合并到 `tests/test_core.py`。
- 移除 YAML、Pandas 依赖声明，以及旧配置、占位模块和重复文档。复用现有 `.venv`，将 MNIST 缓存迁到 `data/MNIST/`。
- 用真实 MNIST 批次执行 MLP 前向传播和交叉熵，回读模型参数后删除本次检查的临时文件。

### 验证

- PowerShell 从父目录直接启动 `main.py` 成功。默认检查读取了 54,000 张训练图、6,000 张验证图和 10,000 张测试图，输出形状为 `[64, 10]`，交叉熵为有限值，回读参数与原参数逐项一致。
- `--device cpu --no-download --batch-size 16 --seed 7` 通过离线检查，输出形状为 `[16, 10]`。
- `pip check` 通过，五项声明依赖均可导入。`pytest -v` 通过全部 22 项测试，包含真实 MNIST 数据测试。
- 实际验证使用 Python 3.13.7 和 PyTorch 2.15.0+cpu。PyCharm 图形界面的 Run 操作待验证。

### 下一阶段

实现共享训练与评估函数，以及集中式学习基线。

## 2026-12-13 · V2.1 仓库更名与业务模块划分

- 将本地和 GitHub 仓库更名为 `JC4001-Distributed-Systems`，更新 `origin`。远端 HEAD 与本地 HEAD 均为 `1dfd667`。
- 新增 `centralized_learning/` 和 `federated_learning/` 包。两条流程共享 `src/dataset.py` 与 `src/model.py`。更新 `main.py` 的项目标题及结果目录，并在 README 记录 V2.2 至 V2.7 开发路线。
- 更名后虚拟环境启动器仍引用旧目录。重新生成激活脚本和受影响的命令启动器后，`pip check` 通过。
- 两个业务包均可独立导入。`python -m pytest -q` 通过原有 22 项测试。`python main.py --mode check --no-download --device cpu` 通过真实 MNIST、前向传播、交叉熵和权重回读检查。
- 原计划在 V2.2 接入集中式学习，按本轮任务调整至 V2.1。

## 2026-12-13 · V2.1 集中式学习基线

在 `config.py` 统一设备与随机种子初始化。`main.py` 接收训练参数，调用 `centralized_learning/centralized.py` 中的 `run_centralized(config)`。业务模块负责数据拆分、SGD、训练调度和产物校验。公共模块 `src/trainer.py` 的 `train_one_epoch` 与 `evaluate` 均返回 loss、accuracy 和 num_samples。后续客户端可传入独立模型和本地 DataLoader，服务端可用统一评估函数验证聚合后的模型。

### 运行与验收

- 开发前 22 项测试通过。原有集中式预留入口测试改为真实训练入口和产物检查。训练前后各运行一次 `python -m pytest -v`，均为 29 项通过，0 失败，0 跳过。CPU 离线基础检查通过。
- 单轮快速验证 `run_20261213_220332_seed42_y6ng205l` 的验证准确率为 89.55%，跳过测试集。首次绘图出现用户字体缓存写入权限警告，图表生成成功。正式运行将 Matplotlib 缓存指向临时目录。
- 正式运行 `results/centralized/run_20261213_220357_seed42_2zz_9_ye/` 使用 Python 3.13.7、PyTorch 2.15.0+cpu、CPU，进程的 OMP_NUM_THREADS 和 MKL_NUM_THREADS 均设为 2。种子 42，批次 64，SGD 学习率 0.01，交叉熵，模型参数 199,210。
- 54,000 张训练图、6,000 张验证图。第 7 轮验证准确率首次达到 95%（95.02%）。完成 30 轮训练及验证共 292.32 秒。末轮训练准确率 99.26%，损失 0.030695，验证准确率 97.32%，损失 0.087864。最终模型在 10,000 张独立测试图上准确率 97.80%，损失 0.072737。
- 已核对各轮样本数、CSV 与摘要、两图的绘图数据和权重回读结果。模型回读前后参数及固定输入输出一致。当前环境强制请求 CUDA 时按预期报错。GPU 训练和 PyCharm 图形界面尚未实测。

## 2026-12-17 · V2.1 基线冻结与收敛分析

### 基线冻结

- 正式实验为 `results/centralized/run_20261213_220357_seed42_2zz_9_ye/`，逐轮 CSV 与 `summary.json` 的末轮数值、首个达标轮次、训练耗时均核对一致；`run_20261213_220332_seed42_y6ng205l` 是 1 轮快速验证，不作为基线。
- 记录五个实验产物的 SHA-256 与冻结配置、运行环境，冻结记录写入 [BASELINE_FREEZE.md](BASELINE_FREEZE.md)。本地建立附注标签 `v2.1-centralized-baseline`，指向 `78ab926`。
- 开发前回归：`pytest` 29 项通过，`python main.py --mode check --device cpu --no-download` 通过（CPU，PyTorch 2.15.0+cpu），工作区干净。

### 收敛分析

- 新增 `experiments/convergence.py`，只读 `history.csv` 与 `summary.json`，不依赖模型、训练器、客户端、服务端或 FedAvg。输出到 `results/analysis/centralized_baseline/`。
- 30 轮数据：第 7 轮首次达到 95% 验证准确率（95.02%，累计 69.53 s）；最高验证准确率 97.40%（第 26 轮），最低验证损失 0.087359（第 29 轮）；趋近收敛阈值为最高准确率的 99%（0.96426），第 14–16 轮连续 3 轮达到并确认（第 16 轮准确率 96.82%，累计 158.40 s），之后到第 30 轮未再低于阈值。
- 平台期未确认：5 轮窗口内没有窗口同时满足准确率极差不超过 0.002 与损失相对极差不超过 0.02，后段准确率极差常在 0.002–0.003，验证损失仍在下降。未把第 30 轮强行视为收敛轮次。
- 未检测到过拟合：末轮泛化差距 0.0194 为全程最大，训练损失持续下降，但验证损失没有连续 3 轮上升。第 16 轮确认趋近收敛后继续训练 14 轮，验证准确率提高 0.50 个百分点，额外耗时 133.91 s。
- 新增 `tests/test_convergence.py` 29 项，覆盖正常收敛、持续改善且未达标、单轮偶然达标、指标波动、明显过拟合、轮数不足、候选平台期缺少后续数据、后续改善推翻候选、重复或缺失或非法记录、CSV 读取、摘要一致性、产物写入不改原文件以及真实基线分析。分析前后原始 `history.csv` 与 `summary.json` 哈希一致。

## 2026-12-17 · V2.3 IID / Non-IID 客户端数据划分

### 设计与改动

- 新增 `federated_learning/partition.py`：`partition_iid`、`partition_non_iid`、`partition_dataset`、`validate_partitions`、`summarize_partitions`、`save_partition_artifacts`、`run_partition`。返回 `{client_id: Subset}`，只在传入训练集上取索引。
- `src/dataset.py` 新增公共函数 `get_targets` 与 `get_original_indices`，支持嵌套 Subset 的标签读取与原始索引映射；旧 `_targets` 保留为别名。
- `main.py` 增加 `--mode partition`、`--num-clients`、`--partition-type`、`--shards-per-client`，标题改为 v2.3；`check` 与 `centralized` 分支未改动。`config.py` 字段与校验未变。
- Non-IID 按标签稳定排序切 shard 后按种子打乱分片；客户端类别数由实际统计得到，不硬编码。图表只用 Matplotlib `Figure` 保存，不打开交互窗口。

### 六组真实 MNIST 划分（54,000 训练图，种子 42）

| 实验 | 客户端 | 分片/客户端 | 总样本 | 重复 | 缺失 | 平均类别数 | 平均 TVD | 客户端样本数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IID-5 | 5 | — | 54,000 | 0 | 0 | 10.00 | 0.0091 | 10,800 |
| IID-10 | 10 | — | 54,000 | 0 | 0 | 10.00 | 0.0136 | 5,400 |
| IID-20 | 20 | — | 54,000 | 0 | 0 | 10.00 | 0.0224 | 2,700 |
| Non-IID-5 | 5 | 2 | 54,000 | 0 | 0 | 3.60 | 0.7578 | 10,800 |
| Non-IID-10 | 10 | 2 | 54,000 | 0 | 0 | 2.80 | 0.7621 | 5,400 |
| Non-IID-20 | 20 | 2 | 54,000 | 0 | 0 | 2.20 | 0.7942 | 2,700 |

产物目录（`results/federated/partitions/` 下）：

- IID-5：`run_20261217_173230_iid_clients5_seed42_9ukncmlg`
- IID-10：`run_20261217_173237_iid_clients10_seed42_o8om2jr1`
- IID-20：`run_20261217_173244_iid_clients20_seed42_7qbxlzsp`
- Non-IID-5：`run_20261217_173250_non-iid_clients5_seed42_z5mgl567`
- Non-IID-10：`run_20261217_173257_non-iid_clients10_seed42_gbda287k`
- Non-IID-20：`run_20261217_173303_non-iid_clients20_seed42_crrb_hiy`

每组目录含 `partition_summary.json`、`client_distribution.csv`、`client_indices.json`、`label_distribution.png`、`label_heatmap.png`。

### 完整性验证

- 六组的 `assigned_samples`、`unique_samples` 均为 54,000，`duplicate_samples`、`unassigned_samples` 均为 0；客户端数与配置一致，无空客户端；54,000 可被 5、10、20 整除，客户端样本数完全相等。
- 训练与验证比较映射后的原始索引，无交集；测试集是官方独立数据集，不按整数索引与训练集比较。六组摘要中 `validation_overlap_samples` 均为 0。
- IID 各客户端都覆盖 10 个类别，主要类别比例约 11–12.7%，平均 TVD 0.009–0.022；Non-IID 平均类别数 3.6 / 2.8 / 2.2，主要类别比例约 49–59%，平均 TVD 0.758–0.794。5 客户端时每客户端 2 个 shard 实际得到 3–5 个类别，是分片跨越数字边界的结果；20 客户端时出现单类别客户端，属于分片随机组合的正常情况。
- 相同种子重复运行得到相同索引；训练子集索引序列的 SHA-256 写入 `client_indices.json` 与摘要。客户端标签经 Subset 映射后与 `base.targets[train.indices[client.indices]]` 一致，嵌套 Subset 有单元测试覆盖。

### 测试与回归

- 开发前 29 项通过；完成后 `python -m pytest -v` 98 项全部通过（原有 29 + 数据划分 40 + 收敛分析 29），0 失败，0 跳过。
- `python main.py --mode check --device cpu --no-download` 通过，参数量 199,210。
- 冻结产物哈希复核未变；`results/` 被 `.gitignore` 忽略，未纳入版本控制。

### 问题与说明

- 首次运行六组划分实验时用 `Select-Object -First 3` 截断输出，PowerShell 提前关闭管道导致进程被终止。确认六个目录已写完但日志不完整后，删除这些目录并重新运行，当前保留的是完整日志的版本。
- 柱状图图例最初覆盖柱形顶部，调整坐标留白后重跑全部六组，划分指标不变。

## 2026-12-17 · V2.4 Client、Server 与单轮训练框架

### 设计与改动

- 新增 `federated_learning/client.py`：`Client` 持有 Client ID、本地 `Subset`、独立 `MNISTMLP` 与设备；`load_global_parameters` 校验名称、形状、dtype 与数值后加载并复核；`train_local(global_state, round_id)` 重建 SGD 优化器与 DataLoader，复用 `train_one_epoch` 训练 `local_epochs` 轮，返回 `ClientResult`（含 `num_samples`、`processed_samples`、逐轮指标与 CPU 参数副本）。`client_seed` 用 SHA-256 从 `seed:client_id:round_id` 派生 DataLoader 种子。
- 新增 `federated_learning/server.py`：`Server` 以 `config.seed` 重新初始化全局模型；`get_global_parameters` 返回独立 CPU 快照；`begin_round` / `receive_client_result` / `get_round_results` 管理并校验一轮结果（客户端与轮次、样本数、本地轮数、参数结构与非有限值、指标、起始全局参数摘要）；`evaluate_global` 复用 `evaluate`；`load_global_parameters` 只做校验与加载，不含 FedAvg。
- `src/model.py` 新增 `state_dict_copy`、`validate_state_dict`、`state_dict_digest` 与 `PARAMETER_COUNT`，供客户端与服务端共用；`MNISTMLP` 结构与参数量未变。
- `main.py` 新增 `--mode federated-check`、`--local-epochs` 与 `federated_check(config)`：串联 Server 初始化、数据划分、10 个客户端本地训练、结果收集与校验，保存 `client_training.csv` 与 `framework_summary.json`；标题改为 v2.4。`federated`、`experiment` 仍返回退出码 2。
- 汇总口径：每客户端逐轮 loss / accuracy 按实际处理样本数加权；`num_samples` 作为后续 FedAvg 权重，`processed_samples = num_samples × local_epochs`。

### 真实 MNIST 训练框架检查（CPU，种子 42，批次 64，学习率 0.01）

| 实验 | 划分 | 客户端 | 本地轮数 | 完成 | 总样本 | 处理样本 | 本地准确率均值 | 本地损失均值 | 全局参数不变 | 检查 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| F01 | IID | 10 | 1 | 10/10 | 54,000 | 54,000 | 38.83% | 2.1562 | 是 | PASS |
| F02 | Non-IID | 10 | 1 | 10/10 | 54,000 | 54,000 | 81.75% | 0.7877 | 是 | PASS |

- F01 目录为 `results/federated/framework_checks/run_20261217_175116_iid_clients10_seed42_3azf882a`，训练耗时 6.32 s；F02 目录为 `run_20261217_175128_non-iid_clients10_seed42_7qvy3kox`，耗时 6.37 s。两组初始全局参数摘要都是 `ed7e97332d137e35...`，与集中式基线在相同结构和种子下的初始化一致。
- 两组都从随机初始化的全局模型（验证准确率 11.58%）出发，只做 1 轮本地训练，未做聚合。本地准确率是客户端在自身数据上的训练集准确率，不代表联邦学习性能。Non-IID 客户端只覆盖 2–3 个数字类别，单轮本地准确率明显更高，这是局部数据偏差的结果。
- 检查确认：10 个客户端收到同一份全局参数，各自处理 5,400 张图，参数均发生变化，服务端收到 10 份通过校验的结果，全局参数与验证指标前后不变，客户端之间没有参数引用污染。

### 测试与回归

- 新增 `tests/test_federated.py` 39 项（客户端 C01–C15、服务端 S01–S15、集成 I01–I09，部分经参数化合并），覆盖空数据、参数结构 / 形状 / 非有限值 / 重复 / 轮次错位 / 样本数不一致等错误边界，以及 `federated-check` 命令行与记录文件。
- `python -m pytest -q` 137 项全部通过（原有 98 + 本轮 39），0 失败，0 跳过；`python main.py --mode check --device cpu --no-download` 通过，参数量 199,210。
- 冻结的集中式实验文件哈希复核未变；V2.3 六组划分结果与相关测试未受影响。

### 问题与说明

- 未发现新的功能性问题。`Server.__init__` 在创建全局模型前用 `config.seed` 设置 torch 随机种子，因此即使调用前其他代码消耗过随机数，初始权重仍与集中式基线一致。
- 尚未验证：GPU 训练、真实多轮联邦训练（本轮不实现）、客户端随机参与与 `client_fraction`（保留给后续阶段）。
- 写 `src/model.py` 时出现过一次 Windows 文件替换错误（ReplaceFileW EIO），文件未被改动；重试后写入成功，最终哈希与测试正常。

### 下一阶段接口

- `Server.get_round_results()` 返回 `{client_id: ClientResult}`，`model_state` 为 CPU 独立副本，`num_samples` 为聚合权重。
- FedAvg 可从 `get_round_results()` 读取全部结果，确认 `len(results) == len(expected)` 后按 `num_samples / sum(num_samples)` 对同名参数加权求和，再通过 `Server.load_global_parameters()` 安装；每轮调用 `begin_round(round_id, expected)`，客户端继续调用 `train_local(get_global_parameters(), round_id)`。多轮收敛分析可复用 `experiments/convergence.py`（`step_label="Round"`）。


