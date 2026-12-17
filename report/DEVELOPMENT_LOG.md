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

## 2026-12-17 · V2.5 FedAvg 与多轮联邦训练

### 版本冻结与接口修复

- 冻结 V2.4：提交 `d488be0`，标签 `v2.4-federated-framework`（V2.1 标签保持不动）。开发前 137 项测试通过、`--mode check` 通过。
- R01 不完整聚合：`aggregate_round` 要求预期客户端与已收到客户端一致，缺结果时报错；训练控制器在客户端失败时终止本轮（`abort_round`）、保留已完成轮次、写入 `experiment_status=failed` 的摘要并抛出。
- R02 轮次状态：`Server` 维护 `IDLE / COLLECTING / READY / AGGREGATED`；未聚合时不能开新轮，聚合后拒绝新结果，轮次 ID 必须递增，收集期间禁止 `load_global_parameters`，`abort_round` 显式终止失败轮次。
- R03 引用隔离：`receive_client_result` 改为返回 `None`，内部保存校验后的独立副本；`get_round_results` 返回副本。
- R04 指标加权：训练控制器与框架检查的本地训练指标均按 `processed_samples` 加权。
- R05 业务封装：多轮训练与单轮框架检查从 `main.py` 迁入 `federated_learning/federated.py`，`main.py` 只解析参数和分派模式。
- R06 随机状态：`Server` 初始化时保存并恢复 torch 全局随机状态，模型仍按 `config.seed` 初始化；客户端 DataLoader 种子机制未变。
- R07 Epoch 校验：`ClientResult` 增加 `optimizer_steps`；`Server` 校验 `local_epoch` 连续唯一、每轮样本数、准确率范围、损失非负有限、步数、汇总指标与逐轮加权一致、总步数与样本/批大小一致。
- 其他：`partition.py` 公开 `index_digest`（保留 `_index_digest` 别名）；新增 `aggregation.py`、`federated.py`、`tests/test_aggregation.py`；`test_federated.py` 扩展生命周期、多轮与失败路径测试；`test_core.py` 移除已实现的「federated 未实现」用例，保留 `experiment` 返回 2 的覆盖。

### FedAvg 与多轮机制

- `fedavg` 只用 `num_samples` 加权，按 `client_id` 排序累加后返回独立 CPU 张量。人工算例：1000/3000/6000 样本、参数 0.2/0.5/0.8 → 0.65；等样本、单客户端、多参数、非法输入均有测试。
- 每轮流程：`begin_round` → 同一全局快照 → 顺序本地训练 → 收齐后 `aggregate_round`（先聚合与校验，再更新全局模型，失败保持原参数）→ 验证集评估。轮内所有客户端从同一 `W_t` 开始。
- 写入 `history.csv`（13 列）、`client_history.csv`（10 列）、`summary.json`、`model.pt`、`accuracy.png`、`loss.png` 与 `analysis/` 收敛结果；实验失败时保留历史并写 failed 摘要。

### 真实 MNIST 实验

Stage B（OMP/MKL 线程 = 2，CPU，种子 42，10 客户端，1 个本地 epoch）：

| 实验 | 划分 | 轮次 | 最终本地训练准确率 | 最终验证准确率 | 训练耗时 | 目录 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Smoke-IID | IID | 3 | 78.60% | 81.97% | 25.43 s | `run_20261217_181350_iid_clients10_seed42_702smlkj` |
| Smoke-NonIID | Non-IID | 3 | 93.52% | 58.28% | 27.71 s | `run_20261217_181423_non-iid_clients10_seed42_cajnzftv` |

Smoke Test 不评估测试集（`test_accuracy=null`）。

Stage C 正式实验：

| 实验 | 划分 | 轮次 | 最终本地训练 acc / loss | 最终验证 acc / loss | 测试 acc / loss | 95% 目标 | 训练耗时 | 聚合耗时 |
| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |
| E03 | IID-10 | 30 | 93.18% / 0.2355 | 92.57% / 0.2488 | 93.54% / 0.226770 | 未达到（null） | 280.90 s | 0.39 s |
| E05 | Non-IID-10 | 30 | 97.04% / 0.0955 | 83.12% / 0.5341 | 83.92% / 0.502101 | 未达到（null） | 277.58 s | 0.38 s |

- 目录：IID `run_20261217_181503_iid_clients10_seed42_lkv5vfs_`；Non-IID `run_20261217_182001_non-iid_clients10_seed42_qxphas6n`。
- 字段核对：两组均为 30 轮、300 条客户端记录、每轮 54,000 样本 / 850 步，总计 1,620,000 样本、25,500 步、10 个参与客户端；模型 199,210 参数；`model.pt` 回读摘要一致，验证与测试指标可复算；每组 30 轮的起始摘要各不相同，同轮内 10 个客户端起始摘要一致；初始全局摘要 `ed7e9733…` 与集中式基线一致。
- 收敛分析（复用 `experiments/convergence.py`，`step_label="Round"`）：IID 最佳验证 92.57%（第 30 轮），趋近收敛第 22 轮、确认第 24 轮，平台期 Not Confirmed；Non-IID 最佳 83.12%（第 30 轮），趋近收敛第 28 轮、确认第 30 轮，平台期 Not Confirmed；均未达到 95%。过拟合标记为 False，但本地训练指标来自多个本地模型，已写入分析的 `analysis_limitations`。

### 测试与回归

- 开发前 137 项；完成后 `python -m pytest -q` 185 项通过（core 20、training 8、partition 40、convergence 29、federated 67、aggregation 21），0 失败 0 跳过。
- `python main.py --mode check --device cpu --no-download` 通过；`federated-check` 仍可运行；集中式冻结文件哈希与 V2.3 划分结果未变。

### 问题与说明

- 开发中一个旧测试仍断言 `federated` 返回 2，跑测试时无意触发了默认参数的真实 30 轮训练（约 280 s，且未设置 OMP/MKL=2）。改为真实行为测试后删除了该测试生成的两个 run 目录，正式实验在 `OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=2` 下重新运行。
- 正式结果低于集中式：相同样本预算下，每轮只做 1 个本地 epoch、只有 30 次全局聚合，等效全局更新次数远少于集中式的 25,320 次参数更新；Non-IID 的客户端漂移进一步降低全局精度。未调整学习率、轮次或优化器，保留真实结果。
- 客户端本地准确率（Non-IID 偏高）与全局验证准确率差距明显，不能用本地指标判断联邦性能；平台期判据在 30 轮下的适用性仍需后续实验观察。
- 未验证：GPU、多随机种子、`client_fraction < 1`、随机客户端抽样、其他本地 epoch 或优化器配置。

### 下一阶段接口

- V2.6 可直接调用 `run_federated(config, smoke_test=False)` 运行 5/10/20 客户端与 IID / Non-IID 的组合，汇总各 `summary.json` 与 `analysis/convergence_summary.json`；统一比较最终验证/测试准确率、达到 95% 的最早轮次与耗时、累计处理样本与 SGD 步数（按实际记录核对）。

## 2026-12-17 · V2.6 自动化实验与对比分析

### 版本冻结与开发前检查

- V2.5 提交 `d86ca2b` 打标签 `v2.5-federated-learning`；开发前 185 项测试通过、`--mode check` 通过。E01/E03/E05 通过新的 `validate_run`（配置、逐轮历史、client_history、模型摘要、收敛分析）核验并被复用，未重复训练。
- 集中式 V2.1 基线 summary 无 `experiment_status`，作为 legacy 产物按真实字段与产物完整性接受；不得用缺失字段推断失败。

### 生命周期修复

- `run_federated` 与 `run_centralized` 训练结束后先写 `experiment_status=running`；依次执行 final_test（smoke 跳过）→ model_save（保存与回读）→ plotting → convergence_analysis → artifact_check，全部成功后才写 `completed`。
- 后处理任一步异常写 `experiment_status=failed`、`failed_stage` 与 `error`，保留历史并继续抛出；训练阶段异常记 `failed_stage=training`。
- 集中式新 run 现在也会在 `run_dir/analysis/` 生成收敛结果（复用 `experiments.convergence`）；E01 使用既有 `results/analysis/centralized_baseline/`。训练循环、模型、优化器与超参数未变。

### 新增模块与入口

- `experiments/run_experiments.py`：`ExperimentSpec`、`FIXED_EXPERIMENTS`（E01–E07）、`EXTENDED_EXPERIMENTS`（C01–C03）、明确登记的 `HISTORICAL_RUNS`（E01/E03/E05）、`validate_run`、`experiment_registry.json`、`run_experiment_suite`、`experiment_manifest.json` 与产物 SHA-256。
- `experiments/comparison.py`：统一结果结构、`accuracy_thresholds`（80/85/90/92/95/97%）、`training_stage_rows`（10/20/30/50/75/100）、`compute_differences`、五类 CSV、`comparison_summary.json` 与 11 张对比图。
- `main.py`：`--mode experiment` 接入 `--experiment-suite fixed|extended|all`、`--experiment-id`、`--plan-only`；调度参数不传入 `Config`；标题 v2.6。
- `tests/test_experiments.py` 20 项；`test_core` / `test_federated` 删除“experiment 未实现返回 2”的旧断言，改为模式可解析检查（experiment 已实现）。

### 正式实验（CPU，OMP/MKL 线程=2，种子 42）

固定预算（30 步，总处理样本 1,620,000）：

| ID | 方法 | Clients | 划分 | Test Acc | Target Step | Near Conv. | Time |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| E01 | Centralized | — | — | 97.80% | 7 | 14 | 292.32 s |
| E02 | FedAvg | 5 | IID | 95.30% | null | 23 | 267.32 s |
| E03 | FedAvg | 10 | IID | 93.54% | null | 22 | 280.90 s |
| E04 | FedAvg | 20 | IID | 91.64% | null | 23 | 276.74 s |
| E05 | FedAvg | 10 | Non-IID | 83.92% | null | 28 | 277.58 s |
| E06 | FedAvg | 5 | Non-IID | 84.70% | null | 27 | 275.80 s |
| E07 | FedAvg | 20 | Non-IID | 86.15% | null | 28 | 251.93 s |

延长训练（100 步，总处理样本 5,400,000）：

| ID | 方法 | Steps | Test Acc | Best Val Acc | Target Step | Near/Confirm | Plateau | Time |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| C01 | Centralized | 100 | 97.93% | 97.68% (81) | 7 | 16 / 18 | Confirmed（89） | 869.23 s |
| C02 | FedAvg IID-10 | 100 | 96.53% | 95.95% (100) | 73 | 73 / 75 | Confirmed（95） | 873.00 s |
| C03 | FedAvg Non-IID-10 | 100 | 91.12% | 90.55% (100) | null | 83 / 85 | Not Sustained | 850.97 s |

- 新增四个固定 run：E02 `run_20261217_193307_iid_clients5_seed42_vsnq6i4e`、E04 `run_20261217_193739_iid_clients20_seed42_jw0yl1_h`、E06 `run_20261217_194219_non-iid_clients5_seed42_kgcaj4sb`、E07 `run_20261217_194658_non-iid_clients20_seed42_z3jc97yh`；延长 run：C01 `run_20261217_195129_seed42_x_9npakq`、C02 `run_20261217_200602_iid_clients10_seed42_2hfv_gex`、C03 `run_20261217_202039_non-iid_clients10_seed42_fhp9abfv`。
- 最终对比目录 `results/comparison/run_20261217_203512_6o2fr0tv/`（all 复跑，10 个实验全部 reused）：7 个 CSV/JSON + `figures/` 11 张图 + `experiment_manifest.json`（10 条记录，含产物 SHA-256）。
- 训练工作量核对：E02/E06 25,350 步（5 客户端 × 169 步 × 30）；E03/E05 25,500；E04/E07 25,800；C02/C03 85,000；C01 84,400（844 步/epoch × 100，由 ceil(54000/64) 推导）。所有实验累计处理样本 1,620,000 / 5,400,000。
- 共同阈值（extended）：C01 80/85/90/92/95/97% 分别在第 1/1/2/3/7/20 步达到；C02 在 3/4/12/24/73 步达到 80–95%，97% 未达到；C03 在 22/36/87 步达到 80/85/90%，92% 以上未达到。完整见 `accuracy_thresholds.csv`。

### 测试与回归

- V2.6 完成后 `python -m pytest -q` 为 205 项通过（增加 `tests/test_experiments.py` 20 项；其余 185 项仍通过），0 失败 0 跳过；`--mode check` 通过。
- 冻结的集中式五个文件 SHA-256 复核未变；V2.3 划分行为与测试不变；V2.4 federated-check 与 V2.5 联邦训练接口未破坏。
- 新增对比校验：`validate_run` 拒绝 seed/配置不匹配、failed/smoke 状态、缺产物或历史不完整的结果；调度器复用前重新校验并记录 manifest。

### 问题与说明

- 开发测试时，旧测试仍断言 `--mode experiment` 返回 2；experiment 实现后该测试在 pytest 中触发了默认参数的 fixed 套件（无 OMP/MKL=2 设置），意外产生一个 completed 的 E02 结果与跑到 24/30 的 E04 部分结果。发现后终止进程，删除这两个运行目录、当时的 comparison 目录与 registry，修正测试为模式解析检查，然后在 OMP/MKL=2 下重新完整运行 E02/E04/E06/E07。正式记录均来自修正后的运行。
- E01（V2.1）summary 没有 `experiment_status` 字段，按 legacy 规则接受；新产生的集中式与联邦结果都有完整状态字段。
- C03 的平台期状态为 `Not Sustained`（候选窗口后出现进一步改善），不是 `Not Confirmed`；报告时分别如实记录。
- 主要发现：固定预算下 IID 客户端越多最终测试准确率越低（5→10→20: 95.30→93.54→91.64）；Non-IID 在 5/10/20 为 84.70/83.92/86.15（不单调），且每客户端 2 shard 时异质程度随客户端数变化，不能把差异单独归因于客户端数。延长到 100 步，IID-10 达到 95%（第 73 轮）且平台期确认，测试 96.53%，与集中式差距从 4.26 缩到 1.40 pp；Non-IID 到 91.12%，仍未达到 95%，gap 13.88→6.81 pp。以上为观察，未做多随机种子重复，客户端漂移等解释未经独立测量证实。

### 下一阶段

V2.7 进入最终验收、代码精简与报告整理；V2.6 后不再扩展功能。




## 2026-12-17 · V2.7 最终交付核验

- 开发前 `pytest -q` 为 205 项通过。CPU 离线检查与 `pip check` 均通过。最终 `pytest -v` 为 207 项通过，0 失败、0 跳过。新增测试覆盖重复实验 ID、损坏哈希、缺失客户端历史和收敛数据篡改。
- 在 V2.6 参考提交建立本地冻结标签，校验十组正式运行和六组分区，保存 136 项 SHA-256。通过原始历史重新生成的五张对比表与十一张图分别通过数据和像素比对。
- 调度器核对客户端处理量、收敛指标、模型权重和已保存的产物哈希。比较输出只使用对应清单的运行。公共权重回读合并两份重复逻辑，保留训练和聚合算法。
- 源码按物理行统计，业务 Python 文件 18 → 18，业务代码 3614 → 3656 行，测试 2563 → 2588 行，Markdown 3 → 4 份。校验新增行数超过了权重回读合并减少的行数。
- 从 Git 工作区外部交付 ZIP 解压，在重新安装依赖的 CPU 虚拟环境中通过 `pip check`、跨工作目录环境检查、10 组只读复用计划和 207 项测试。测试时复制已有 MNIST 缓存，交付包排除原始数据。
- 训练成本图原脚注与横轴标签过近。报告用副本保存在 `results/delivery/training_cost_comparison.png`，数据沿用原始记录。原图仍在冻结目录。
- 英文 README 面向首次运行者。冻结记录保存历史数据，报告资料索引提供源码、实验和参考文献依据。最终课程报告由学生独立撰写。PyCharm GUI 与 GPU 训练未实测。

