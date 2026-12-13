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
