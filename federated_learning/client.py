"""联邦学习客户端：独立模型、全局参数接收与本地 SGD 训练。

客户端只处理自己持有的数据子集，不负责数据划分、全局模型更新或多轮调度。
本地训练直接复用 src/trainer.py 的 train_one_epoch 与 src/dataset.py 的 DataLoader。
"""

from dataclasses import dataclass
import hashlib
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import Dataset

from src.dataset import create_dataloader
from src.model import MNISTMLP, state_dict_copy, state_dict_digest, validate_state_dict
from src.trainer import train_one_epoch

DEVICES = ("cpu", "cuda")


def client_seed(seed, client_id, round_id):
    """由全局种子、客户端 ID 与通信轮次派生稳定的训练种子。

    使用 SHA-256 而不是 Python hash()，不受进程随机化影响；派生种子只交给本地
    DataLoader 的生成器，不修改全局随机状态，因此不会干扰其他客户端。
    """
    payload = f"{seed}:{client_id}:{round_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


@dataclass
class ClientResult:
    """一次本地训练的结果。

    num_samples 是客户端持有的独立样本数，未来 FedAvg 以它作为聚合权重；
    processed_samples 是本次实际处理的样本总量（num_samples × local_epochs）。
    train_accuracy 与 train_loss 按每轮实际处理样本数加权汇总。
    """

    client_id: int
    round_id: int
    num_samples: int
    processed_samples: int
    optimizer_steps: int
    local_epochs: int
    train_accuracy: float
    train_loss: float
    training_time_seconds: float
    model_state: dict
    epoch_metrics: list
    global_state_sha256: str


class Client:
    """持有本地数据与独立模型，接收全局参数后执行本地训练。"""

    def __init__(self, client_id, dataset, config, device):
        if type(client_id) is not int or client_id < 0:
            raise ValueError("client_id must be a non-negative integer")
        if not isinstance(dataset, Dataset) or len(dataset) == 0:
            raise ValueError("client dataset must contain at least one sample")
        if device not in DEVICES:
            raise ValueError("device must be cpu or cuda")
        self.client_id = client_id
        self.dataset = dataset
        self.num_samples = len(dataset)
        self.config = config
        self.device = device
        self.model = MNISTMLP().to(device)

    def load_global_parameters(self, state_dict):
        """核对并加载全局参数，返回实际生效的独立参数副本。

        加载前校验参数名称、形状、dtype 和数值，加载后逐项核对与给定参数一致；
        副本与原参数不共享存储，修改任一方都不会影响另一方。
        """
        validated = validate_state_dict(self.model, state_dict, name="global_state")
        self.model.load_state_dict(validated, strict=True)
        current = self.model.state_dict()
        if any(not torch.equal(current[name].detach().to("cpu"), validated[name]) for name in validated):
            raise RuntimeError("client model parameters do not match the provided global state")
        return validated

    def train_local(self, global_state, round_id):
        """从全局参数开始训练 local_epochs 轮，返回本轮训练结果。"""
        if type(round_id) is not int or round_id < 0:
            raise ValueError("round_id must be a non-negative integer")
        loaded = self.load_global_parameters(global_state)
        digest = state_dict_digest(loaded)
        seed = client_seed(self.config.seed, self.client_id, round_id)
        loader = create_dataloader(self.dataset, self.config.batch_size, shuffle=True, seed=seed)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.config.learning_rate)
        criterion = nn.CrossEntropyLoss()
        epochs = self.config.local_epochs
        steps_per_epoch = len(loader)

        epoch_metrics = []
        start = perf_counter()
        for local_epoch in range(1, epochs + 1):
            metrics = train_one_epoch(self.model, loader, optimizer, criterion, self.device)
            epoch_metrics.append({
                "local_epoch": local_epoch,
                "train_loss": metrics["loss"],
                "train_accuracy": metrics["accuracy"],
                "processed_samples": metrics["num_samples"],
                "optimizer_steps": steps_per_epoch,
            })
        elapsed = perf_counter() - start

        processed = sum(entry["processed_samples"] for entry in epoch_metrics)
        if processed != self.num_samples * epochs:
            raise RuntimeError("client processed an unexpected number of samples")
        # 各轮权重相同，按实际处理样本数加权后与逐轮均值一致。
        accuracy = sum(entry["train_accuracy"] * entry["processed_samples"]
                       for entry in epoch_metrics) / processed
        loss = sum(entry["train_loss"] * entry["processed_samples"]
                   for entry in epoch_metrics) / processed
        return ClientResult(
            client_id=self.client_id, round_id=round_id, num_samples=self.num_samples,
            processed_samples=processed, optimizer_steps=steps_per_epoch * epochs,
            local_epochs=epochs, train_accuracy=accuracy, train_loss=loss,
            training_time_seconds=elapsed, model_state=state_dict_copy(self.model),
            epoch_metrics=epoch_metrics, global_state_sha256=digest,
        )
