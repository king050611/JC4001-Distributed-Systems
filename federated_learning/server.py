"""联邦学习服务端：全局模型管理与单轮结果收集。

服务端只管理全局模型参数，不接触客户端原始训练数据，也不持有客户端优化器。
本轮不实现 FedAvg，load_global_parameters 仅用于校验并安装后续聚合产生的新参数。
"""

from dataclasses import replace
import math

import torch
from torch import nn

from src.model import MNISTMLP, state_dict_copy, state_dict_digest, validate_state_dict
from src.trainer import evaluate

from .client import ClientResult

DEVICES = ("cpu", "cuda")


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


class Server:
    """持有全局模型，分发参数快照，收集并验证一轮客户端结果。"""

    def __init__(self, config, device):
        if device not in DEVICES:
            raise ValueError("device must be cpu or cuda")
        self.config = config
        self.device = device
        # 与集中式基线口径一致：同一结构与同一种子重新初始化，不复用已训练权重。
        torch.manual_seed(config.seed)
        self.model = MNISTMLP().to(device)
        self._round_id = None
        self._expected = {}
        self._results = {}
        self._round_digest = None

    def get_global_parameters(self):
        """返回全局参数快照，供本轮全部客户端从同一状态开始训练。"""
        return state_dict_copy(self.model)

    def load_global_parameters(self, state_dict):
        """校验并加载新的全局参数，留给后续 FedAvg 聚合结果使用。"""
        validated = validate_state_dict(self.model, state_dict, name="global_state")
        self.model.load_state_dict(validated, strict=True)
        current = self.model.state_dict()
        if any(not torch.equal(current[name].detach().to("cpu"), validated[name]) for name in validated):
            raise RuntimeError("server model parameters do not match the provided state")

    def begin_round(self, round_id, expected_clients):
        """开始新的一轮，清空上一轮记录并登记预期客户端及其样本数。"""
        if type(round_id) is not int or round_id < 0:
            raise ValueError("round_id must be a non-negative integer")
        if not isinstance(expected_clients, dict) or not expected_clients:
            raise ValueError("expected_clients must map client IDs to expected sample counts")
        expected = {}
        for client_id, samples in expected_clients.items():
            if type(client_id) is not int or client_id < 0:
                raise ValueError("expected client IDs must be non-negative integers")
            if type(samples) is not int or samples <= 0:
                raise ValueError("expected sample counts must be positive integers")
            expected[client_id] = samples
        self._round_id = round_id
        self._expected = expected
        self._results = {}
        self._round_digest = state_dict_digest(state_dict_copy(self.model))

    def receive_client_result(self, result):
        """校验并保存一份客户端结果，非法结果直接报错而不是静默丢弃。"""
        if self._round_id is None:
            raise ValueError("no active round; call begin_round first")
        if not isinstance(result, ClientResult):
            raise ValueError("result must be a ClientResult")
        if result.round_id != self._round_id:
            raise ValueError(f"result round_id {result.round_id} does not match active round {self._round_id}")
        client_id = result.client_id
        if client_id not in self._expected:
            raise ValueError(f"client {client_id} is not expected in round {self._round_id}")
        if client_id in self._results:
            raise ValueError(f"duplicate result for client {client_id} in round {self._round_id}")
        if type(result.num_samples) is not int or result.num_samples != self._expected[client_id]:
            raise ValueError(f"client {client_id} reported {result.num_samples} samples, "
                             f"expected {self._expected[client_id]}")
        if type(result.local_epochs) is not int or result.local_epochs != self.config.local_epochs:
            raise ValueError(f"client {client_id} used {result.local_epochs} local epochs, "
                             f"expected {self.config.local_epochs}")
        if (type(result.processed_samples) is not int
                or result.processed_samples != result.num_samples * result.local_epochs):
            raise ValueError(f"client {client_id} reported inconsistent processed_samples")
        if not _finite_number(result.train_accuracy) or not 0 <= result.train_accuracy <= 1:
            raise ValueError(f"client {client_id} reported an invalid train_accuracy")
        if not _finite_number(result.train_loss) or result.train_loss < 0:
            raise ValueError(f"client {client_id} reported an invalid train_loss")
        if not _finite_number(result.training_time_seconds) or result.training_time_seconds < 0:
            raise ValueError(f"client {client_id} reported an invalid training_time_seconds")
        if result.global_state_sha256 != self._round_digest:
            raise ValueError(f"client {client_id} did not start from the current global parameters")
        epoch_metrics = result.epoch_metrics
        if not isinstance(epoch_metrics, (list, tuple)) or len(epoch_metrics) != result.local_epochs:
            raise ValueError(f"client {client_id} returned incomplete epoch metrics")
        if not all(isinstance(entry, dict) for entry in epoch_metrics):
            raise ValueError(f"client {client_id} returned malformed epoch metrics")
        if sum(entry.get("processed_samples", 0) for entry in epoch_metrics) != result.processed_samples:
            raise ValueError(f"client {client_id} epoch metrics do not match processed_samples")

        state = validate_state_dict(self.model, result.model_state, name=f"client {client_id} model_state")
        stored = replace(
            result,
            model_state=state,
            epoch_metrics=[dict(entry) for entry in epoch_metrics],
        )
        self._results[client_id] = stored
        return stored

    def get_round_results(self):
        """返回本轮已通过校验的客户端结果副本，供后续聚合模块读取。"""
        if self._round_id is None:
            raise ValueError("no active round; call begin_round first")
        return {
            client_id: replace(
                result,
                model_state={name: value.clone() for name, value in result.model_state.items()},
                epoch_metrics=[dict(entry) for entry in result.epoch_metrics],
            )
            for client_id, result in self._results.items()
        }

    def evaluate_global(self, dataloader):
        """用公共评估函数在给定 DataLoader 上评估当前全局模型。"""
        return evaluate(self.model, dataloader, nn.CrossEntropyLoss(), self.device)
