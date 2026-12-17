"""联邦学习服务端：全局模型、轮次生命周期与聚合入口。

服务端只管理全局模型参数，不接触客户端原始训练数据，也不持有客户端优化器。
轮次状态为 IDLE -> COLLECTING -> READY -> AGGREGATED，轮次失败时可用 abort_round
回到 IDLE；FedAvg 数学计算由 aggregation.fedavg 负责。
"""

from dataclasses import replace
import math

import torch
from torch import nn

from src.model import MNISTMLP, state_dict_copy, state_dict_digest, validate_state_dict
from src.trainer import evaluate

from .aggregation import fedavg
from .client import ClientResult

DEVICES = ("cpu", "cuda")
IDLE, COLLECTING, READY, AGGREGATED = "IDLE", "COLLECTING", "READY", "AGGREGATED"


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


class Server:
    """持有全局模型，分发参数快照，收集并校验一轮结果后执行 FedAvg。"""

    def __init__(self, config, device):
        if device not in DEVICES:
            raise ValueError("device must be cpu or cuda")
        self.config = config
        self.device = device
        self.state = IDLE
        self._round_id = None
        self._last_round_id = -1
        self._expected = {}
        self._results = {}
        self._round_digest = None
        # 初始权重与集中式基线一致（相同结构与种子），但恢复调用者的全局随机状态。
        rng_state = torch.get_rng_state()
        try:
            torch.manual_seed(config.seed)
            self.model = MNISTMLP().to(device)
        finally:
            torch.set_rng_state(rng_state)

    @property
    def round_id(self):
        return self._round_id

    def get_global_parameters(self):
        """返回全局参数快照，供本轮全部客户端从同一状态开始训练。"""
        return state_dict_copy(self.model)

    def load_global_parameters(self, state_dict):
        """校验并加载新的全局参数；收集结果期间不允许替换全局模型。"""
        if self.state in (COLLECTING, READY):
            raise RuntimeError("cannot replace global parameters while a round is collecting results")
        validated = validate_state_dict(self.model, state_dict, name="global_state")
        self.model.load_state_dict(validated, strict=True)
        current = self.model.state_dict()
        if any(not torch.equal(current[name].detach().to("cpu"), validated[name]) for name in validated):
            raise RuntimeError("server model parameters do not match the provided state")

    def begin_round(self, round_id, expected_clients):
        """开始新的一轮，清空上一轮记录并登记预期客户端及其样本数。"""
        if self.state in (COLLECTING, READY):
            raise RuntimeError(f"round {self._round_id} is still open; aggregate or abort it first")
        if type(round_id) is not int or round_id < 0:
            raise ValueError("round_id must be a non-negative integer")
        if round_id <= self._last_round_id:
            raise ValueError(f"round_id {round_id} must be greater than the previous round {self._last_round_id}")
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
        self._last_round_id = round_id
        self._expected = expected
        self._results = {}
        self._round_digest = state_dict_digest(state_dict_copy(self.model))
        self.state = COLLECTING

    def abort_round(self, reason="aborted"):
        """终止未完成的轮次：保留全局参数，清空本轮已收集的结果。"""
        if self.state == IDLE:
            raise RuntimeError("no active round to abort")
        abandoned = self._round_id
        self._expected = {}
        self._results = {}
        self._round_digest = None
        self._round_id = None
        self.state = IDLE
        return {"round_id": abandoned, "reason": reason, "state": self.state}

    def receive_client_result(self, result):
        """校验并保存一份客户端结果；非法结果直接报错，返回 None 以避免暴露内部对象。"""
        if self.state == IDLE or self._round_id is None:
            raise ValueError("no active round; call begin_round first")
        if self.state == AGGREGATED:
            raise ValueError(f"round {self._round_id} is already aggregated and closed")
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

        expected_steps = math.ceil(result.num_samples / self.config.batch_size)
        epoch_metrics = result.epoch_metrics
        if not isinstance(epoch_metrics, (list, tuple)) or len(epoch_metrics) != result.local_epochs:
            raise ValueError(f"client {client_id} returned incomplete epoch metrics")
        weighted_accuracy = 0.0
        weighted_loss = 0.0
        epoch_samples = 0
        epoch_steps = 0
        for position, entry in enumerate(epoch_metrics, start=1):
            if not isinstance(entry, dict):
                raise ValueError(f"client {client_id} returned malformed epoch metrics")
            if type(entry.get("local_epoch")) is not int or entry["local_epoch"] != position:
                raise ValueError(f"client {client_id} epoch metrics must be numbered 1..{result.local_epochs}")
            samples = entry.get("processed_samples")
            if type(samples) is not int or samples != result.num_samples:
                raise ValueError(f"client {client_id} epoch {position} processed an unexpected number of samples")
            accuracy = entry.get("train_accuracy")
            loss = entry.get("train_loss")
            if not _finite_number(accuracy) or not 0 <= accuracy <= 1:
                raise ValueError(f"client {client_id} epoch {position} reported an invalid train_accuracy")
            if not _finite_number(loss) or loss < 0:
                raise ValueError(f"client {client_id} epoch {position} reported an invalid train_loss")
            steps = entry.get("optimizer_steps")
            if type(steps) is not int or steps != expected_steps:
                raise ValueError(f"client {client_id} epoch {position} reported invalid optimizer_steps")
            weighted_accuracy += accuracy * samples
            weighted_loss += loss * samples
            epoch_samples += samples
            epoch_steps += steps
        if epoch_samples != result.processed_samples:
            raise ValueError(f"client {client_id} epoch metrics do not match processed_samples")
        if type(result.optimizer_steps) is not int or result.optimizer_steps != expected_steps * result.local_epochs:
            raise ValueError(f"client {client_id} reported invalid optimizer_steps")
        if epoch_steps != result.optimizer_steps:
            raise ValueError(f"client {client_id} epoch optimizer_steps do not match the total")
        if not math.isclose(result.train_accuracy, weighted_accuracy / epoch_samples, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"client {client_id} train_accuracy does not match epoch metrics")
        if not math.isclose(result.train_loss, weighted_loss / epoch_samples, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"client {client_id} train_loss does not match epoch metrics")

        state = validate_state_dict(self.model, result.model_state, name=f"client {client_id} model_state")
        stored = replace(
            result,
            model_state=state,
            epoch_metrics=[dict(entry) for entry in epoch_metrics],
        )
        self._results[client_id] = stored
        if set(self._results) == set(self._expected):
            self.state = READY
        return None

    def get_round_results(self):
        """返回本轮已通过校验的客户端结果副本，客户端结果按客户端 ID 排序。"""
        if self.state == IDLE or self._round_id is None:
            raise ValueError("no active round; call begin_round first")
        return {
            client_id: replace(
                result,
                model_state={name: value.clone() for name, value in result.model_state.items()},
                epoch_metrics=[dict(entry) for entry in result.epoch_metrics],
            )
            for client_id, result in sorted(self._results.items())
        }

    def aggregate_round(self):
        """对本轮全部客户端结果执行样本加权 FedAvg，成功后更新全局模型。"""
        if self.state == IDLE or self._round_id is None:
            raise RuntimeError("no active round to aggregate")
        if self.state == AGGREGATED:
            raise RuntimeError(f"round {self._round_id} has already been aggregated")
        missing = sorted(set(self._expected) - set(self._results))
        if missing or set(self._results) != set(self._expected):
            raise RuntimeError(f"cannot aggregate round {self._round_id}: missing results from clients {missing}")

        previous_state = state_dict_copy(self.model)
        previous_digest = state_dict_digest(previous_state)
        results = [self._results[client_id] for client_id in sorted(self._results)]
        aggregated = fedavg(results)
        checked = validate_state_dict(self.model, aggregated, name="aggregated_state")
        try:
            self.model.load_state_dict(checked, strict=True)
            current = self.model.state_dict()
            if any(not torch.equal(current[name].detach().to("cpu"), checked[name]) for name in checked):
                raise RuntimeError("global model does not match the aggregated parameters")
        except Exception:
            self.model.load_state_dict(previous_state, strict=True)
            raise
        self.state = AGGREGATED
        total = sum(result.num_samples for result in results)
        return {
            "round_id": self._round_id,
            "participating_clients": [result.client_id for result in results],
            "total_samples": total,
            "weights": {result.client_id: result.num_samples / total for result in results},
            "previous_global_state_sha256": previous_digest,
            "final_global_state_sha256": state_dict_digest(state_dict_copy(self.model)),
            "state": self.state,
        }

    def evaluate_global(self, dataloader):
        """用公共评估函数在给定 DataLoader 上评估当前全局模型。"""
        return evaluate(self.model, dataloader, nn.CrossEntropyLoss(), self.device)
