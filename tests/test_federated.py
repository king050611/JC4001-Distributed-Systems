import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
import re
import tempfile

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from config import Config, PROJECT_ROOT, initialize_runtime
from federated_learning.client import Client, ClientResult, client_seed
from federated_learning.partition import partition_dataset
from federated_learning.server import Server
from main import main, parse_args
from src.dataset import split_train_validation
from src.model import MNISTMLP, state_dict_copy, state_dict_digest


class SmallMNIST(Dataset):
    """小型构造数据集，标签覆盖 0-9，图像由固定种子生成。"""

    def __init__(self, samples=60):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.randn(samples, 1, 28, 28, generator=generator)
        self.targets = torch.arange(samples) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


def small_config(**overrides):
    values = {"num_clients": 2, "local_epochs": 1, "batch_size": 16, "seed": 42, "device": "cpu"}
    values.update(overrides)
    return Config(**values)


@pytest.fixture
def dataset():
    return SmallMNIST(60)


def dataloader_subset(dataset, position):
    return Subset(dataset, list(range(position * 30, (position + 1) * 30)))


def make_round(dataset, config, round_id=1, client_ids=(0, 1)):
    """让每个客户端在自己的一份数据上从同一全局模型训练，并开始一轮收集。"""
    server = Server(config, "cpu")
    state = server.get_global_parameters()
    expected, results = {}, {}
    for position, client_id in enumerate(client_ids):
        subset = Subset(dataset, list(range(position * 30, (position + 1) * 30)))
        expected[client_id] = len(subset)
        results[client_id] = Client(client_id, subset, config, "cpu").train_local(state, round_id)
    server.begin_round(round_id, expected)
    return server, results


def test_client_initialisation(dataset):
    config = small_config()
    client = Client(3, Subset(dataset, list(range(30))), config, "cpu")
    assert client.client_id == 3
    assert client.num_samples == 30
    assert len(client.dataset) == 30
    assert client.device == "cpu" and client.config is config
    assert isinstance(client.model, MNISTMLP)
    assert sum(parameter.numel() for parameter in client.model.parameters()) == 199_210
    assert not hasattr(client, "optimizer")


def test_client_rejects_empty_dataset_and_bad_arguments():
    with pytest.raises(ValueError, match="at least one"):
        Client(0, SmallMNIST(0), small_config(), "cpu")
    with pytest.raises(ValueError, match="client_id"):
        Client(-1, SmallMNIST(10), small_config(), "cpu")
    with pytest.raises(ValueError, match="client dataset"):
        Client(0, None, small_config(), "cpu")
    with pytest.raises(ValueError, match="device"):
        Client(0, SmallMNIST(10), small_config(), "tpu")


def test_clients_do_not_share_models(dataset):
    config = small_config()
    first = Client(0, dataset, config, "cpu")
    second = Client(1, dataset, config, "cpu")
    assert any(not torch.equal(a, b)
               for a, b in zip(first.model.parameters(), second.model.parameters()))
    before = state_dict_copy(second.model)
    with torch.no_grad():
        for parameter in first.model.parameters():
            parameter.add_(1.0)
    after = second.model.state_dict()
    assert all(torch.equal(before[name], after[name].cpu()) for name in before)


def test_client_loads_global_parameters_and_validates(dataset):
    config = small_config()
    server = Server(config, "cpu")
    global_state = server.get_global_parameters()
    client = Client(0, dataset, config, "cpu")
    client.load_global_parameters(global_state)
    current = client.model.state_dict()
    assert all(torch.equal(current[name].cpu(), global_state[name]) for name in global_state)

    with torch.no_grad():
        client.model.layers[1].weight.add_(1.0)
    assert torch.equal(global_state["layers.1.weight"],
                       server.get_global_parameters()["layers.1.weight"])

    missing = {name: value.clone() for name, value in global_state.items()}
    missing.pop("layers.5.bias")
    with pytest.raises(ValueError, match="keys mismatch"):
        client.load_global_parameters(missing)
    wrong_shape = {name: value.clone() for name, value in global_state.items()}
    wrong_shape["layers.1.weight"] = torch.zeros(1, 784)
    with pytest.raises(ValueError, match="shape"):
        client.load_global_parameters(wrong_shape)


def test_local_training_updates_parameters(dataset):
    config = small_config(local_epochs=1)
    server = Server(config, "cpu")
    global_state = server.get_global_parameters()
    client = Client(0, dataset, config, "cpu")
    result = client.train_local(global_state, round_id=1)
    assert isinstance(result, ClientResult)
    assert (result.client_id, result.round_id) == (0, 1)
    assert result.local_epochs == 1 and len(result.epoch_metrics) == 1
    assert any(not torch.equal(global_state[name], result.model_state[name]) for name in global_state)
    assert 0 <= result.train_accuracy <= 1 and math.isfinite(result.train_loss)
    assert result.training_time_seconds >= 0
    assert result.global_state_sha256 == state_dict_digest(global_state)


def test_local_epochs_and_processed_samples(dataset):
    config = small_config(local_epochs=3, batch_size=16)
    server = Server(config, "cpu")
    client = Client(2, dataset, config, "cpu")
    result = client.train_local(server.get_global_parameters(), round_id=1)
    assert result.local_epochs == 3
    assert [entry["local_epoch"] for entry in result.epoch_metrics] == [1, 2, 3]
    assert result.num_samples == 60 and result.processed_samples == 180
    assert all(entry["processed_samples"] == 60 for entry in result.epoch_metrics)
    # 多轮指标按实际处理样本数加权，这里每轮样本数相同，等价于逐轮均值。
    assert result.train_accuracy == pytest.approx(
        sum(entry["train_accuracy"] for entry in result.epoch_metrics) / 3)
    assert result.train_loss == pytest.approx(
        sum(entry["train_loss"] for entry in result.epoch_metrics) / 3)
    assert 0 <= result.train_accuracy <= 1 and result.train_loss >= 0


def test_exported_parameters_are_complete_detached_and_on_cpu(dataset):
    config = small_config()
    server = Server(config, "cpu")
    client = Client(0, dataset, config, "cpu")
    result = client.train_local(server.get_global_parameters(), round_id=1)
    current = client.model.state_dict()
    assert set(result.model_state) == set(current)
    assert len(result.model_state) == 6
    for name, value in result.model_state.items():
        assert value.shape == current[name].shape
        assert value.dtype == current[name].dtype
        assert value.device.type == "cpu"
        assert not value.requires_grad and value.grad is None
        assert torch.equal(value, current[name].detach().cpu())


def test_exported_parameters_are_isolated_from_later_training(dataset):
    config = small_config()
    server = Server(config, "cpu")
    state = server.get_global_parameters()
    client = Client(0, dataset, config, "cpu")
    first = client.train_local(state, 1)
    snapshot = {name: value.clone() for name, value in first.model_state.items()}
    second = client.train_local(state, 2)
    # 继续训练不会回写上一轮已导出的参数，导出副本也不与客户端模型共享存储。
    assert all(torch.equal(snapshot[name], first.model_state[name]) for name in snapshot)
    assert any(not torch.equal(snapshot[name], second.model_state[name]) for name in snapshot)
    with torch.no_grad():
        first.model_state["layers.1.weight"].add_(5.0)
    assert torch.equal(client.model.state_dict()["layers.1.weight"].detach().cpu(),
                       second.model_state["layers.1.weight"])


def test_training_is_reproducible_and_seeds_vary(dataset):
    config = small_config(seed=7, local_epochs=2)
    server = Server(config, "cpu")
    state = server.get_global_parameters()
    first = Client(0, dataset, config, "cpu").train_local(state, 1)
    second = Client(0, dataset, config, "cpu").train_local(state, 1)
    assert first.train_accuracy == second.train_accuracy
    assert first.train_loss == second.train_loss
    assert all(torch.equal(first.model_state[name], second.model_state[name]) for name in first.model_state)
    assert client_seed(7, 0, 1) == client_seed(7, 0, 1)
    assert client_seed(7, 0, 1) != client_seed(7, 1, 1)
    assert client_seed(7, 0, 1) != client_seed(7, 0, 2)
    assert client_seed(7, 0, 1) == int.from_bytes(hashlib.sha256(b"7:0:1").digest()[:4], "big")

    other_client = Client(1, dataset, config, "cpu").train_local(state, 1)
    other_round = Client(0, dataset, config, "cpu").train_local(state, 2)
    assert any(not torch.equal(first.model_state[name], other_client.model_state[name]) for name in first.model_state)
    assert any(not torch.equal(first.model_state[name], other_round.model_state[name]) for name in first.model_state)


def test_new_round_reloads_global_parameters(dataset):
    config = small_config()
    server = Server(config, "cpu")
    state = server.get_global_parameters()
    client = Client(0, dataset, config, "cpu")
    first = client.train_local(state, 1)
    assert any(not torch.equal(state[name], first.model_state[name]) for name in state)
    client.load_global_parameters(state)
    current = client.model.state_dict()
    assert all(torch.equal(current[name].cpu(), state[name]) for name in state)
    second = client.train_local(state, 2)
    assert second.global_state_sha256 == state_dict_digest(state)
    assert any(not torch.equal(state[name], second.model_state[name]) for name in state)
    assert any(not torch.equal(first.model_state[name], second.model_state[name]) for name in state)


def test_server_initialises_global_model():
    server = Server(small_config(), "cpu")
    assert isinstance(server.model, MNISTMLP)
    assert sum(parameter.numel() for parameter in server.model.parameters()) == 199_210
    state = server.get_global_parameters()
    assert len(state) == 6
    assert all(value.device.type == "cpu" for value in state.values())


def test_server_initialisation_matches_centralized_baseline(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = Config(seed=42)
    device = initialize_runtime(config)
    expected = MNISTMLP()
    server = Server(config, device)
    assert all(torch.equal(expected.state_dict()[name], value)
               for name, value in server.get_global_parameters().items())


def test_global_parameters_are_independent_snapshots():
    server = Server(small_config(), "cpu")
    snapshot = server.get_global_parameters()
    assert all(torch.equal(snapshot[name], server.model.state_dict()[name].detach().cpu())
               for name in snapshot)
    before = server.get_global_parameters()
    with torch.no_grad():
        snapshot["layers.1.weight"].add_(1.0)
    after = server.get_global_parameters()
    assert all(torch.equal(before[name], after[name]) for name in before)


def test_server_loads_validated_global_parameters():
    server = Server(small_config(), "cpu")
    state = {name: value + 0.1 for name, value in server.get_global_parameters().items()}
    server.load_global_parameters(state)
    current = server.get_global_parameters()
    assert all(torch.equal(state[name], current[name]) for name in state)
    wrong_dtype = {name: value.clone() for name, value in state.items()}
    wrong_dtype["layers.1.weight"] = torch.zeros(200, 784, dtype=torch.float64)
    with pytest.raises(ValueError, match="dtype"):
        server.load_global_parameters(wrong_dtype)


def test_server_collects_valid_results(dataset):
    config = small_config()
    server, results = make_round(dataset, config)
    stored = server.receive_client_result(results[0])
    assert stored.client_id == 0 and stored.model_state is not results[0].model_state
    server.receive_client_result(results[1])
    collected = server.get_round_results()
    assert set(collected) == {0, 1}
    assert all(isinstance(result, ClientResult) for result in collected.values())
    with torch.no_grad():
        collected[0].model_state["layers.1.weight"].add_(1.0)
    assert torch.equal(server.get_round_results()[0].model_state["layers.1.weight"],
                       results[0].model_state["layers.1.weight"])


def test_server_rejects_duplicate_results(dataset):
    config = small_config()
    server, results = make_round(dataset, config)
    server.receive_client_result(results[0])
    with pytest.raises(ValueError, match="duplicate"):
        server.receive_client_result(results[0])


def test_server_rejects_wrong_round_and_missing_round(dataset):
    config = small_config()
    server, results = make_round(dataset, config)
    with pytest.raises(ValueError, match="round_id"):
        server.receive_client_result(replace(results[0], round_id=2))
    with pytest.raises(ValueError, match="no active round"):
        Server(config, "cpu").receive_client_result(results[0])


def test_server_rejects_unexpected_client(dataset):
    config = small_config()
    server, results = make_round(dataset, config)
    with pytest.raises(ValueError, match="not expected"):
        server.receive_client_result(replace(results[0], client_id=5))


@pytest.mark.parametrize(("changes", "message"), [
    ({"num_samples": 31}, "samples, expected"),
    ({"processed_samples": 32}, "processed_samples"),
    ({"local_epochs": 2}, "local epochs"),
    ({"train_accuracy": 1.5}, "train_accuracy"),
    ({"train_loss": float("nan")}, "train_loss"),
    ({"training_time_seconds": -1.0}, "training_time_seconds"),
    ({"epoch_metrics": []}, "incomplete epoch metrics"),
])
def test_server_rejects_inconsistent_results(dataset, changes, message):
    config = small_config()
    server, results = make_round(dataset, config)
    with pytest.raises(ValueError, match=message):
        server.receive_client_result(replace(results[0], **changes))


def test_server_rejects_wrong_shapes_and_missing_parameters(dataset):
    config = small_config()
    server, results = make_round(dataset, config)
    state = {name: value.clone() for name, value in results[0].model_state.items()}
    state["layers.1.weight"] = torch.zeros(2, 784)
    with pytest.raises(ValueError, match="shape"):
        server.receive_client_result(replace(results[0], model_state=state))
    missing = {name: value.clone() for name, value in results[0].model_state.items()}
    missing.pop("layers.5.bias")
    with pytest.raises(ValueError, match="keys mismatch"):
        server.receive_client_result(replace(results[0], model_state=missing))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_server_rejects_non_finite_parameters(dataset, value):
    config = small_config()
    server, results = make_round(dataset, config)
    state = {name: tensor.clone() for name, tensor in results[0].model_state.items()}
    state["layers.3.bias"] = torch.full_like(state["layers.3.bias"], value)
    with pytest.raises(ValueError, match="NaN or Inf"):
        server.receive_client_result(replace(results[0], model_state=state))


def test_server_evaluate_global_does_not_update_parameters(dataset):
    config = small_config()
    server = Server(config, "cpu")
    before = server.get_global_parameters()
    metrics = server.evaluate_global(DataLoader(dataset, batch_size=16))
    after = server.get_global_parameters()
    assert set(metrics) == {"loss", "accuracy", "num_samples"}
    assert metrics["num_samples"] == 60
    assert 0 <= metrics["accuracy"] <= 1 and math.isfinite(metrics["loss"])
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert not server.model.training


def test_new_round_does_not_mix_previous_results(dataset):
    config = small_config()
    server, results = make_round(dataset, config)
    server.receive_client_result(results[0])
    server.begin_round(2, {0: 30, 1: 30})
    assert server.get_round_results() == {}
    with pytest.raises(ValueError, match="round_id"):
        server.receive_client_result(results[0])
    state = server.get_global_parameters()
    second = Client(0, dataloader_subset(dataset, 0), config, "cpu").train_local(state, 2)
    server.receive_client_result(second)
    collected = server.get_round_results()
    assert set(collected) == {0} and collected[0].round_id == 2


def test_server_rejects_results_from_stale_global_model(dataset):
    config = small_config()
    server = Server(config, "cpu")
    old_state = server.get_global_parameters()
    stale = Client(0, dataloader_subset(dataset, 0), config, "cpu").train_local(old_state, 2)
    new_state = {name: value + 0.1 for name, value in old_state.items()}
    server.load_global_parameters(new_state)
    server.begin_round(2, {0: 30})
    with pytest.raises(ValueError, match="current global parameters"):
        server.receive_client_result(stale)


def test_begin_round_validates_arguments():
    server = Server(small_config(), "cpu")
    with pytest.raises(ValueError, match="round_id"):
        server.begin_round(-1, {0: 10})
    with pytest.raises(ValueError, match="expected_clients"):
        server.begin_round(1, {})
    with pytest.raises(ValueError, match="positive integers"):
        server.begin_round(1, {0: 0})
    with pytest.raises(ValueError, match="non-negative integers"):
        server.begin_round(1, {-1: 10})


@pytest.mark.parametrize("partition_type", ["iid", "non-iid"])
def test_independent_client_round(partition_type):
    config = small_config(partition_type=partition_type)
    device = initialize_runtime(config)
    base = SmallMNIST(60)
    train, _ = split_train_validation(base, config.validation_ratio, config.seed)
    partitions = partition_dataset(train, config.num_clients, config.partition_type,
                                   config.seed, config.shards_per_client)
    server = Server(config, device)
    initial = server.get_global_parameters()
    initial_digest = state_dict_digest(initial)
    expected = {client_id: len(subset) for client_id, subset in partitions.items()}
    server.begin_round(1, expected)

    clients = {client_id: Client(client_id, subset, config, device)
               for client_id, subset in partitions.items()}
    results = []
    for client_id, client in clients.items():
        result = client.train_local(initial, 1)
        server.receive_client_result(result)
        results.append(result)

    collected = server.get_round_results()
    assert set(collected) == set(expected) == {0, 1}
    assert sum(result.num_samples for result in collected.values()) == len(train)
    assert all(result.global_state_sha256 == initial_digest for result in results)
    assert all(0 <= result.train_accuracy <= 1 and result.train_loss >= 0 for result in results)
    assert all(any(not torch.equal(initial[name], result.model_state[name]) for name in initial)
               for result in results)
    final = server.get_global_parameters()
    assert all(torch.equal(initial[name], final[name]) for name in initial)


def test_training_one_client_leaves_other_clients_unchanged(dataset):
    config = small_config()
    state = Server(config, "cpu").get_global_parameters()
    first = Client(0, dataloader_subset(dataset, 0), config, "cpu")
    second = Client(1, dataloader_subset(dataset, 1), config, "cpu")
    first.load_global_parameters(state)
    second.load_global_parameters(state)
    first.train_local(state, 1)
    current = second.model.state_dict()
    assert all(torch.equal(current[name].cpu(), state[name]) for name in state)


def test_federated_check_cli_writes_artifacts(monkeypatch):
    small = SmallMNIST(60)
    test_split = SmallMNIST(20)
    monkeypatch.setattr("src.dataset.load_mnist", lambda root, download: (small, test_split))
    cache = PROJECT_ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        args = ["--mode", "federated-check", "--partition-type", "non-iid", "--num-clients", "2",
                "--local-epochs", "2", "--seed", "7", "--batch-size", "16", "--learning-rate", "0.02",
                "--device", "cpu", "--results-dir", temporary, "--no-download"]
        assert main(args) == 0
        root = Path(temporary) / "federated" / "framework_checks"
        directory, = root.iterdir()
        assert re.match(r"run_\d{8}_\d{6}_non-iid_clients2_seed7_", directory.name)
        assert sorted(path.name for path in directory.iterdir()) == [
            "client_training.csv", "framework_summary.json"]
        summary = json.loads((directory / "framework_summary.json").read_text(encoding="utf-8"))
        assert (summary["partition_type"], summary["num_clients"], summary["local_epochs"],
                summary["seed"]) == ("non-iid", 2, 2, 7)
        assert summary["experiment_type"] == "federated_framework_check"
        assert summary["model_parameters"] == 199_210
        assert summary["expected_clients"] == summary["completed_clients"] == 2
        assert summary["total_training_samples"] == 54
        assert summary["total_processed_samples"] == 108
        assert summary["global_parameters_unchanged"] is True
        assert summary["all_client_results_valid"] is True
        assert summary["framework_check_passed"] is True
        assert summary["aggregation_performed"] is False
        assert summary["batch_size"] == 16 and summary["learning_rate"] == 0.02
        assert summary["training_samples"] == 54 and summary["validation_samples"] == 6
        assert not list(directory.glob("*.pt"))

        with (directory / "client_training.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert list(rows[0]) == ["client_id", "round_id", "num_samples", "processed_samples",
                                 "local_epochs", "train_accuracy", "train_loss",
                                 "training_time_seconds", "parameters_changed",
                                 "result_validation_passed"]
        assert [row["client_id"] for row in rows] == ["0", "1"]
        assert all(int(row["processed_samples"]) == 2 * int(row["num_samples"]) for row in rows)
        assert sum(int(row["num_samples"]) for row in rows) == 54
        assert all(row["parameters_changed"] == "True" and row["result_validation_passed"] == "True"
                   for row in rows)


def test_federated_check_cli_rejects_invalid_local_epochs(caplog):
    assert main(["--mode", "federated-check", "--local-epochs", "0"]) == 1
    assert "local_epochs" in caplog.text


def test_existing_modes_and_defaults_are_preserved(caplog):
    args = parse_args([])
    assert args.mode == "check" and args.local_epochs is None
    assert main(["--mode", "federated"]) == 2
    assert "federated is not implemented" in caplog.text
    config = Config()
    assert (config.num_clients, config.local_epochs, config.partition_type,
            config.shards_per_client, config.seed) == (10, 1, "iid", 2, 42)
