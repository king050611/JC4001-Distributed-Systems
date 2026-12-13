import csv
import json
import math
from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from centralized_learning import centralized
from config import Config, PROJECT_ROOT, initialize_runtime
from main import main
from src.model import MNISTMLP
from src.trainer import evaluate, train_one_epoch


def test_weighted_metrics_and_updates():
    inputs = torch.tensor([[3., 0.], [0., 2.], [4., 0.]])
    labels = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    before = model.weight.detach().clone()
    criterion = nn.CrossEntropyLoss()
    expected = criterion(inputs, labels).item()
    metrics = evaluate(model, loader, criterion, "cpu")
    assert metrics == {"loss": pytest.approx(expected), "accuracy": 2 / 3, "num_samples": 3}
    assert torch.equal(before, model.weight) and model.weight.grad is None
    assert not model.training
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    result = train_one_epoch(model, loader, optimizer, criterion, "cpu")
    assert model.training and not torch.equal(before, model.weight)
    assert math.isfinite(result["loss"]) and result["accuracy"] == 2 / 3
    assert result["num_samples"] == 3


@pytest.mark.parametrize("training", [True, False])
def test_invalid_batches(training):
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    invalid = [(torch.full((1, 2), float("nan")), torch.tensor([0]))]
    for batches, message in [([], "no samples"), (invalid, "finite")]:
        with pytest.raises(ValueError, match=message):
            if training:
                train_one_epoch(model, batches, optimizer, nn.CrossEntropyLoss(), "cpu")
            else:
                evaluate(model, batches, nn.CrossEntropyLoss(), "cpu")


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert initialize_runtime(Config()) == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        initialize_runtime(Config(device="cuda"))


@pytest.mark.parametrize("field,value", [("download", 1), ("data_dir", ""), ("results_dir", __file__)])
def test_invalid_paths_and_download(field, value):
    with pytest.raises(ValueError, match=field):
        Config(**{field: value})


def test_centralized_entry_and_artifacts(monkeypatch):
    data = TensorDataset(torch.randn(20, 1, 28, 28), torch.arange(20) % 10)
    test = TensorDataset(torch.randn(5, 1, 28, 28), torch.arange(5))
    monkeypatch.setattr(centralized, "load_mnist", lambda root, download: (data, test))
    # Windows 的系统临时路径可能过长，使用项目下的短路径。
    cache = PROJECT_ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        args = ["--mode", "centralized", "--results-dir", temporary, "--device", "cpu",
                "--learning-rate", "0.02", "--batch-size", "7", "--seed", "8"]
        assert main([*args, "--epochs", "2"]) == 0
        root = Path(temporary) / "centralized"
        directory, = root.iterdir()
        summary = json.loads((directory / "summary.json").read_text())
        assert (summary["learning_rate"], summary["batch_size"], summary["seed"]) == (0.02, 7, 8)
        with (directory / "history.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert [row["epoch"] for row in rows] == ["1", "2"]
        assert all(row["train_samples"] == "18" and row["validation_samples"] == "2" for row in rows)
        assert float(rows[-1]["validation_loss"]) == summary["final_validation_loss"]
        first_hit = next((int(row["epoch"]) for row in rows
                          if float(row["validation_accuracy"]) >= summary["target_accuracy"]), None)
        assert summary["target_reached_epoch"] == first_hit
        assert summary["test_samples_evaluated"] == len(test)
        restored = MNISTMLP()
        restored.load_state_dict(torch.load(directory / summary["model_path"], weights_only=True))
        metrics = evaluate(restored, DataLoader(test, batch_size=7), nn.CrossEntropyLoss(), "cpu")
        assert metrics["loss"] == pytest.approx(summary["test_loss"])
        assert metrics["accuracy"] == summary["test_accuracy"]
        for name in ("accuracy.png", "loss.png"):
            assert (directory / name).read_bytes().startswith(b"\x89PNG")
        assert main([*args, "--epochs", "1"]) == 0
        smoke, = set(root.iterdir()) - {directory}
        quick = json.loads((smoke / "summary.json").read_text())
        assert quick["test_accuracy"] is None and quick["test_samples_evaluated"] == 0
        assert json.loads((directory / "summary.json").read_text()) == summary
