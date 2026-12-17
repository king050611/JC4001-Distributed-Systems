from dataclasses import replace

import pytest
import torch
from torch.utils.data import Dataset

from config import Config, PROJECT_ROOT
from main import main, parse_args
from src.dataset import create_dataloader, inspect_dataset, load_mnist, split_train_validation
from src.model import MNISTMLP


class DigitFixture(Dataset):
    targets = torch.arange(30) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return torch.zeros(1, 28, 28), self.targets[index]


def test_config_defaults_are_project_local():
    config = Config()
    assert (config.seed, config.batch_size, config.centralized_epochs) == (42, 64, 30)
    assert config.data_dir == PROJECT_ROOT / "data"
    assert config.results_dir == PROJECT_ROOT / "results"


@pytest.mark.parametrize(("field", "value"), [
    ("seed", -1),
    ("batch_size", True),
    ("learning_rate", float("nan")),
    ("centralized_epochs", 0),
    ("num_clients", 0),
    ("local_epochs", 0),
    ("communication_rounds", 0),
    ("client_fraction", 1.1),
    ("partition_type", "random"),
    ("validation_ratio", 1),
    ("target_accuracy", 0),
    ("device", "unknown"),
])
def test_invalid_config(field, value):
    with pytest.raises(ValueError, match=field):
        replace(Config(), **{field: value})


def test_split_reproducible_and_disjoint():
    dataset = DigitFixture()
    train, validation = split_train_validation(dataset, 0.2, seed=42)
    assert (len(train), len(validation)) == (24, 6)
    assert train.indices == split_train_validation(dataset, 0.2, seed=42)[0].indices
    assert train.indices != split_train_validation(dataset, 0.2, seed=43)[0].indices
    assert set(train.indices).isdisjoint(validation.indices)
    assert set(train.indices) | set(validation.indices) == set(range(len(dataset)))


def test_split_rejects_empty_subset():
    with pytest.raises(ValueError, match="at least one sample"):
        split_train_validation(DigitFixture(), 0.01, seed=42)


def test_dataset_inspection_and_dataloader():
    dataset = DigitFixture()
    train, _ = split_train_validation(dataset, 0.2, seed=42)
    info = inspect_dataset(train)
    assert info["samples"] == 24
    assert info["image_shape"] == [1, 28, 28]
    assert info["label_counts"] == torch.bincount(dataset.targets[train.indices], minlength=10).tolist()
    images, labels = next(iter(create_dataloader(train, batch_size=7)))
    assert images.shape == (7, 1, 28, 28)
    assert labels.shape == (7,)
    assert labels.dtype == torch.long


def test_real_mnist():
    config = Config()
    raw = config.data_dir / "MNIST" / "raw"
    resources = (
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    )
    if not all((raw / filename).is_file() for filename in resources):
        pytest.skip("MNIST cache unavailable. Run main.py once to download it.")
    official_train, test = load_mnist(config.data_dir, download=False)
    train, validation = split_train_validation(official_train, config.validation_ratio, config.seed)
    assert (len(official_train), len(train), len(validation), len(test)) == (60_000, 54_000, 6_000, 10_000)
    assert set(train.indices).isdisjoint(validation.indices)
    for dataset in (train, validation, test):
        info = inspect_dataset(dataset)
        assert info["image_shape"] == [1, 28, 28]
        assert len(info["label_counts"]) == 10
        assert sum(info["label_counts"]) == len(dataset)
    images, labels = next(iter(create_dataloader(train, config.batch_size)))
    assert images.shape == (64, 1, 28, 28)
    assert images.dtype == torch.float32 and torch.isfinite(images).all()
    assert labels.dtype == torch.long and ((0 <= labels) & (labels <= 9)).all()


def test_model_forward_loss_and_checkpoint(tmp_path):
    model = MNISTMLP()
    images = torch.randn(8, 1, 28, 28)
    labels = torch.arange(8)
    with torch.inference_mode():
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels)
    assert sum(parameter.numel() for parameter in model.parameters()) == 199_210
    assert logits.shape == (8, 10) and torch.isfinite(logits).all()
    assert torch.isfinite(loss)

    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = MNISTMLP()
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    for name, value in restored.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])


def test_main_reports_invalid_config(caplog):
    assert main(["--batch-size", "0"]) == 1
    assert "batch_size" in caplog.text


def test_all_cli_modes_are_available():
    # experiment 已在 V2.6 实现，行为测试见 tests/test_experiments.py；这里只检查命令行模式。
    for mode in ("check", "centralized", "partition", "federated-check", "federated", "experiment"):
        assert parse_args(["--mode", mode]).mode == mode
