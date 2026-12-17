import csv
import json
from pathlib import Path
import re
import tempfile

import pytest
import torch
from torch.utils.data import Dataset, Subset

from config import Config, PROJECT_ROOT
from federated_learning import partition
from main import main
from src.dataset import get_original_indices, get_targets, split_train_validation


class LabeledFixture(Dataset):
    """小型构造数据集，样本内容记录其原始索引，标签分布可控。"""

    def __init__(self, targets):
        self.targets = torch.as_tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return torch.tensor([float(index)]), self.targets[index]


def make_dataset(samples=60):
    return LabeledFixture(torch.arange(samples) % 10)


def merged_indices(partitions):
    return sorted(int(index) for subset in partitions.values() for index in subset.indices)


def test_iid_partition_is_complete_and_disjoint():
    dataset = make_dataset(60)
    partitions = partition.partition_iid(dataset, 4, seed=42)
    assert sorted(partitions) == [0, 1, 2, 3]
    assert all(len(subset) == 15 for subset in partitions.values())
    assert all(subset.dataset is dataset for subset in partitions.values())
    assert merged_indices(partitions) == list(range(60))
    report = partition.validate_partitions(dataset, partitions)
    assert report["passed"] and report["duplicate_samples"] == 0 and report["unassigned_samples"] == 0


def test_non_iid_partition_is_complete_and_disjoint():
    dataset = make_dataset(60)
    partitions = partition.partition_non_iid(dataset, 4, shards_per_client=2, seed=42)
    assert merged_indices(partitions) == list(range(60))
    assert partition.validate_partitions(dataset, partitions)["passed"]
    # 分片数为 4 * 2 = 8，每片 7 或 8 个样本，两片合成一个客户端。
    assert all(14 <= len(subset) <= 16 for subset in partitions.values())


@pytest.mark.parametrize(("partition_type", "clients", "shards"), [("iid", 4, 2), ("non-iid", 4, 2)])
def test_same_seed_reproduces_identical_partitions(partition_type, clients, shards):
    dataset = make_dataset(60)
    first = partition.partition_dataset(dataset, clients, partition_type, 42, shards)
    second = partition.partition_dataset(dataset, clients, partition_type, 42, shards)
    assert merged_indices(first) == merged_indices(second)
    assert [sorted(subset.indices) for subset in first.values()] == [sorted(subset.indices) for subset in second.values()]
    # 不同种子在非退化设置下应改变分配结果。
    other = partition.partition_dataset(dataset, clients, partition_type, 43, shards)
    assert [sorted(subset.indices) for subset in other.values()] != [sorted(subset.indices) for subset in first.values()]


@pytest.mark.parametrize(("partition_type", "clients", "shards"), [("iid", 4, 2), ("non-iid", 3, 2)])
def test_samples_are_not_dropped_when_counts_do_not_divide(partition_type, clients, shards):
    dataset = make_dataset(41)
    partitions = partition.partition_dataset(dataset, clients, partition_type, 42, shards)
    assert merged_indices(partitions) == list(range(41))
    assert partition.validate_partitions(dataset, partitions)["passed"]
    assert sum(len(subset) for subset in partitions.values()) == 41


def test_iid_client_sizes_are_balanced():
    for samples, clients in ((60, 4), (41, 4), (100, 7)):
        sizes = [len(subset) for subset in partition.partition_iid(make_dataset(samples), clients, 42).values()]
        assert max(sizes) - min(sizes) <= 1
        assert sum(sizes) == samples


def test_non_iid_concentrates_labels():
    dataset = LabeledFixture(torch.arange(1000) % 10)
    iid_summary = partition.summarize_partitions(dataset, partition.partition_iid(dataset, 5, 42))
    non_iid_summary = partition.summarize_partitions(
        dataset, partition.partition_non_iid(dataset, 5, shards_per_client=2, seed=42))
    assert iid_summary["mean_total_variation_distance"] < 0.2
    assert non_iid_summary["mean_total_variation_distance"] > 0.5
    assert all(client["num_classes"] == 2 for client in non_iid_summary["clients"].values())
    assert all(client["dominant_label_ratio"] == pytest.approx(0.5)
               for client in non_iid_summary["clients"].values())


@pytest.mark.parametrize("value", [0, -3, 61, True, 1.5])
def test_invalid_num_clients(value):
    with pytest.raises(ValueError, match="num_clients"):
        partition.partition_iid(make_dataset(60), value, seed=42)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_shards_per_client(value):
    with pytest.raises(ValueError, match="shards_per_client"):
        partition.partition_non_iid(make_dataset(60), 2, value, seed=42)


def test_total_shards_must_fit_training_set():
    with pytest.raises(ValueError, match="shards_per_client"):
        partition.partition_non_iid(make_dataset(10), 4, shards_per_client=3, seed=42)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        partition.partition_iid(make_dataset(10), 2, seed)


@pytest.mark.parametrize("call", [
    lambda dataset: partition.partition_iid(dataset, 2, 42),
    lambda dataset: partition.partition_non_iid(dataset, 2, 1, 42),
])
def test_empty_dataset_is_rejected(call):
    with pytest.raises(ValueError, match="at least one training sample"):
        call(LabeledFixture([]))


@pytest.mark.parametrize("value", ["random", "", None, "IID"])
def test_invalid_partition_type(value):
    with pytest.raises(ValueError, match="partition_type"):
        partition.partition_dataset(make_dataset(60), 4, value, 42)


def test_client_labels_follow_subset_mapping():
    base = make_dataset(60)
    train, _ = split_train_validation(base, 0.2, seed=42)
    train_origin = torch.as_tensor(train.indices, dtype=torch.long)
    partitions = partition.partition_non_iid(train, 3, shards_per_client=2, seed=42)
    for subset in partitions.values():
        local = torch.as_tensor(subset.indices, dtype=torch.long)
        assert subset.dataset is train
        assert torch.equal(get_targets(subset), base.targets[train_origin[local]])
        assert torch.equal(get_original_indices(subset), train_origin[local])
        image, label = subset[0]
        assert int(image.item()) == int(train_origin[local[0]])
        assert int(label) == int(base.targets[train_origin[local[0]]])


def test_nested_subset_mapping():
    base = make_dataset(100)
    middle = Subset(base, list(range(0, 100, 2)))
    nested = Subset(middle, list(range(0, 50, 5)))
    partitions = partition.partition_iid(nested, 2, seed=42)
    assert merged_indices(partitions) == list(range(len(nested)))
    for subset in partitions.values():
        local = torch.as_tensor(subset.indices, dtype=torch.long)
        assert torch.equal(get_targets(subset), get_targets(nested)[local])
        assert torch.equal(get_original_indices(subset), get_original_indices(nested)[local])
    assert partition.validate_partitions(nested, partitions)["passed"]


def test_validation_samples_stay_out_of_client_partitions():
    base = make_dataset(60)
    train, validation = split_train_validation(base, 0.2, seed=42)
    partitions = partition.partition_non_iid(train, 4, shards_per_client=2, seed=42)
    client_origin = set()
    for subset in partitions.values():
        client_origin.update(get_original_indices(subset).tolist())
    validation_origin = set(get_original_indices(validation).tolist())
    assert client_origin.isdisjoint(validation_origin)
    assert client_origin == set(get_original_indices(train).tolist())


def test_client_statistics_match_partitioned_samples():
    dataset = make_dataset(60)
    partitions = partition.partition_iid(dataset, 4, seed=42)
    summary = partition.summarize_partitions(dataset, partitions)
    assert summary["global_label_counts"] == [6] * 10
    for client_id, client in summary["clients"].items():
        labels = get_targets(partitions[client_id])
        counts = torch.bincount(labels, minlength=10).tolist()
        assert client["label_counts"] == counts
        assert len(client["label_counts"]) == 10
        assert client["num_samples"] == len(partitions[client_id]) == sum(counts)
        assert client["num_classes"] == sum(count > 0 for count in counts)
        dominant = max(range(10), key=lambda label: counts[label])
        assert client["dominant_label"] == dominant
        assert client["dominant_label_ratio"] == pytest.approx(counts[dominant] / len(labels))
        assert sum(client["label_proportions"]) == pytest.approx(1)


def test_aggregated_distribution_matches_training_set():
    dataset = make_dataset(60)
    partitions = partition.partition_non_iid(dataset, 4, shards_per_client=2, seed=42)
    summary = partition.summarize_partitions(dataset, partitions)
    assert summary["aggregated_label_counts"] == summary["global_label_counts"]
    assert summary["aggregated_label_counts"] == torch.bincount(dataset.targets, minlength=10).tolist()


def test_validation_reports_duplicates_missing_and_invalid_clients():
    dataset = make_dataset(20)
    duplicated = {0: Subset(dataset, [0, 1, 2]), 1: Subset(dataset, [2, 3])}
    report = partition.validate_partitions(dataset, duplicated)
    assert not report["passed"]
    assert (report["duplicate_samples"], report["unassigned_samples"]) == (1, 16)
    assert any("more than once" in error for error in report["errors"])
    assert any("not assigned" in error for error in report["errors"])

    foreign = {0: Subset(make_dataset(20), list(range(20)))}
    report = partition.validate_partitions(dataset, foreign)
    assert not report["passed"]
    assert any("supplied training dataset" in error for error in report["errors"])

    empty = {0: Subset(dataset, []), 1: Subset(dataset, list(range(20)))}
    report = partition.validate_partitions(dataset, empty)
    assert not report["passed"]
    assert any("has no samples" in error for error in report["errors"])

    out_of_range = {0: Subset(dataset, list(range(20)) + [20])}
    report = partition.validate_partitions(dataset, out_of_range)
    assert not report["passed"]
    assert any("out-of-range" in error for error in report["errors"])


def test_save_partition_artifacts(tmp_path):
    dataset = make_dataset(60)
    partitions = partition.partition_non_iid(dataset, 4, shards_per_client=2, seed=42)
    directory = tmp_path / "run"
    record = partition.save_partition_artifacts(
        dataset, partitions, directory, partition_type="non-iid", num_clients=4, seed=42,
        validation_ratio=0.1, shards_per_client=2)
    summary = json.loads((directory / "partition_summary.json").read_text(encoding="utf-8"))
    for key in ("partition_type", "num_clients", "seed", "validation_ratio", "shards_per_client",
                "total_training_samples", "assigned_samples", "unique_samples", "duplicate_samples",
                "unassigned_samples", "min_client_samples", "max_client_samples",
                "mean_client_samples", "global_label_counts", "aggregated_label_counts",
                "mean_total_variation_distance", "partition_validation_passed", "index_space"):
        assert key in summary
    assert record == summary
    assert summary["total_training_samples"] == summary["assigned_samples"] == summary["unique_samples"] == 60
    assert summary["duplicate_samples"] == summary["unassigned_samples"] == 0
    assert summary["partition_validation_passed"] is True
    assert summary["index_space"] == "training_subset_local_index"
    assert summary["shards_total"] == 8

    with (directory / "client_distribution.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    fields = (["client_id", "num_samples", "num_classes"]
              + [f"label_{label}" for label in range(10)]
              + ["dominant_label", "dominant_label_ratio", "total_variation_distance"])
    assert list(rows[0]) == fields
    assert [row["client_id"] for row in rows] == ["0", "1", "2", "3"]
    for row in rows:
        assert sum(int(row[f"label_{label}"]) for label in range(10)) == int(row["num_samples"])

    indices = json.loads((directory / "client_indices.json").read_text(encoding="utf-8"))
    assert indices["index_space"] == "training_subset_local_index"
    assert indices["training_subset_samples"] == 60
    assert len(indices["training_subset_indices_sha256"]) == 64
    assert {key: sorted(value) for key, value in indices["clients"].items()} == {
        str(client_id): sorted(subset.indices) for client_id, subset in partitions.items()}
    for name in ("label_distribution.png", "label_heatmap.png"):
        assert (directory / name).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(("partition_type", "clients", "shards"), [("iid", 4, None), ("non-iid", 3, 2)])
def test_partition_cli_writes_run_directory(partition_type, clients, shards, monkeypatch):
    official = make_dataset(60)
    test = make_dataset(10)
    monkeypatch.setattr(partition, "load_mnist", lambda root, download: (official, test))
    cache = PROJECT_ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        args = ["--mode", "partition", "--partition-type", partition_type,
                "--num-clients", str(clients), "--seed", "7",
                "--results-dir", temporary, "--device", "cpu", "--no-download"]
        if shards is not None:
            args += ["--shards-per-client", str(shards)]
        assert main(args) == 0
        root = Path(temporary) / "federated" / "partitions"
        directory, = root.iterdir()
        assert re.match(rf"run_\d{{8}}_\d{{6}}_{partition_type}_clients{clients}_seed7_", directory.name)
        summary = json.loads((directory / "partition_summary.json").read_text(encoding="utf-8"))
        assert (summary["partition_type"], summary["num_clients"], summary["seed"]) == (partition_type, clients, 7)
        assert summary["total_training_samples"] == summary["assigned_samples"] == 54
        assert summary["validation_samples"] == 6 and summary["validation_overlap_samples"] == 0
        assert summary["test_samples"] == 10 and summary["test_dataset"].startswith("official MNIST test split")
        for name in ("client_distribution.csv", "client_indices.json", "label_distribution.png", "label_heatmap.png"):
            assert (directory / name).is_file()


def test_partition_cli_rejects_invalid_arguments(caplog):
    assert main(["--mode", "partition", "--num-clients", "0"]) == 1
    assert "num_clients" in caplog.text


def test_partition_module_has_no_training_dependencies():
    assert {"train_one_epoch", "evaluate", "MNISTMLP", "run_centralized", "FedAvg",
            "Client", "Server"}.isdisjoint(partition.__dict__)


def test_centralized_baseline_defaults_unchanged():
    config = Config()
    assert (config.seed, config.batch_size, config.centralized_epochs, config.learning_rate) == (42, 64, 30, 0.01)
    assert (config.centralized_epochs, config.validation_ratio, config.target_accuracy) == (30, 0.1, 0.95)
    assert (config.num_clients, config.partition_type, config.shards_per_client) == (10, "iid", 2)
