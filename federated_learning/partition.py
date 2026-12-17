"""联邦学习客户端数据划分：IID 随机划分与 Shard-based Non-IID 划分。

本模块只负责训练集索引的分配、完整性校验、分布统计与结果记录，不涉及模型、
优化器、客户端或服务端流程。所有客户端数据都是传入训练集上的 Subset，
不会复制或重新加载 MNIST 图片。
"""

import csv
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import tempfile

import torch
from torch.utils.data import Dataset, Subset

from config import PROJECT_ROOT
from src.dataset import get_original_indices, get_targets, load_mnist, split_train_validation

INDEX_SPACE = "training_subset_local_index"
PARTITION_TYPES = ("iid", "non-iid")
PARTITION_NAMES = {"iid": "IID", "non-iid": "Non-IID"}


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _valid_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")


def _require_samples(dataset):
    if not isinstance(dataset, Dataset) or len(dataset) == 0:
        raise ValueError("dataset must contain at least one training sample")


def _balanced_split(indices, chunk_count):
    """把索引切成长度相差至多 1 的分片，余数优先分给靠前的分片。"""
    if chunk_count > len(indices):
        raise ValueError("chunk_count must not exceed the number of samples")
    base, remainder = divmod(len(indices), chunk_count)
    sizes = [base + (1 if position < remainder else 0) for position in range(chunk_count)]
    return torch.split(indices, sizes)


def partition_iid(dataset, num_clients, seed):
    """随机打乱全部训练索引后平均分给各客户端，近似保持总体类别分布。"""
    _require_samples(dataset)
    _positive_int(num_clients, "num_clients")
    _valid_seed(seed)
    if num_clients > len(dataset):
        raise ValueError("num_clients must not exceed the number of training samples")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(dataset), generator=generator)
    return {
        client_id: Subset(dataset, indices.tolist())
        for client_id, indices in enumerate(_balanced_split(order, num_clients))
    }


def partition_non_iid(dataset, num_clients, shards_per_client, seed):
    """按标签排序后切成 shard，再随机把 shard 分给客户端，形成标签分布偏差。"""
    _require_samples(dataset)
    _positive_int(num_clients, "num_clients")
    _positive_int(shards_per_client, "shards_per_client")
    _valid_seed(seed)
    total_shards = num_clients * shards_per_client
    if total_shards > len(dataset):
        raise ValueError(
            "num_clients * shards_per_client must not exceed the number of training samples")
    targets = get_targets(dataset)
    if targets.shape != (len(dataset),):
        raise ValueError("Expected one label per training sample")

    # 相同标签的样本排在一起，分片边界可能跨类别，不能假定一个 shard 只含一个数字。
    order = torch.argsort(targets, stable=True)
    shards = _balanced_split(order, total_shards)
    generator = torch.Generator().manual_seed(seed)
    shard_order = torch.randperm(total_shards, generator=generator).tolist()
    partitions = {}
    for client_id in range(num_clients):
        selected = shard_order[client_id * shards_per_client:
                               (client_id + 1) * shards_per_client]
        partitions[client_id] = Subset(dataset, torch.cat([shards[index] for index in selected]).tolist())
    return partitions


def partition_dataset(dataset, num_clients, partition_type, seed, shards_per_client=2):
    """按划分类型分派到 IID 或 Non-IID 实现。"""
    if partition_type not in PARTITION_TYPES:
        raise ValueError("partition_type must be iid or non-iid")
    if partition_type == "iid":
        return partition_iid(dataset, num_clients, seed)
    return partition_non_iid(dataset, num_clients, shards_per_client, seed)


def validate_partitions(dataset, partitions):
    """检查客户端子集是否完整、互斥且未越界，返回结构化校验结果。"""
    if not isinstance(partitions, dict) or not partitions:
        raise ValueError("partitions must map client IDs to Subset objects")
    size = len(dataset)
    errors = []
    valid_indices = []
    client_sizes = []
    for client_id, subset in partitions.items():
        if not isinstance(subset, Subset):
            errors.append(f"client {client_id} is not a torch Subset")
            continue
        if subset.dataset is not dataset:
            errors.append(f"client {client_id} is not built on the supplied training dataset")
        indices = torch.as_tensor(subset.indices, dtype=torch.long)
        client_sizes.append(int(indices.numel()))
        if indices.ndim != 1:
            errors.append(f"client {client_id} indices must be one-dimensional")
            continue
        if indices.numel() == 0:
            errors.append(f"client {client_id} has no samples")
            continue
        if int(indices.min()) < 0 or int(indices.max()) >= size:
            errors.append(f"client {client_id} contains out-of-range indices")
            continue
        valid_indices.append(indices)

    combined = (torch.cat(valid_indices) if valid_indices
                else torch.empty(0, dtype=torch.long))
    assigned = int(combined.numel())
    unique = int(torch.unique(combined).numel())
    duplicates = assigned - unique
    unassigned = size - unique
    if duplicates:
        errors.append(f"{duplicates} training indices are assigned more than once")
    if unassigned:
        errors.append(f"{unassigned} training indices are not assigned to any client")
    return {
        "passed": not errors,
        "errors": errors,
        "num_clients": len(partitions),
        "total_samples": size,
        "assigned_samples": assigned,
        "unique_samples": unique,
        "duplicate_samples": duplicates,
        "unassigned_samples": unassigned,
        "min_client_samples": min(client_sizes) if client_sizes else 0,
        "max_client_samples": max(client_sizes) if client_sizes else 0,
    }


def summarize_partitions(dataset, partitions):
    """统计总体与每个客户端的类别分布，并用 TVD 衡量与总体分布的差异。"""
    targets = get_targets(dataset)
    if targets.shape != (len(dataset),) or not len(dataset):
        raise ValueError("Expected one label per training sample")
    num_classes = int(targets.max().item()) + 1
    global_counts = torch.bincount(targets, minlength=num_classes)
    global_proportions = global_counts.to(torch.float64) / len(dataset)

    clients = {}
    for client_id, subset in partitions.items():
        labels = get_targets(subset)
        if labels.numel() == 0 or labels.numel() != len(subset):
            raise ValueError(f"client {client_id} must contain at least one labelled sample")
        counts = torch.bincount(labels, minlength=num_classes)
        proportions = counts.to(torch.float64) / labels.numel()
        dominant = int(counts.argmax())
        clients[client_id] = {
            "num_samples": int(labels.numel()),
            "num_classes": int((counts > 0).sum()),
            "label_counts": counts.tolist(),
            "label_proportions": [float(value) for value in proportions],
            "dominant_label": dominant,
            "dominant_label_ratio": float(proportions[dominant]),
            "total_variation_distance": float(
                0.5 * torch.abs(proportions - global_proportions).sum()),
        }
    if not clients:
        raise ValueError("partitions must not be empty")

    aggregated = torch.zeros(num_classes, dtype=torch.long)
    for client in clients.values():
        aggregated += torch.as_tensor(client["label_counts"], dtype=torch.long)
    sizes = [client["num_samples"] for client in clients.values()]
    return {
        "num_clients": len(clients),
        "num_classes": num_classes,
        "total_training_samples": len(dataset),
        "global_label_counts": global_counts.tolist(),
        "global_label_proportions": [float(value) for value in global_proportions],
        "aggregated_label_counts": aggregated.tolist(),
        "mean_total_variation_distance": float(
            sum(client["total_variation_distance"] for client in clients.values()) / len(clients)),
        "mean_client_classes": float(
            sum(client["num_classes"] for client in clients.values()) / len(clients)),
        "mean_dominant_label_ratio": float(
            sum(client["dominant_label_ratio"] for client in clients.values()) / len(clients)),
        "min_client_samples": min(sizes),
        "max_client_samples": max(sizes),
        "mean_client_samples": float(sum(sizes) / len(sizes)),
        "clients": clients,
    }


def index_digest(indices):
    """按顺序对样本索引序列计算 SHA-256，用于复现与核对数据划分。"""
    payload = ",".join(str(index) for index in indices.tolist())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# 兼容旧调用名称。
_index_digest = index_digest


def _label_colors(num_classes):
    """同一类别在各图中保持同一颜色，超过 10 个类别时改用 20 色映射。"""
    from matplotlib import colormaps

    colormap = colormaps["tab20"] if num_classes > 10 else colormaps["tab10"]
    return [colormap(index % colormap.N) for index in range(num_classes)]


def _plot_label_distribution(summary, partition_name, seed, path):
    from matplotlib.figure import Figure

    clients = sorted(summary["clients"])
    colors = _label_colors(summary["num_classes"])
    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    bottom = [0] * len(clients)
    for label in range(summary["num_classes"]):
        values = [summary["clients"][client]["label_counts"][label] for client in clients]
        axis.bar(clients, values, bottom=bottom, color=colors[label], label=f"Digit {label}")
        bottom = [carried + value for carried, value in zip(bottom, values)]
    axis.set(title=f"{partition_name} Client Label Distribution | {len(clients)} Clients | Seed {seed}",
             xlabel="Client ID", ylabel="Number of Samples")
    axis.set_xticks(clients)
    # 给图例留出顶部空间，避免覆盖柱形。
    axis.set_ylim(0, max(bottom) * 1.22)
    axis.legend(title="Digit", ncol=5, fontsize=8, loc="upper right")
    figure.savefig(path, dpi=150)


def _plot_label_heatmap(summary, partition_name, seed, path):
    from matplotlib.figure import Figure

    clients = sorted(summary["clients"])
    matrix = [[summary["clients"][client]["label_proportions"][label]
               for label in range(summary["num_classes"])] for client in clients]
    figure = Figure(figsize=(8, 5), layout="constrained")
    axis = figure.subplots()
    image = axis.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    axis.set(title=f"{partition_name} Label Proportion Heatmap | {len(clients)} Clients | Seed {seed}",
             xlabel="Digit Label", ylabel="Client ID")
    axis.set_xticks(range(summary["num_classes"]))
    axis.set_yticks(range(len(clients)))
    axis.set_yticklabels(clients)
    figure.colorbar(image, ax=axis, label="Label Proportion")
    figure.savefig(path, dpi=150)


def save_partition_artifacts(dataset, partitions, directory, *, partition_type, num_clients, seed,
                             validation_ratio, shards_per_client, details=None):
    """保存划分摘要、客户端分布、客户端索引和两张分布图，返回摘要字典。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    validation = validate_partitions(dataset, partitions)
    if not validation["passed"]:
        raise RuntimeError("Partition validation failed: " + "; ".join(validation["errors"]))
    summary = summarize_partitions(dataset, partitions)
    partition_name = PARTITION_NAMES.get(partition_type, str(partition_type))
    digest = index_digest(get_original_indices(dataset))

    record = {
        "partition_type": partition_type,
        "num_clients": num_clients,
        "seed": seed,
        "validation_ratio": validation_ratio,
        "shards_per_client": shards_per_client,
        "shards_total": num_clients * shards_per_client if partition_type == "non-iid" else None,
        "total_training_samples": validation["total_samples"],
        "assigned_samples": validation["assigned_samples"],
        "unique_samples": validation["unique_samples"],
        "duplicate_samples": validation["duplicate_samples"],
        "unassigned_samples": validation["unassigned_samples"],
        "min_client_samples": validation["min_client_samples"],
        "max_client_samples": validation["max_client_samples"],
        "mean_client_samples": summary["mean_client_samples"],
        "num_classes": summary["num_classes"],
        "mean_client_classes": summary["mean_client_classes"],
        "mean_dominant_label_ratio": summary["mean_dominant_label_ratio"],
        "mean_total_variation_distance": summary["mean_total_variation_distance"],
        "global_label_counts": summary["global_label_counts"],
        "aggregated_label_counts": summary["aggregated_label_counts"],
        "partition_validation_passed": validation["passed"],
        "index_space": INDEX_SPACE,
        "training_subset_indices_sha256": digest,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_id": directory.name,
    }
    record.update(details or {})
    (directory / "partition_summary.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")

    fields = (["client_id", "num_samples", "num_classes"]
              + [f"label_{label}" for label in range(summary["num_classes"])]
              + ["dominant_label", "dominant_label_ratio", "total_variation_distance"])
    with (directory / "client_distribution.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for client_id in sorted(summary["clients"]):
            client = summary["clients"][client_id]
            row = {"client_id": client_id, "num_samples": client["num_samples"],
                   "num_classes": client["num_classes"]}
            row.update({f"label_{label}": count
                        for label, count in enumerate(client["label_counts"])})
            row.update({"dominant_label": client["dominant_label"],
                        "dominant_label_ratio": round(client["dominant_label_ratio"], 6),
                        "total_variation_distance": round(client["total_variation_distance"], 6)})
            writer.writerow(row)

    indices = {
        "index_space": INDEX_SPACE,
        "partition_type": partition_type,
        "num_clients": num_clients,
        "seed": seed,
        "shards_per_client": shards_per_client,
        "training_subset_samples": len(dataset),
        "training_subset_indices_sha256": digest,
        "note": "索引是训练集子集上的局部索引，重新加载前须核对校验值与划分配置。",
        "clients": {str(client_id): torch.as_tensor(subset.indices).tolist()
                    for client_id, subset in sorted(partitions.items())},
    }
    (directory / "client_indices.json").write_text(
        json.dumps(indices, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    _plot_label_distribution(summary, partition_name, seed, directory / "label_distribution.png")
    _plot_label_heatmap(summary, partition_name, seed, directory / "label_heatmap.png")
    return record


def run_partition(config):
    """加载并拆分 MNIST，执行划分、校验、统计与可视化，保存本次结果。"""
    official_train, test = load_mnist(PROJECT_ROOT / config.data_dir, download=config.download)
    train, validation = split_train_validation(official_train, config.validation_ratio, config.seed)
    if not isinstance(train, Subset) or train.dataset is not official_train or test is official_train:
        raise RuntimeError("Training subset must come from the official training split")
    partitions = partition_dataset(train, config.num_clients, config.partition_type,
                                   config.seed, config.shards_per_client)
    summary = summarize_partitions(train, partitions)

    # 训练、验证、测试三份数据必须互不重叠：训练与验证比较映射后的原始索引，
    # 测试集是官方独立数据集，与训练集不存在样本重叠。
    train_origin = set(get_original_indices(train).tolist())
    validation_origin = set(get_original_indices(validation).tolist())
    client_origin = set()
    for subset in partitions.values():
        client_origin.update(get_original_indices(subset).tolist())
    overlap = client_origin & validation_origin
    if overlap:
        raise RuntimeError("Validation samples leaked into client partitions")
    if client_origin != train_origin:
        raise RuntimeError("Client partitions do not match the training subset")

    root = PROJECT_ROOT / config.results_dir / "federated" / "partitions"
    root.mkdir(parents=True, exist_ok=True)
    prefix = (f"run_{datetime.now():%Y%m%d_%H%M%S}_{config.partition_type}"
              f"_clients{config.num_clients}_seed{config.seed}_")
    directory = Path(tempfile.mkdtemp(dir=root, prefix=prefix))

    details = {
        "validation_samples": len(validation),
        "test_samples": len(test),
        "validation_overlap_samples": len(overlap),
        "test_dataset": "official MNIST test split (separate dataset)",
        "train_split_index_space": "official MNIST training index",
    }
    record = save_partition_artifacts(
        train, partitions, directory,
        partition_type=config.partition_type, num_clients=config.num_clients, seed=config.seed,
        validation_ratio=config.validation_ratio, shards_per_client=config.shards_per_client,
        details=details)

    logging.info("JC4001 Distributed Systems | Partition Validation | %s", directory.name)
    logging.info("Dataset | training %d | validation %d | test %d | seed %d",
                 len(train), len(validation), len(test), config.seed)
    logging.info("Partition %s | clients %d | shards per client %s | shards total %s",
                 PARTITION_NAMES[config.partition_type], config.num_clients,
                 config.shards_per_client if config.partition_type == "non-iid" else "-",
                 config.num_clients * config.shards_per_client
                 if config.partition_type == "non-iid" else "-")
    for client_id in sorted(summary["clients"]):
        client = summary["clients"][client_id]
        logging.info("Client %02d | Samples %d | Classes %d | Dominant Label %d | "
                     "Dominant Label Ratio %.4f | TVD %.4f | Label Counts %s",
                     client_id, client["num_samples"], client["num_classes"],
                     client["dominant_label"], client["dominant_label_ratio"],
                     client["total_variation_distance"], client["label_counts"])
    logging.info("Integrity PASS | assigned %d | unique %d | duplicates %d | unassigned %d | "
                 "validation overlap %d", record["assigned_samples"], record["unique_samples"],
                 record["duplicate_samples"], record["unassigned_samples"],
                 record["validation_overlap_samples"])
    logging.info("Distribution | mean client classes %.2f | mean TVD %.4f | "
                 "min/max/mean samples %d/%d/%.1f",
                 record["mean_client_classes"], record["mean_total_variation_distance"],
                 record["min_client_samples"], record["max_client_samples"],
                 record["mean_client_samples"])
    logging.info("Results: %s", directory)
    return record
