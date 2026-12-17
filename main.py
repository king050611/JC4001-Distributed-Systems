"""Run the JC4001 Step 1 checks."""

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import platform
import tempfile

from config import Config, PROJECT_ROOT, initialize_runtime

PROJECT_TITLE = "JC4001 Distributed Systems: Centralized and Federated Learning v2.4"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=PROJECT_TITLE)
    parser.add_argument("--mode", default="check",
                        choices=("check", "centralized", "partition", "federated-check",
                                 "federated", "experiment"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", dest="centralized_epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--num-clients", type=int)
    parser.add_argument("--partition-type", choices=("iid", "non-iid"))
    parser.add_argument("--shards-per-client", type=int)
    parser.add_argument("--local-epochs", type=int)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args(argv)


def check(config: Config):
    import torch

    from src.dataset import create_dataloader, inspect_dataset, load_mnist, split_train_validation
    from src.model import MNISTMLP

    device = initialize_runtime(config)

    data_dir = PROJECT_ROOT / config.data_dir
    results_dir = PROJECT_ROOT / config.results_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    for directory in ("centralized", "federated", "comparison"):
        (results_dir / directory).mkdir(parents=True, exist_ok=True)

    logging.info(PROJECT_TITLE)
    logging.info("Environment PASS | Python %s | PyTorch %s | Device %s",
                 platform.python_version(), torch.__version__, device)
    logging.info("Configuration PASS | %s", config)

    official_train, test = load_mnist(data_dir, download=config.download)
    if (len(official_train), len(test)) != (60_000, 10_000):
        raise ValueError("Expected official MNIST splits of 60,000 and 10,000 samples")
    train, validation = split_train_validation(official_train, config.validation_ratio, config.seed)

    official_info, test_info = map(inspect_dataset, (official_train, test))
    if any(info["image_shape"] != [1, 28, 28] for info in (official_info, test_info)):
        raise ValueError("Expected MNIST image shape [1, 28, 28]")
    if not all(official_info["label_counts"]) or not all(test_info["label_counts"]):
        raise ValueError("Expected all ten classes in both official MNIST splits")

    loader = create_dataloader(train, config.batch_size, seed=config.seed)
    images, labels = next(iter(loader))
    batch = min(config.batch_size, len(train))
    if (images.shape != (batch, 1, 28, 28) or images.dtype != torch.float32
            or not torch.isfinite(images).all() or labels.shape != (batch,)
            or labels.dtype != torch.long or ((labels < 0) | (labels > 9)).any()):
        raise ValueError("DataLoader returned an invalid MNIST batch")
    logging.info("Dataset PASS | MNIST original/train/validation/test %d/%d/%d/%d | Image %s | Classes %d",
                 len(official_train), len(train), len(validation), len(test), official_info["image_shape"],
                 len(official_info["label_counts"]))
    logging.info("DataLoader PASS | Batch %s", list(images.shape))

    model = MNISTMLP().to(device).eval()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    with torch.inference_mode():
        logits = model(images.to(device))
        if parameters != 199_210 or logits.shape != (batch, 10) or not torch.isfinite(logits).all():
            raise ValueError("Unexpected parameter count or invalid model output")
        loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
        if not torch.isfinite(loss):
            raise ValueError("Cross-entropy loss is not finite")
    logging.info("Forward PASS | Parameters %d | Output %s", parameters, list(logits.shape))
    logging.info("CrossEntropyLoss PASS | %.6f", loss.item())

    with tempfile.TemporaryDirectory(prefix="check-", dir=results_dir) as directory:
        checkpoint = Path(directory) / "model.pt"
        torch.save(model.state_dict(), checkpoint)
        restored = MNISTMLP()
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        restored_state = restored.state_dict()
        if any(not torch.equal(value.cpu(), restored_state[name]) for name, value in model.state_dict().items()):
            raise ValueError("Checkpoint reload changed model parameters")
    logging.info("Checkpoint PASS | Reloaded parameters match")


def federated_check(config: Config):
    """Run one local-training round and verify Client/Server interaction without aggregation."""
    import csv
    from datetime import datetime
    import json
    from time import perf_counter

    import torch

    from federated_learning.client import Client
    from federated_learning.partition import partition_dataset
    from federated_learning.server import Server
    from src.dataset import create_dataloader, load_mnist, split_train_validation
    from src.model import PARAMETER_COUNT, state_dict_digest

    device = initialize_runtime(config)
    official_train, test = load_mnist(PROJECT_ROOT / config.data_dir, download=config.download)
    train, validation = split_train_validation(official_train, config.validation_ratio, config.seed)
    partitions = partition_dataset(train, config.num_clients, config.partition_type,
                                   config.seed, config.shards_per_client)

    server = Server(config, device)
    parameters = sum(parameter.numel() for parameter in server.model.parameters())
    if parameters != PARAMETER_COUNT:
        raise RuntimeError(f"Expected {PARAMETER_COUNT} global model parameters, found {parameters}")

    round_id = 1
    initial_state = server.get_global_parameters()
    initial_digest = state_dict_digest(initial_state)
    expected = {client_id: len(subset) for client_id, subset in sorted(partitions.items())}
    server.begin_round(round_id, expected)
    validation_loader = create_dataloader(validation, config.batch_size, seed=config.seed)
    global_before = server.evaluate_global(validation_loader)

    # 所有客户端共用同一份全局快照；结果校验通过后才交给聚合模块（本轮不聚合）。
    start = perf_counter()
    clients = {client_id: Client(client_id, subset, config, device)
               for client_id, subset in sorted(partitions.items())}
    results = []
    for client_id, client in clients.items():
        result = client.train_local(initial_state, round_id)
        server.receive_client_result(result)
        results.append(result)
    elapsed = perf_counter() - start

    collected = server.get_round_results()
    final_state = server.get_global_parameters()
    global_unchanged = (state_dict_digest(final_state) == initial_digest
                        and all(torch.equal(initial_state[name], final_state[name]) for name in initial_state))
    global_after = server.evaluate_global(validation_loader)
    validation_unchanged = global_after == global_before

    changed = {result.client_id: any(not torch.equal(initial_state[name], result.model_state[name])
                                     for name in initial_state) for result in results}
    completed = len(collected)
    all_valid = completed == len(expected) and set(collected) == set(expected)
    shared_initial = all(result.global_state_sha256 == initial_digest for result in results)
    total_training = sum(result.num_samples for result in results)
    total_processed = sum(result.processed_samples for result in results)
    passed = (all_valid and global_unchanged and validation_unchanged and shared_initial
              and all(changed.values()) and total_training == len(train)
              and total_processed == len(train) * config.local_epochs)

    root = PROJECT_ROOT / config.results_dir / "federated" / "framework_checks"
    root.mkdir(parents=True, exist_ok=True)
    prefix = (f"run_{datetime.now():%Y%m%d_%H%M%S}_{config.partition_type}"
              f"_clients{config.num_clients}_seed{config.seed}_")
    directory = Path(tempfile.mkdtemp(dir=root, prefix=prefix))
    fields = ["client_id", "round_id", "num_samples", "processed_samples", "local_epochs",
              "train_accuracy", "train_loss", "training_time_seconds",
              "parameters_changed", "result_validation_passed"]
    with (directory / "client_training.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item.client_id):
            writer.writerow({
                "client_id": result.client_id, "round_id": result.round_id,
                "num_samples": result.num_samples, "processed_samples": result.processed_samples,
                "local_epochs": result.local_epochs, "train_accuracy": result.train_accuracy,
                "train_loss": result.train_loss,
                "training_time_seconds": result.training_time_seconds,
                "parameters_changed": changed[result.client_id],
                "result_validation_passed": result.client_id in collected,
            })
    summary = {
        "experiment_type": "federated_framework_check",
        "partition_type": config.partition_type,
        "num_clients": config.num_clients,
        "local_epochs": config.local_epochs,
        "seed": config.seed,
        "device": device,
        "model_parameters": parameters,
        "expected_clients": len(expected),
        "completed_clients": completed,
        "total_training_samples": total_training,
        "total_processed_samples": total_processed,
        "global_parameters_unchanged": global_unchanged,
        "all_client_results_valid": all_valid,
        "framework_check_passed": passed,
        "total_elapsed_seconds": elapsed,
        "round_id": round_id,
        "shards_per_client": config.shards_per_client,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "training_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "expected_client_ids": sorted(expected),
        "all_clients_shared_initial_global": shared_initial,
        "initial_global_state_sha256": initial_digest,
        "clients_parameters_changed": all(changed.values()),
        "mean_local_train_accuracy": sum(result.train_accuracy for result in results) / len(results),
        "mean_local_train_loss": sum(result.train_loss for result in results) / len(results),
        "global_validation_accuracy": global_before["accuracy"],
        "global_validation_loss": global_before["loss"],
        "validation_metrics_unchanged": validation_unchanged,
        "aggregation_performed": False,
        "note": "Single-round framework check only: no FedAvg aggregation and no federated model evaluation.",
        "run_id": directory.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (directory / "framework_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    logging.info("JC4001 Distributed Systems | Federated Framework Check | %s", directory.name)
    logging.info("Device %s | Partition %s | Clients %d | Local epochs %d | Seed %d",
                 device, config.partition_type, config.num_clients, config.local_epochs, config.seed)
    logging.info("Dataset | train %d | validation %d | test %d | Model parameters %d",
                 len(train), len(validation), len(test), parameters)
    logging.info("Round %d | Expected clients %d | Initial global SHA-256 %s",
                 round_id, len(expected), initial_digest[:16])
    for result in sorted(results, key=lambda item: item.client_id):
        logging.info("Client %02d | Samples %d | Processed %d | Local accuracy %.4f | Local loss %.4f | "
                     "%.2fs | Parameters changed %s", result.client_id, result.num_samples,
                     result.processed_samples, result.train_accuracy, result.train_loss,
                     result.training_time_seconds, changed[result.client_id])
    logging.info("Server PASS | Completed %d/%d | global parameters unchanged %s | "
                 "validation unchanged %s | all results valid %s",
                 completed, len(expected), global_unchanged, validation_unchanged, all_valid)
    logging.info("Mean local training accuracy %.4f | Mean local training loss %.4f "
                 "(client-local metrics, not federated performance)",
                 summary["mean_local_train_accuracy"], summary["mean_local_train_loss"])
    logging.info("Global validation (not updated by this round) | Loss %.6f | Accuracy %.2f%%",
                 global_before["loss"], 100 * global_before["accuracy"])
    logging.info("Framework check %s | Training elapsed %.2fs",
                 "PASS" if passed else "FAIL", elapsed)
    logging.info("Results: %s", directory)
    if not passed:
        raise RuntimeError("Federated framework check failed; inspect framework_summary.json")
    return summary


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.mode in ("federated", "experiment"):
        logging.error("%s is not implemented in Step 1.", args.mode)
        return 2

    overrides = {field: value for field, value in vars(args).items() if field != "mode" and value is not None}
    try:
        config = replace(Config(), **overrides)
        if args.mode == "centralized":
            from centralized_learning.centralized import run_centralized

            run_centralized(config)
        elif args.mode == "partition":
            from federated_learning.partition import run_partition

            run_partition(config)
        elif args.mode == "federated-check":
            federated_check(config)
        else:
            check(config)
            logging.info("Step 1 PASS")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        logging.error("%s FAIL | %s", args.mode, exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
