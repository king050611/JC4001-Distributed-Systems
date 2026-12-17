"""联邦学习业务入口：完整多轮训练与单轮训练框架检查。

多轮训练按同步联邦学习执行：每轮从同一全局快照分发参数，收集全部客户端结果后
统一执行 FedAvg，再评估聚合后的全局模型。本模块不实现早停或随机客户端抽样。
"""

import csv
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import torch

from config import PROJECT_ROOT, initialize_runtime
from experiments.convergence import analyze_experiment, read_history, save_analysis
from src.dataset import create_dataloader, get_original_indices, load_mnist, split_train_validation
from src.model import MNISTMLP, PARAMETER_COUNT, state_dict_digest

from .client import Client
from .partition import (PARTITION_NAMES, index_digest, partition_dataset, summarize_partitions,
                        validate_partitions)
from .server import IDLE, Server

FEDERATED_LIMITATIONS = [
    "Local training accuracy and loss come from different client models and are weighted by "
    "processed samples, so they are not directly comparable with global validation metrics.",
    "The generalization gap (local training accuracy minus global validation accuracy) is not a "
    "conventional gap in federated learning; the overfitting heuristic is only indicative here.",
    "Near-convergence uses 99% of each run's own best validation accuracy and describes "
    "within-run behaviour; cross-experiment comparisons should use the fixed target accuracy.",
    "Only one random seed and one run are available, so run-to-run variance is unknown.",
    "Validation metrics come from a 6,000-sample split; formal runs evaluate the test split once "
    "at the end and never use it to choose a round.",
]


def _check_client_fraction(config):
    if config.client_fraction != 1.0:
        raise ValueError("client_fraction != 1.0 is not supported; this version trains all clients "
                         "in every communication round")


def _weighted_local_metrics(results):
    """按实际处理样本数汇总各客户端本地训练指标。"""
    processed = sum(result.processed_samples for result in results)
    if processed <= 0:
        raise RuntimeError("No local training samples were processed")
    accuracy = sum(result.train_accuracy * result.processed_samples for result in results) / processed
    loss = sum(result.train_loss * result.processed_samples for result in results) / processed
    return accuracy, loss


def _partition_digest(partitions):
    chunks = []
    for client_id in sorted(partitions):
        indices = sorted(torch.as_tensor(partitions[client_id].indices).tolist())
        chunks.append(f"{client_id}:" + ",".join(str(index) for index in indices))
    return hashlib.sha256("|".join(chunks).encode("utf-8")).hexdigest()


def _validate_partition(train, validation, partitions):
    report = validate_partitions(train, partitions)
    if not report["passed"]:
        raise RuntimeError("Partition validation failed: " + "; ".join(report["errors"]))
    train_origin = set(get_original_indices(train).tolist())
    validation_origin = set(get_original_indices(validation).tolist())
    client_origin = set()
    for subset in partitions.values():
        client_origin.update(get_original_indices(subset).tolist())
    if client_origin & validation_origin:
        raise RuntimeError("Validation samples leaked into client partitions")
    if client_origin != train_origin:
        raise RuntimeError("Client partitions do not match the training subset")


def _abort_open_round(server, reason):
    if server.state != IDLE and server.round_id is not None:
        server.abort_round(reason)


def _save_and_verify_model(model, path, device, inputs):
    torch.save(model.state_dict(), path)
    restored = MNISTMLP().to(device).eval()
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    current = model.state_dict()
    restored_state = restored.state_dict()
    if any(not torch.equal(current[name].detach().cpu(), restored_state[name].cpu()) for name in current):
        raise RuntimeError("Saved global model parameters differ from the final model")
    with torch.inference_mode():
        inputs = inputs.to(device)
        if not torch.equal(model.eval()(inputs), restored(inputs)):
            raise RuntimeError("Reloaded global model predictions differ")


def _plot_history(history_path, directory, partition_name, num_clients):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    with Path(history_path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rounds = [int(row["round"]) for row in rows]
    for metric, title, label in (
            ("accuracy", "Accuracy", "Accuracy"),
            ("loss", "Loss", "Loss")):
        figure = Figure(figsize=(9, 5), layout="constrained")
        axis = figure.subplots()
        axis.plot(rounds, [float(row[f"train_{metric}"]) for row in rows],
                  marker="o", markersize=3,
                  label=f"Local Training {title} (sample-weighted)")
        axis.plot(rounds, [float(row[f"validation_{metric}"]) for row in rows],
                  marker="o", markersize=3, label=f"Global Validation {title}")
        axis.set(title=f"Federated Learning {partition_name} | {num_clients} Clients - {title}",
                 xlabel="Communication Round", ylabel=label)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        figure.savefig(Path(directory) / f"{metric}.png", dpi=150)


def _analyze_convergence(history_path, directory, summary):
    records = read_history(history_path, step_key="round", time_key="round_time_seconds")
    bridge = {
        "run_id": summary["run_id"],
        "epochs": len(records),
        "target_accuracy": summary["target_accuracy"],
        "final_validation_accuracy": summary["final_validation_accuracy"],
        "final_validation_loss": summary["final_validation_loss"],
        "test_accuracy": summary["test_accuracy"],
        "total_training_time_seconds": summary["total_training_time_seconds"],
    }
    result = analyze_experiment(records, bridge, run_id=summary["run_id"],
                                limitations=FEDERATED_LIMITATIONS, step_label="Round")
    save_analysis(records, result, Path(directory) / "analysis")
    return result


def run_federated(config, smoke_test=False):
    """执行完整的多轮联邦学习训练，保存历史、摘要、模型与收敛分析。"""
    _check_client_fraction(config)
    if type(smoke_test) is not bool:
        raise ValueError("smoke_test must be a boolean")
    device = initialize_runtime(config)
    official_train, test = load_mnist(PROJECT_ROOT / config.data_dir, download=config.download)
    train, validation = split_train_validation(official_train, config.validation_ratio, config.seed)
    partitions = partition_dataset(train, config.num_clients, config.partition_type,
                                   config.seed, config.shards_per_client)
    _validate_partition(train, validation, partitions)
    partition_summary = summarize_partitions(train, partitions)

    server = Server(config, device)
    parameters = sum(parameter.numel() for parameter in server.model.parameters())
    if parameters != PARAMETER_COUNT:
        raise RuntimeError(f"Expected {PARAMETER_COUNT} model parameters, found {parameters}")
    initial_state = server.get_global_parameters()
    initial_digest = state_dict_digest(initial_state)
    expected = {client_id: len(subset) for client_id, subset in sorted(partitions.items())}
    clients = {client_id: Client(client_id, subset, config, device)
               for client_id, subset in sorted(partitions.items())}
    validation_loader = create_dataloader(validation, config.batch_size, seed=config.seed)
    test_loader = create_dataloader(test, config.batch_size, seed=config.seed)
    initial_validation = server.evaluate_global(validation_loader)

    root = PROJECT_ROOT / config.results_dir / "federated"
    root.mkdir(parents=True, exist_ok=True)
    prefix = (f"run_{datetime.now():%Y%m%d_%H%M%S}_{config.partition_type}"
              f"_clients{config.num_clients}_seed{config.seed}_")
    directory = Path(tempfile.mkdtemp(dir=root, prefix=prefix))
    name = "Federated Learning Smoke Test" if smoke_test else "Federated Learning"
    logging.info("JC4001 Distributed Systems | %s | %s", name, directory.name)
    logging.info("Device %s | Partition %s | Clients %d | Local epochs %d | Rounds %d | Seed %d",
                 device, config.partition_type, config.num_clients, config.local_epochs,
                 config.communication_rounds, config.seed)
    logging.info("Dataset | train %d | validation %d | test %d | Model parameters %d",
                 len(train), len(validation), len(test), parameters)
    logging.info("Initial global SHA-256 %s | Initial validation %.4f / %.4f",
                 initial_digest[:16], initial_validation["accuracy"], initial_validation["loss"])

    summary = {
        "experiment_name": name,
        "experiment_type": "smoke_test" if smoke_test else "formal",
        "experiment_status": "running",
        "run_id": directory.name,
        "seed": config.seed,
        "partition_type": config.partition_type,
        "num_clients": config.num_clients,
        "shards_per_client": config.shards_per_client,
        "client_fraction": config.client_fraction,
        "local_epochs": config.local_epochs,
        "communication_rounds": config.communication_rounds,
        "completed_rounds": 0,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "optimizer": "SGD",
        "criterion": "CrossEntropyLoss",
        "model_name": type(server.model).__name__,
        "model_parameters": parameters,
        "initial_global_state_sha256": initial_digest,
        "final_global_state_sha256": initial_digest,
        "training_subset_indices_sha256": index_digest(get_original_indices(train)),
        "partition_indices_sha256": _partition_digest(partitions),
        "mean_client_classes": partition_summary["mean_client_classes"],
        "mean_total_variation_distance": partition_summary["mean_total_variation_distance"],
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "train_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "total_processed_samples": 0,
        "total_optimizer_steps": 0,
        "final_train_accuracy": None,
        "final_train_loss": None,
        "final_validation_accuracy": None,
        "final_validation_loss": None,
        "test_accuracy": None,
        "test_loss": None,
        "target_accuracy": config.target_accuracy,
        "target_reached_round": None,
        "total_training_time_seconds": 0.0,
        "total_aggregation_time_seconds": 0.0,
        "model_path": None,
        "smoke_test": smoke_test,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    history_fields = ["round", "participating_clients", "train_samples", "processed_samples",
                      "optimizer_steps", "train_accuracy", "train_loss", "validation_accuracy",
                      "validation_loss", "local_training_time_seconds", "aggregation_time_seconds",
                      "validation_time_seconds", "round_time_seconds"]
    client_fields = ["round", "client_id", "num_samples", "processed_samples", "local_epochs",
                     "train_accuracy", "train_loss", "training_time_seconds",
                     "initial_global_state_sha256", "optimizer_steps"]

    history_rows = []
    total_aggregation_time = 0.0
    target_reached_round = None
    training_start = perf_counter()
    try:
        with (directory / "history.csv").open("w", encoding="utf-8", newline="") as history_file, \
                (directory / "client_history.csv").open("w", encoding="utf-8", newline="") as client_file:
            history_writer = csv.DictWriter(history_file, fieldnames=history_fields)
            history_writer.writeheader()
            client_writer = csv.DictWriter(client_file, fieldnames=client_fields)
            client_writer.writeheader()
            history_file.flush()
            client_file.flush()
            for round_id in range(1, config.communication_rounds + 1):
                round_start = perf_counter()
                server.begin_round(round_id, expected)
                global_state = server.get_global_parameters()
                results = []
                local_training_time = 0.0
                for client_id in sorted(clients):
                    try:
                        result = clients[client_id].train_local(global_state, round_id)
                    except Exception as exc:
                        raise RuntimeError(f"client {client_id} failed in round {round_id}: {exc}") from exc
                    server.receive_client_result(result)
                    results.append(result)
                    local_training_time += result.training_time_seconds
                    client_writer.writerow({
                        "round": round_id, "client_id": client_id,
                        "num_samples": result.num_samples,
                        "processed_samples": result.processed_samples,
                        "local_epochs": result.local_epochs,
                        "train_accuracy": result.train_accuracy,
                        "train_loss": result.train_loss,
                        "training_time_seconds": result.training_time_seconds,
                        "initial_global_state_sha256": result.global_state_sha256,
                        "optimizer_steps": result.optimizer_steps,
                    })
                    client_file.flush()
                aggregation_start = perf_counter()
                aggregation = server.aggregate_round()
                aggregation_time = perf_counter() - aggregation_start
                total_aggregation_time += aggregation_time
                validation_start = perf_counter()
                validation_metrics = server.evaluate_global(validation_loader)
                validation_time = perf_counter() - validation_start
                train_accuracy, train_loss = _weighted_local_metrics(results)
                row = {
                    "round": round_id,
                    "participating_clients": len(results),
                    "train_samples": sum(result.num_samples for result in results),
                    "processed_samples": sum(result.processed_samples for result in results),
                    "optimizer_steps": sum(result.optimizer_steps for result in results),
                    "train_accuracy": train_accuracy,
                    "train_loss": train_loss,
                    "validation_accuracy": validation_metrics["accuracy"],
                    "validation_loss": validation_metrics["loss"],
                    "local_training_time_seconds": local_training_time,
                    "aggregation_time_seconds": aggregation_time,
                    "validation_time_seconds": validation_time,
                    "round_time_seconds": perf_counter() - round_start,
                }
                history_writer.writerow(row)
                history_file.flush()
                history_rows.append(row)
                if target_reached_round is None and validation_metrics["accuracy"] >= config.target_accuracy:
                    target_reached_round = round_id
                logging.info("Round %02d/%d | Local %.4f %.4f | Validation %.4f %.4f | "
                             "Agg %.3fs | Round %.2fs | Global %s",
                             round_id, config.communication_rounds, train_accuracy, train_loss,
                             validation_metrics["accuracy"], validation_metrics["loss"],
                             aggregation_time, row["round_time_seconds"],
                             aggregation["final_global_state_sha256"][:12])
    except Exception as exc:
        _abort_open_round(server, str(exc))
        last_row = history_rows[-1] if history_rows else None
        summary.update({
            "experiment_status": "failed",
            "failed_stage": "training",
            "error": f"{type(exc).__name__}: {exc}",
            "completed_rounds": len(history_rows),
            "final_global_state_sha256": state_dict_digest(server.get_global_parameters()),
            "total_processed_samples": sum(row["processed_samples"] for row in history_rows),
            "total_optimizer_steps": sum(row["optimizer_steps"] for row in history_rows),
            "total_training_time_seconds": perf_counter() - training_start,
            "total_aggregation_time_seconds": total_aggregation_time,
            "final_train_accuracy": last_row["train_accuracy"] if last_row else None,
            "final_train_loss": last_row["train_loss"] if last_row else None,
            "final_validation_accuracy": last_row["validation_accuracy"] if last_row else None,
            "final_validation_loss": last_row["validation_loss"] if last_row else None,
            "target_reached_round": target_reached_round,
        })
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        logging.error("Federated training FAILED | %s | completed rounds %d | History kept in %s",
                      exc, len(history_rows), directory)
        raise

    training_time = perf_counter() - training_start
    last_row = history_rows[-1]
    summary.update({
        "experiment_status": "running",
        "completed_rounds": len(history_rows),
        "final_global_state_sha256": state_dict_digest(server.get_global_parameters()),
        "total_processed_samples": sum(row["processed_samples"] for row in history_rows),
        "total_optimizer_steps": sum(row["optimizer_steps"] for row in history_rows),
        "final_train_accuracy": last_row["train_accuracy"],
        "final_train_loss": last_row["train_loss"],
        "final_validation_accuracy": last_row["validation_accuracy"],
        "final_validation_loss": last_row["validation_loss"],
        "target_reached_round": target_reached_round,
        "total_training_time_seconds": training_time,
        "total_aggregation_time_seconds": total_aggregation_time,
    })
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    stage = "final_test"
    try:
        if not smoke_test:
            test_metrics = server.evaluate_global(test_loader)
            summary["test_accuracy"] = test_metrics["accuracy"]
            summary["test_loss"] = test_metrics["loss"]
            logging.info("Test | Loss %.6f | Accuracy %.2f%%", test_metrics["loss"],
                         100 * test_metrics["accuracy"])
        else:
            logging.info("Smoke test: independent test split is not evaluated")
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

        stage = "model_save"
        _save_and_verify_model(server.model, directory / "model.pt", device,
                               next(iter(validation_loader))[0])
        summary["model_path"] = "model.pt"
        summary["model_reload_verified"] = True

        stage = "plotting"
        _plot_history(directory / "history.csv", directory, PARTITION_NAMES[config.partition_type],
                      config.num_clients)

        stage = "convergence_analysis"
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        analysis = _analyze_convergence(directory / "history.csv", directory, summary)

        stage = "artifact_check"
        required = ("history.csv", "client_history.csv", "summary.json", "model.pt",
                    "accuracy.png", "loss.png", "analysis/convergence_summary.json",
                    "analysis/convergence_accuracy.png", "analysis/convergence_loss.png")
        missing = [name for name in required if not (directory / name).is_file()
                   or (directory / name).stat().st_size == 0]
        if missing:
            raise RuntimeError("Missing experiment artifacts: " + ", ".join(missing))

        summary["experiment_status"] = "completed"
        summary["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        logging.info("Convergence | target round %s | near-convergence round %s (confirmed %s) | "
                     "plateau %s | best validation %.2f%% (round %s)",
                     analysis["target_reached_epoch"], analysis["near_convergence_epoch"],
                     analysis["near_convergence_confirmed_epoch"], analysis["plateau_status"],
                     100 * analysis["best_validation_accuracy"],
                     analysis["best_validation_accuracy_epoch"])
        logging.info("Training time %.2fs | Aggregation %.2fs | Results: %s",
                     training_time, total_aggregation_time, directory)
        return summary
    except Exception as exc:
        summary["experiment_status"] = "failed"
        summary["failed_stage"] = stage
        summary["error"] = f"{type(exc).__name__}: {exc}"
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        logging.error("Federated postprocessing FAILED at %s | %s", stage, exc)
        raise


def run_framework_check(config):
    """Run one local-training round and verify Client/Server interaction without aggregation."""
    _check_client_fraction(config)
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
    mean_accuracy, mean_loss = _weighted_local_metrics(results)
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
        "mean_local_train_accuracy": mean_accuracy,
        "mean_local_train_loss": mean_loss,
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
                 "(client-local metrics, not federated performance)", mean_accuracy, mean_loss)
    logging.info("Global validation (not updated by this round) | Loss %.6f | Accuracy %.2f%%",
                 global_before["loss"], 100 * global_before["accuracy"])
    logging.info("Framework check %s | Training elapsed %.2fs",
                 "PASS" if passed else "FAIL", elapsed)
    logging.info("Results: %s", directory)
    if not passed:
        raise RuntimeError("Federated framework check failed; inspect framework_summary.json")
    return summary
