"""Train and record a centralized MNIST baseline."""

import csv
from datetime import datetime
import json
import logging
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import torch
from torch import nn

from config import Config, PROJECT_ROOT, initialize_runtime
from src.dataset import create_dataloader, load_mnist, split_train_validation
from src.model import MNISTMLP
from src.trainer import evaluate, train_one_epoch


def _plot_history(directory):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    with (directory / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in rows]
    for metric in ("accuracy", "loss"):
        figure = Figure(figsize=(8, 4.5), layout="constrained")
        axis = figure.subplots()
        for split, label in (("train", "Training"), ("validation", "Validation")):
            values = [float(row[f"{split}_{metric}"]) for row in rows]
            axis.plot(epochs, values, marker="o", markersize=4, label=f"{label} {metric.title()}")
        axis.set(title=f"Centralized MNIST {metric.title()}", xlabel="Epoch", ylabel=metric.title())
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(directory / f"{metric}.png", dpi=150)


def _save_and_verify(model, path, device, inputs):
    torch.save(model.state_dict(), path)
    restored = MNISTMLP().to(device).eval()
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    state = restored.state_dict()
    if any(not torch.equal(value, state[key]) for key, value in model.state_dict().items()):
        raise RuntimeError("Saved model parameters differ from the final model")
    with torch.inference_mode():
        inputs = inputs.to(device)
        if not torch.equal(model.eval()(inputs), restored(inputs)):
            raise RuntimeError("Reloaded model predictions differ")


def run_centralized(config: Config):
    device = initialize_runtime(config)
    original, test = load_mnist(PROJECT_ROOT / config.data_dir, download=config.download)
    train, validation = split_train_validation(original, config.validation_ratio, config.seed)
    train_loader = create_dataloader(train, config.batch_size, shuffle=True, seed=config.seed)
    validation_loader = create_dataloader(validation, config.batch_size, seed=config.seed)

    model = MNISTMLP().to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    epochs = config.centralized_epochs
    smoke = epochs == 1
    name = "Centralized Smoke Test" if smoke else "Centralized Learning Baseline"
    root = PROJECT_ROOT / config.results_dir / "centralized"
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"run_{datetime.now():%Y%m%d_%H%M%S}_seed{config.seed}_"
    directory = Path(tempfile.mkdtemp(dir=root, prefix=prefix))
    logging.info("JC4001 Distributed Systems | %s | %s", name, directory.name)
    logging.info("Device %s | Model parameters %d | Train/validation/test %d/%d/%d",
                 device, parameters, len(train), len(validation), len(test))
    logging.info("Epochs %d | Batch size %d | Learning rate %g | Seed %d",
                 epochs, config.batch_size, config.learning_rate, config.seed)

    first_target = None
    initial = [p.detach().clone() for p in model.parameters()]
    start = perf_counter()
    with (directory / "history.csv").open("x", newline="", encoding="utf-8") as file:
        for epoch in range(1, epochs + 1):
            epoch_start = perf_counter()
            training = train_one_epoch(model, train_loader, optimizer, criterion, device)
            valid = evaluate(model, validation_loader, criterion, device)
            if first_target is None and valid["accuracy"] >= config.target_accuracy:
                first_target = epoch
            row = {
                "epoch": epoch,
                "train_loss": training["loss"], "train_accuracy": training["accuracy"],
                "validation_loss": valid["loss"], "validation_accuracy": valid["accuracy"],
                "train_samples": training["num_samples"], "validation_samples": valid["num_samples"],
                "epoch_time_seconds": perf_counter() - epoch_start,
            }
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            logging.info("Epoch %02d/%d | Train %.6f %.2f%% | Val %.6f %.2f%% | %.2fs",
                         epoch, epochs, training["loss"], 100 * training["accuracy"],
                         valid["loss"], 100 * valid["accuracy"], row["epoch_time_seconds"])
    elapsed = perf_counter() - start
    if all(torch.equal(before, after) for before, after in zip(initial, model.parameters())):
        raise RuntimeError("Model parameters did not change during training")

    # 训练阶段结束后先写 running 摘要，后处理全部成功后才标记 completed。
    summary = {
        "experiment_name": name, "experiment_type": "smoke_test" if smoke else "formal",
        "experiment_status": "running", "run_id": directory.name, "seed": config.seed,
        "device": device, "requested_device": config.device,
        "python_version": platform.python_version(), "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "model_name": type(model).__name__, "model_parameters": parameters,
        "optimizer": type(optimizer).__name__, "criterion": type(criterion).__name__,
        "learning_rate": config.learning_rate, "batch_size": config.batch_size, "epochs": epochs,
        "validation_ratio": config.validation_ratio, "target_accuracy": config.target_accuracy,
        "train_samples": training["num_samples"], "validation_samples": valid["num_samples"],
        "test_samples": len(test), "test_samples_evaluated": 0,
        "final_train_loss": training["loss"], "final_train_accuracy": training["accuracy"],
        "final_validation_loss": valid["loss"], "final_validation_accuracy": valid["accuracy"],
        "test_loss": None, "test_accuracy": None,
        "target_reached_epoch": first_target, "total_training_time_seconds": elapsed,
        "model_path": None, "smoke_test": smoke,
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    stage = "final_test"
    try:
        if not smoke:
            test_loader = create_dataloader(test, config.batch_size, seed=config.seed)
            final_test = evaluate(model, test_loader, criterion, device)
            if final_test["num_samples"] != len(test):
                raise RuntimeError("Incomplete test set evaluation")
            summary["test_loss"] = final_test["loss"]
            summary["test_accuracy"] = final_test["accuracy"]
            summary["test_samples_evaluated"] = final_test["num_samples"]
            logging.info("Test loss %.6f | Test accuracy %.2f%%", final_test["loss"], 100 * final_test["accuracy"])

        stage = "model_save"
        _save_and_verify(model, directory / "model.pt", device, next(iter(validation_loader))[0])
        summary["model_path"] = "model.pt"
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

        stage = "plotting"
        _plot_history(directory)

        stage = "convergence_analysis"
        from experiments.convergence import analyze_experiment, read_history, save_analysis

        records = read_history(directory / "history.csv", step_key="epoch", time_key="epoch_time_seconds")
        analysis = analyze_experiment(records, summary, run_id=summary["run_id"], step_label="Epoch")
        save_analysis(records, analysis, directory / "analysis")

        stage = "artifact_check"
        required = ("history.csv", "summary.json", "model.pt", "accuracy.png", "loss.png",
                    "analysis/convergence_summary.json", "analysis/convergence_accuracy.png",
                    "analysis/convergence_loss.png")
        missing = [name for name in required if not (directory / name).is_file()
                   or (directory / name).stat().st_size == 0]
        if missing:
            raise RuntimeError("Missing experiment artifacts: " + ", ".join(missing))

        summary["experiment_status"] = "completed"
        summary["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        logging.info("Validation target %.2f%% first reached: %s | Training %.2fs | Results: %s",
                     100 * config.target_accuracy, first_target or "Not reached", elapsed, directory)
        return summary
    except Exception as exc:
        summary["experiment_status"] = "failed"
        summary["failed_stage"] = stage
        summary["error"] = f"{type(exc).__name__}: {exc}"
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        logging.error("Centralized postprocessing FAILED at %s | %s", stage, exc)
        raise
