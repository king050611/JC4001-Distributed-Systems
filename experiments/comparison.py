"""V2.6 experiment comparison: unified results, contrast tables and figures.

This module only reads completed experiment files; it does not train models.
Epoch and Communication Round are kept distinct through *step_type.
"""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

from config import PROJECT_ROOT
from experiments.convergence import analyze_history, read_history

ACCURACY_THRESHOLDS = (0.80, 0.85, 0.90, 0.92, 0.95, 0.97)
TRAINING_STAGES = (10, 20, 30, 50, 75, 100)

UNIFIED_FIELDS = (
    "experiment_id", "experiment_group", "method", "partition_type", "num_clients",
    "step_type", "total_steps", "local_epochs", "seed",
    "final_validation_accuracy", "final_validation_loss", "final_test_accuracy",
    "final_test_loss", "target_reached_step", "near_convergence_step",
    "near_convergence_confirmed_step", "best_validation_accuracy",
    "best_validation_accuracy_step", "best_validation_loss", "best_validation_loss_step",
    "plateau_status", "total_processed_samples", "total_optimizer_steps",
    "total_training_time_seconds", "mean_total_variation_distance", "mean_client_classes",
    "source_run_id",
)

PAIR_DEFINITIONS = (
    ("Centralized vs IID-10", "E01", "E03"),
    ("Centralized vs Non-IID-10", "E01", "E05"),
    ("IID-10 vs Non-IID-10", "E03", "E05"),
    ("IID-5 vs IID-10", "E02", "E03"),
    ("IID-10 vs IID-20", "E03", "E04"),
    ("IID-5 vs IID-20", "E02", "E04"),
    ("Extended: Centralized vs IID-10", "C01", "C02"),
    ("Extended: Centralized vs Non-IID-10", "C01", "C03"),
    ("Extended: IID-10 vs Non-IID-10", "C02", "C03"),
    ("IID-10: 30 rounds vs 100 rounds", "E03", "C02"),
    ("Non-IID-10: 30 rounds vs 100 rounds", "E05", "C03"),
)


def _safe_float(value):
    number = float(value)
    return number if math.isfinite(number) else None


def load_step_table(run_dir, method):
    """Per-step validation/local metrics plus cumulative samples and time."""
    run_dir = Path(run_dir)
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    step_key = "epoch" if method == "centralized" else "round"
    time_key = "epoch_time_seconds" if method == "centralized" else "round_time_seconds"
    sample_key = "train_samples" if method == "centralized" else "processed_samples"
    table = []
    cumulative_samples = 0.0
    cumulative_time = 0.0
    for row in rows:
        samples = int(row[sample_key])
        seconds = float(row[time_key])
        cumulative_samples += samples
        cumulative_time += seconds
        table.append({
            "step": int(row[step_key]),
            "step_type": "epoch" if method == "centralized" else "round",
            "train_accuracy": float(row["train_accuracy"]),
            "train_loss": float(row["train_loss"]),
            "validation_accuracy": float(row["validation_accuracy"]),
            "validation_loss": float(row["validation_loss"]),
            "processed_samples": samples,
            "cumulative_processed_samples": cumulative_samples,
            "cumulative_time_seconds": cumulative_time,
        })
    return table


def build_result(experiment_id, experiment_group, method, run_dir):
    """Read one completed run and return the unified comparison record."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    step_type = "epoch" if method == "centralized" else "round"
    step_key = "epoch" if method == "centralized" else "round"
    time_key = "epoch_time_seconds" if method == "centralized" else "round_time_seconds"
    records = read_history(run_dir / "history.csv", step_key=step_key, time_key=time_key)
    target_accuracy = float(summary.get("target_accuracy", 0.95))
    analysis = analyze_history(records, target_accuracy=target_accuracy,
                               step_label="Epoch" if method == "centralized" else "Round")
    step_table = load_step_table(run_dir, method)
    total_processed = int(step_table[-1]["cumulative_processed_samples"])
    derived_fields = []
    if method == "centralized":
        batch_size = int(summary["batch_size"])
        total_optimizer_steps = sum(math.ceil(row["processed_samples"] / batch_size) for row in step_table)
        derived_fields = ["total_processed_samples", "total_optimizer_steps"]
    else:
        total_optimizer_steps = int(summary["total_optimizer_steps"])

    result = {
        "experiment_id": experiment_id,
        "experiment_group": experiment_group,
        "method": method,
        "partition_type": "centralized" if method == "centralized" else summary["partition_type"],
        "num_clients": None if method == "centralized" else int(summary["num_clients"]),
        "step_type": step_type,
        "total_steps": len(records),
        "local_epochs": None if method == "centralized" else summary.get("local_epochs"),
        "seed": summary["seed"],
        "final_validation_accuracy": float(summary["final_validation_accuracy"]),
        "final_validation_loss": float(summary["final_validation_loss"]),
        "final_test_accuracy": summary.get("test_accuracy"),
        "final_test_loss": summary.get("test_loss"),
        "target_reached_step": analysis["target_reached_epoch"],
        "near_convergence_step": analysis["near_convergence_epoch"],
        "near_convergence_confirmed_step": analysis["near_convergence_confirmed_epoch"],
        "best_validation_accuracy": analysis["best_validation_accuracy"],
        "best_validation_accuracy_step": analysis["best_validation_accuracy_epoch"],
        "best_validation_loss": analysis["best_validation_loss"],
        "best_validation_loss_step": analysis["best_validation_loss_epoch"],
        "plateau_status": analysis["plateau_status"],
        "total_processed_samples": total_processed,
        "total_optimizer_steps": total_optimizer_steps,
        "total_training_time_seconds": float(summary["total_training_time_seconds"]),
        "mean_total_variation_distance": summary.get("mean_total_variation_distance"),
        "mean_client_classes": summary.get("mean_client_classes"),
        "source_run_id": summary.get("run_id", run_dir.name),
        # Extra context fields (not part of the minimum unified schema).
        "final_train_accuracy": summary.get("final_train_accuracy"),
        "final_train_loss": summary.get("final_train_loss"),
        "target_reached_time_seconds": analysis["target_reached_time_seconds"],
        "near_convergence_time_seconds": analysis["near_convergence_time_seconds"],
        "plateau_start_step": analysis["plateau_start_epoch"],
        "overfitting_detected": analysis["overfitting_detected"],
        "derived_fields": derived_fields,
        "run_directory": str(run_dir.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
        if str(run_dir.resolve()).startswith(str(PROJECT_ROOT.resolve())) else str(run_dir),
    }
    return result


def accuracy_thresholds(step_table, thresholds=ACCURACY_THRESHOLDS):
    """First step reaching each common validation accuracy threshold (null if never)."""
    rows = []
    for threshold in thresholds:
        hit = next((row for row in step_table if row["validation_accuracy"] >= threshold), None)
        rows.append({
            "threshold": threshold,
            "reached": hit is not None,
            "step": hit["step"] if hit else None,
            "step_type": step_table[0]["step_type"] if step_table else None,
            "processed_samples": int(hit["cumulative_processed_samples"]) if hit else None,
            "elapsed_seconds": hit["cumulative_time_seconds"] if hit else None,
        })
    return rows


def training_stage_rows(step_table, stages=TRAINING_STAGES):
    """Validation metrics at fixed stages and changes versus the previous stage."""
    by_step = {row["step"]: row for row in step_table}
    output = []
    previous = None
    for stage in stages:
        row = by_step.get(stage)
        if row is None:
            continue
        accuracy_change = None if previous is None else (row["validation_accuracy"] - previous[0]) * 100
        loss_change = None if previous is None else row["validation_loss"] - previous[1]
        output.append({
            "step": stage,
            "step_type": row["step_type"],
            "validation_accuracy": row["validation_accuracy"],
            "validation_loss": row["validation_loss"],
            "cumulative_processed_samples": int(row["cumulative_processed_samples"]),
            "cumulative_time_seconds": row["cumulative_time_seconds"],
            "accuracy_change_from_previous_stage_pp": accuracy_change,
            "validation_loss_change_from_previous_stage": loss_change,
        })
        previous = (row["validation_accuracy"], row["validation_loss"])
    return output


def _difference(left, right):
    if left is None or right is None:
        return None
    return left - right


def compute_differences(results):
    """Pairwise performance differences; accuracy differences use percentage points."""
    differences = []
    for label, left_id, right_id in PAIR_DEFINITIONS:
        if left_id not in results or right_id not in results:
            continue
        left = results[left_id]
        right = results[right_id]
        test_accuracy = _difference(left["final_test_accuracy"], right["final_test_accuracy"])
        validation_accuracy = _difference(left["final_validation_accuracy"],
                                          right["final_validation_accuracy"])
        differences.append({
            "comparison": label,
            "left": left_id,
            "right": right_id,
            "definition": "left minus right; accuracy differences are in percentage points",
            "final_test_accuracy_difference_pp": None if test_accuracy is None else test_accuracy * 100,
            "final_validation_accuracy_difference_pp": None if validation_accuracy is None else validation_accuracy * 100,
            "final_test_loss_difference": _difference(left["final_test_loss"], right["final_test_loss"]),
            "final_validation_loss_difference": _difference(left["final_validation_loss"],
                                                             right["final_validation_loss"]),
            "training_time_difference_seconds": left["total_training_time_seconds"] - right["total_training_time_seconds"],
            "near_convergence_step_difference": _difference(left["near_convergence_step"], right["near_convergence_step"]),
            "target_reached_step_difference": _difference(left["target_reached_step"], right["target_reached_step"]),
        })
    return differences


def _write_rows(path, fieldnames, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


FIXED_SUMMARY_FIELDS = (
    "experiment_id", "method", "clients", "distribution", "total_steps",
    "final_validation_accuracy", "final_validation_loss", "final_test_accuracy",
    "final_test_loss", "target_reached_step", "near_convergence_step",
    "near_convergence_confirmed_step", "best_validation_accuracy",
    "best_validation_accuracy_step", "plateau_status", "total_training_time_seconds",
    "total_processed_samples", "total_optimizer_steps", "source_run_id",
)

EXTENDED_SUMMARY_FIELDS = (
    "experiment_id", "method", "steps", "final_validation_accuracy",
    "final_validation_loss", "final_test_accuracy", "final_test_loss",
    "best_validation_accuracy", "best_validation_accuracy_step", "target_reached_step",
    "near_convergence_step", "near_convergence_confirmed_step", "plateau_status",
    "total_processed_samples", "total_optimizer_steps", "total_training_time_seconds",
    "source_run_id",
)


def _fixed_row(result):
    row = dict(result)
    row["clients"] = result["num_clients"]
    row["distribution"] = ("Centralized" if result["method"] == "centralized"
                           else result["partition_type"])
    return row


def _extended_row(result):
    row = dict(result)
    row["steps"] = result["total_steps"]
    return row


def _experiment_colors():
    from matplotlib import colormaps

    cmap = colormaps["tab10"]
    order = ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "C01", "C02", "C03")
    return {experiment_id: cmap(index) for index, experiment_id in enumerate(order)}


def _save_figure(figure, path):
    figure.savefig(path, dpi=150)


def generate_figures(output_dir, results, step_tables):
    """Write the V2.6 comparison figures; all data come from real result files."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figures_dir = Path(output_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = _experiment_colors()
    created = []

    def line_figure(name, title, ylabel, series, xlabel="Communication Round"):
        figure = Figure(figsize=(9, 5), layout="constrained")
        axis = figure.subplots()
        for label, xs, ys, color, style in series:
            axis.plot(xs, ys, label=label, color=color, **style)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        _save_figure(figure, figures_dir / name)
        created.append(name)

    client_ids = [("E02", "IID-5"), ("E03", "IID-10"), ("E04", "IID-20")]
    present = [(eid, label) for eid, label in client_ids if eid in step_tables]
    if present:
        for metric, name, title, ylabel in (
                ("train_accuracy", "client_count_training_accuracy.png",
                 "Effect of Client Count on Local Training Accuracy (IID)",
                 "Sample-weighted Local Training Accuracy"),
                ("train_loss", "client_count_training_loss.png",
                 "Effect of Client Count on Local Training Loss (IID)",
                 "Sample-weighted Local Training Loss"),
                ("validation_accuracy", "client_count_validation_accuracy.png",
                 "Effect of Client Count on Global Validation Accuracy (IID)",
                 "Global Validation Accuracy")):
            series = [(label, [row["step"] for row in step_tables[eid]],
                       [row[metric] for row in step_tables[eid]], colors[eid],
                       {"marker": "o", "markersize": 3}) for eid, label in present]
            line_figure(name, title, ylabel, series)

    if "E03" in step_tables and "E05" in step_tables:
        for metric, name, title, ylabel in (
                ("accuracy", "iid_vs_non_iid_accuracy.png",
                 "IID vs Non-IID: Local Training and Global Validation Accuracy (10 Clients)",
                 "Accuracy"),
                ("loss", "iid_vs_non_iid_loss.png",
                 "IID vs Non-IID: Local Training and Global Validation Loss (10 Clients)", "Loss")):
            series = []
            for eid, label in (("E03", "IID-10"), ("E05", "Non-IID-10")):
                rows = step_tables[eid]
                series.append((f"{label} local training {metric}", [row["step"] for row in rows],
                               [row[f"train_{metric}"] for row in rows], colors[eid],
                               {"linestyle": "--", "marker": "o", "markersize": 2.5}))
                series.append((f"{label} global validation {metric}", [row["step"] for row in rows],
                               [row[f"validation_{metric}"] for row in rows], colors[eid],
                               {"linestyle": "-", "marker": "o", "markersize": 2.5}))
            line_figure(name, title, ylabel, series)

    fixed_ids = ["E01", "E02", "E03", "E04", "E05", "E06", "E07"]
    if all(eid in results for eid in fixed_ids):
        labels = ["E01\nCentralized", "E02\nIID-5", "E03\nIID-10", "E04\nIID-20",
                  "E05\nNon-IID-10", "E06\nNon-IID-5", "E07\nNon-IID-20"]
        values = [100 * results[eid]["final_test_accuracy"] for eid in fixed_ids]
        figure = Figure(figsize=(9, 5), layout="constrained")
        axis = figure.subplots()
        bars = axis.bar(range(len(fixed_ids)), values, color=[colors[eid] for eid in fixed_ids])
        axis.set(title="Fixed-Budget Final Test Accuracy (30 Epochs / Rounds)",
                 xlabel="Experiment", ylabel="Final Test Accuracy (%)")
        axis.set_xticks(range(len(fixed_ids)), labels)
        axis.set_ylim(max(0, min(values) - 5), 100)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                      f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        _save_figure(figure, figures_dir / "fixed_budget_test_accuracy.png")
        created.append("fixed_budget_test_accuracy.png")

    if all(eid in step_tables for eid in ("E01", "E03", "E05")):
        series = []
        for eid, label in (("E01", "Centralized"), ("E03", "IID-10 FedAvg"),
                           ("E05", "Non-IID-10 FedAvg")):
            rows = step_tables[eid]
            series.append((label, [row["cumulative_processed_samples"] for row in rows],
                           [row["validation_accuracy"] for row in rows], colors[eid],
                           {"marker": "o", "markersize": 3}))
        line_figure("centralized_vs_federated_convergence.png",
                    "Validation Accuracy by Processed Training Samples",
                    "Global Validation Accuracy", series,
                    xlabel="Cumulative Processed Training Samples")

    if all(eid in step_tables for eid in ("C01", "C02", "C03")):
        for metric, name, title in (
                ("validation_accuracy", "extended_training_accuracy.png",
                 "Extended Training (100 Steps): Validation Accuracy"),
                ("validation_loss", "extended_training_loss.png",
                 "Extended Training (100 Steps): Validation Loss")):
            series = []
            for eid, label in (("C01", "Centralized (Epochs)"), ("C02", "IID-10 FedAvg (Rounds)"),
                               ("C03", "Non-IID-10 FedAvg (Rounds)")):
                rows = step_tables[eid]
                series.append((label, [row["step"] for row in rows],
                               [row[metric] for row in rows], colors[eid],
                               {"marker": "o", "markersize": 2.5}))
            line_figure(name, title, "Validation " + ("Accuracy" if metric == "validation_accuracy" else "Loss"),
                        series, xlabel="Step (Epoch for Centralized, Round for Federated)")

    if all(eid in step_tables for eid in ("C01", "C02", "C03")):
        threshold_tables = {eid: accuracy_thresholds(step_tables[eid]) for eid in ("C01", "C02", "C03")}
        thresholds = list(ACCURACY_THRESHOLDS)
        x_positions = range(len(thresholds))
        width = 0.25
        figure = Figure(figsize=(10, 5.2), layout="constrained")
        axis = figure.subplots()
        experiment_labels = (("C01", "Centralized"), ("C02", "IID-10"), ("C03", "Non-IID-10"))
        for offset, (eid, label) in enumerate(experiment_labels):
            positions = [x + (offset - 1) * width for x in x_positions]
            heights = [row["step"] if row["reached"] else float("nan") for row in threshold_tables[eid]]
            axis.bar(positions, heights, width=width, label=label, color=colors[eid])
            for x, row in zip(positions, threshold_tables[eid]):
                if row["reached"]:
                    axis.text(x, row["step"] + 1.5, str(row["step"]), ha="center", fontsize=7)
                else:
                    axis.text(x, 1.5, "Not\nReached", ha="center", fontsize=6)
        axis.set(title="Steps to Reach Common Validation Accuracy Thresholds (Extended Runs)",
                 xlabel="Validation Accuracy Threshold",
                 ylabel="Steps to Threshold (Epoch / Round)")
        axis.set_xticks(list(x_positions), [f"{int(t * 100)}%" for t in thresholds])
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
        _save_figure(figure, figures_dir / "time_to_target_accuracy.png")
        created.append("time_to_target_accuracy.png")

    if all(eid in results for eid in fixed_ids):
        figure = Figure(figsize=(11, 5.5), layout="constrained")
        axes = figure.subplots(1, 3)
        names = fixed_ids
        times = [results[eid]["total_training_time_seconds"] for eid in names]
        samples = [results[eid]["total_processed_samples"] for eid in names]
        steps = [results[eid]["total_optimizer_steps"] for eid in names]
        for axis, values, title in zip(axes, (times, samples, steps),
                                        ("Training Time (s)", "Processed Samples", "Optimizer Steps")):
            axis.bar(range(len(names)), values, color=[colors[eid] for eid in names])
            axis.set(title=title, ylabel=title)
            axis.set_xticks(range(len(names)), names, rotation=45, fontsize=7)
            axis.grid(axis="y", alpha=0.25)
        figure.suptitle("Training Cost Comparison (Fixed Budget, Single-Machine Sequential Simulation)",
                        fontsize=12)
        _save_figure(figure, figures_dir / "training_cost_comparison.png")
        created.append("training_cost_comparison.png")

    return created


def write_comparison_outputs(entries, output_dir):
    """entries: list of dicts with experiment_id, experiment_group, method, run_dir.

    Writes the fixed/extended summaries, thresholds, budget stages, unified comparison
    CSV, comparison_summary.json and figures. Returns the summary dictionary.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    step_tables = {}
    for entry in entries:
        experiment_id = entry["experiment_id"]
        result = build_result(experiment_id, entry["experiment_group"], entry["method"], entry["run_dir"])
        results[experiment_id] = result
        step_tables[experiment_id] = load_step_table(entry["run_dir"], entry["method"])

    fixed_results = [results[eid] for eid in
                     ("E01", "E02", "E03", "E04", "E05", "E06", "E07") if eid in results]
    extended_results = [results[eid] for eid in ("C01", "C02", "C03") if eid in results]

    _write_rows(output_dir / "fixed_budget_summary.csv", FIXED_SUMMARY_FIELDS,
                [_fixed_row(result) for result in fixed_results])
    _write_rows(output_dir / "extended_training_summary.csv", EXTENDED_SUMMARY_FIELDS,
                [_extended_row(result) for result in extended_results])
    _write_rows(output_dir / "convergence_comparison.csv", UNIFIED_FIELDS,
                [results[eid] for eid in results])

    threshold_rows = []
    for eid, result in results.items():
        for row in accuracy_thresholds(step_tables[eid]):
            threshold_rows.append({"experiment_id": eid, "experiment_group": result["experiment_group"],
                                   "threshold": row["threshold"], "reached": row["reached"],
                                   "step": row["step"], "step_type": row["step_type"],
                                   "processed_samples": row["processed_samples"],
                                   "elapsed_seconds": row["elapsed_seconds"]})
    threshold_fields = ("experiment_id", "experiment_group", "threshold", "reached", "step",
                        "step_type", "processed_samples", "elapsed_seconds")
    _write_rows(output_dir / "accuracy_thresholds.csv", threshold_fields, threshold_rows)

    stage_rows = []
    for eid, result in results.items():
        for row in training_stage_rows(step_tables[eid]):
            stage_rows.append({"experiment_id": eid, "experiment_group": result["experiment_group"], **row})
    stage_fields = ("experiment_id", "experiment_group", "step", "step_type", "validation_accuracy",
                    "validation_loss", "cumulative_processed_samples", "cumulative_time_seconds",
                    "accuracy_change_from_previous_stage_pp",
                    "validation_loss_change_from_previous_stage")
    _write_rows(output_dir / "training_budget_comparison.csv", stage_fields, stage_rows)

    figures = generate_figures(output_dir, results, step_tables)
    differences = compute_differences(results)
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "experiment_ids": list(results),
        "experiments": results,
        "differences": differences,
        "threshold_definitions": list(ACCURACY_THRESHOLDS),
        "stage_definitions": list(TRAINING_STAGES),
        "figures": figures,
        "derived_fields": {eid: result["derived_fields"] for eid, result in results.items()
                           if result["derived_fields"]},
        "notes": [
            "Accuracy differences are in percentage points (left minus right).",
            "total_processed_samples and total_optimizer_steps are derived for centralized runs "
            "from recorded per-epoch train_samples and batch_size; federated values are recorded.",
            "Training times are single-machine sequential simulation measurements, not distributed "
            "or parallel performance.",
            "Near-convergence uses 99% of each run's own best validation accuracy; cross-experiment "
            "comparisons use the common thresholds in accuracy_thresholds.csv.",
            "Local training accuracy is a sample-weighted average over client-local models and is "
            "not a global model metric.",
        ],
    }
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Regenerate comparison outputs from a manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    from experiments.run_experiments import validate_artifact_hashes

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Comparison output directory must be empty")
    entries = []
    seen = set()
    for record in manifest["experiments"]:
        experiment_id = record["experiment_id"]
        if experiment_id in seen:
            raise ValueError(f"Duplicate experiment ID in manifest: {experiment_id}")
        seen.add(experiment_id)
        if record.get("status") != "completed":
            continue
        run_dir = PROJECT_ROOT / record["run_directory"]
        analysis_dir = PROJECT_ROOT / record["analysis_directory"]
        problems = validate_artifact_hashes(record.get("artifacts"), run_dir, analysis_dir)
        if problems:
            raise ValueError(f"{experiment_id}: " + "; ".join(problems))
        entries.append({"experiment_id": record["experiment_id"],
                        "experiment_group": record["experiment_spec"]["group"],
                        "method": record["experiment_spec"]["method"],
                        "run_dir": run_dir})
    write_comparison_outputs(entries, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
