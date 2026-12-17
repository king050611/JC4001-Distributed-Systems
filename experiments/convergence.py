"""训练历史收敛分析：目标达成、趋近收敛、平台期与过拟合指标。

模块只读取逐轮历史记录和实验摘要，不依赖模型、训练器、客户端、服务端或 FedAvg
实现。判断逻辑与阈值对集中式 Epoch 和联邦 Communication Round 通用，调用方通过
step_label 说明当前步长的含义。
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

DEFAULT_TARGET_ACCURACY = 0.95
DEFAULT_NEAR_CONVERGENCE_PATIENCE = 3
DEFAULT_PLATEAU_WINDOW_SIZE = 5
DEFAULT_ACCURACY_TOLERANCE = 0.002
DEFAULT_RELATIVE_LOSS_TOLERANCE = 0.02
DEFAULT_OVERFITTING_PATIENCE = 3
DERIVED_METRICS = ("train_loss", "train_accuracy", "validation_loss", "validation_accuracy")
EPSILON = 1e-12

DEFAULT_LIMITATIONS = [
    "Only one training run and one random seed are available, so run-to-run variance is unknown.",
    "Near-convergence is defined from 99% of this run's own best validation accuracy and describes "
    "within-run behaviour; cross-experiment comparisons should use the fixed target accuracy.",
    "Plateau detection depends on fixed tolerances (absolute accuracy spread and relative loss "
    "spread); a not-confirmed result means the criteria were not met, not that learning stopped.",
    "Overfitting is inferred from three consecutive steps of falling training loss with rising "
    "validation loss, or rising training accuracy with falling validation accuracy; single-step "
    "fluctuations are not treated as overfitting.",
    "Validation metrics come from a 6,000-sample split and can move by a few tenths of a "
    "percentage point between epochs without a real change in model quality.",
    "Test accuracy is read from the frozen experiment summary and is never used to select a best "
    "epoch or a convergence point.",
]


def _step_number(value, position):
    if type(value) is int:
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise ValueError(f"record {position}: step must be an integer")


def _finite_number(value, key, step):
    if isinstance(value, bool):
        raise ValueError(f"step {step}: {key} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"step {step}: {key} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"step {step}: {key} must be a finite number")
    return number


def validate_history(records):
    """检查步数连续唯一、指标有限且合法，返回带累计耗时的规范化记录。"""
    if not records:
        raise ValueError("History must contain at least one record")
    normalized = []
    steps = []
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {position}: must be a mapping of metric names to values")
        step = _step_number(record.get("step"), position)
        steps.append(step)
        values = {}
        for key in DERIVED_METRICS:
            if key not in record:
                raise ValueError(f"step {step}: missing {key}")
            value = _finite_number(record[key], key, step)
            if key.endswith("_accuracy") and not 0 <= value <= 1:
                raise ValueError(f"step {step}: {key} must be in [0, 1]")
            if key.endswith("_loss") and value < 0:
                raise ValueError(f"step {step}: {key} must not be negative")
            values[key] = value
        time_value = record.get("step_time_seconds")
        step_time = None if time_value is None else _finite_number(time_value, "step_time_seconds", step)
        if step_time is not None and step_time < 0:
            raise ValueError(f"step {step}: step_time_seconds must not be negative")
        normalized.append({"step": step, **values, "step_time_seconds": step_time})

    if len(set(steps)) != len(steps):
        duplicate = next(step for step in steps if steps.count(step) > 1)
        raise ValueError(f"step numbers must be unique; duplicate step {duplicate} found")
    if steps != list(range(1, len(steps) + 1)):
        raise ValueError("step numbers must be consecutive from 1; missing or out-of-order step found")

    complete_times = all(item["step_time_seconds"] is not None for item in normalized)
    elapsed = 0.0
    for item in normalized:
        if complete_times:
            elapsed += item["step_time_seconds"]
            item["cumulative_time_seconds"] = elapsed
        else:
            item["cumulative_time_seconds"] = None
    return normalized


def read_history(path, *, step_key="epoch", time_key="epoch_time_seconds"):
    """读取逐轮历史 CSV，返回规范化记录。列名可按集中式 Epoch 或联邦 Round 调整。"""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"History file has no records: {path}")
    fields = set(rows[0])
    missing = sorted({step_key, *DERIVED_METRICS} - fields)
    if missing:
        raise ValueError("History file is missing columns: " + ", ".join(missing))
    records = []
    for row in rows:
        record = {"step": row[step_key], **{key: row[key] for key in DERIVED_METRICS}}
        if time_key in fields:
            record["step_time_seconds"] = row[time_key]
        records.append(record)
    return validate_history(records)


def _detect_near_convergence(records, threshold, patience):
    """返回首个满足连续 patience 步达到阈值的窗口起点与确认点。"""
    run_start = None
    for index, record in enumerate(records):
        if record["validation_accuracy"] >= threshold:
            if run_start is None:
                run_start = index
            if index - run_start + 1 >= patience:
                return run_start, index
        else:
            run_start = None
    return None


def _detect_plateau(records, window_size, accuracy_tolerance, relative_loss_tolerance):
    accuracy = [record["validation_accuracy"] for record in records]
    loss = [record["validation_loss"] for record in records]
    result = {
        "status": "Not Confirmed",
        "candidate_start_epoch": None,
        "candidate_end_epoch": None,
        "start_epoch": None,
        "confirmed_epoch": None,
        "validation_accuracy": None,
        "validation_loss": None,
        "accuracy_spread": None,
        "relative_loss_spread": None,
        "followup_validation_accuracy_change": None,
        "followup_validation_loss_change": None,
        "reason": None,
    }
    if len(records) < window_size:
        result["reason"] = (f"History contains {len(records)} steps, fewer than the "
                            f"{window_size}-step plateau window.")
        return result

    first_candidate = None
    for start in range(len(records) - window_size + 1):
        end = start + window_size - 1
        accuracy_window = accuracy[start:end + 1]
        loss_window = loss[start:end + 1]
        accuracy_spread = max(accuracy_window) - min(accuracy_window)
        mean_loss = statistics.fmean(loss_window)
        relative_spread = (max(loss_window) - min(loss_window)) / max(mean_loss, EPSILON)
        if accuracy_spread > accuracy_tolerance or relative_spread > relative_loss_tolerance:
            continue

        if first_candidate is None:
            first_candidate = {"start": start, "end": end}
            result["candidate_start_epoch"] = records[start]["step"]
            result["candidate_end_epoch"] = records[end]["step"]
        if end == len(records) - 1:
            # 窗口一直延伸到实验结束，缺少后续记录无法确认平台是否稳定。
            continue
        follow = range(end + 1, len(records))
        improved = any(
            accuracy[index] > max(accuracy_window) + accuracy_tolerance
            or loss[index] < min(loss_window) * (1 - relative_loss_tolerance)
            for index in follow)
        degraded = any(
            accuracy[index] < min(accuracy_window) - accuracy_tolerance
            or loss[index] > max(loss_window) * (1 + relative_loss_tolerance)
            for index in follow)
        if improved or degraded:
            continue

        result.update({
            "status": "Confirmed",
            "start_epoch": records[start]["step"],
            "confirmed_epoch": records[-1]["step"],
            "validation_accuracy": statistics.fmean(accuracy_window),
            "validation_loss": mean_loss,
            "accuracy_spread": accuracy_spread,
            "relative_loss_spread": relative_spread,
            "followup_validation_accuracy_change": accuracy[-1] - statistics.fmean(accuracy_window),
            "followup_validation_loss_change": loss[-1] - mean_loss,
            "reason": f"Window meets both tolerances and no later step improves accuracy by more "
                      f"than {accuracy_tolerance} or lowers loss by more than "
                      f"{relative_loss_tolerance:.0%} relative to the window.",
        })
        return result

    if first_candidate is None:
        result["reason"] = ("No window satisfies both the accuracy tolerance "
                            f"({accuracy_tolerance}) and the relative loss tolerance "
                            f"({relative_loss_tolerance}).")
    elif first_candidate["end"] == len(records) - 1:
        result["status"] = "Insufficient Data"
        result["reason"] = ("The only qualifying window ends at the final step, so there is no "
                            "follow-up data to confirm stability.")
    else:
        result["status"] = "Not Sustained"
        result["reason"] = ("Candidate windows were followed by further improvement or degradation, "
                            "so no stable plateau was confirmed.")
    return result


def _detect_overfitting(records, patience):
    for start in range(len(records) - patience + 1):
        window = records[start:start + patience]
        train_falling = all(window[index + 1]["train_loss"] < window[index]["train_loss"]
                            for index in range(patience - 1))
        validation_rising = all(window[index + 1]["validation_loss"] > window[index]["validation_loss"]
                                for index in range(patience - 1))
        train_rising = all(window[index + 1]["train_accuracy"] > window[index]["train_accuracy"]
                           for index in range(patience - 1))
        validation_falling = all(window[index + 1]["validation_accuracy"]
                                 < window[index]["validation_accuracy"]
                                 for index in range(patience - 1))
        if train_falling and validation_rising:
            return True, window[0]["step"], (
                f"Training loss decreased while validation loss increased for {patience} "
                f"consecutive steps from step {window[0]['step']}.")
        if train_rising and validation_falling:
            return True, window[0]["step"], (
                f"Training accuracy increased while validation accuracy decreased for {patience} "
                f"consecutive steps from step {window[0]['step']}.")
    return False, None, ("No window of consecutive steps showed training metrics improving while "
                         "validation metrics deteriorated.")


def analyze_history(records, *, step_label="Epoch",
                    target_accuracy=DEFAULT_TARGET_ACCURACY,
                    near_convergence_patience=DEFAULT_NEAR_CONVERGENCE_PATIENCE,
                    plateau_window_size=DEFAULT_PLATEAU_WINDOW_SIZE,
                    accuracy_tolerance=DEFAULT_ACCURACY_TOLERANCE,
                    relative_loss_tolerance=DEFAULT_RELATIVE_LOSS_TOLERANCE,
                    overfitting_patience=DEFAULT_OVERFITTING_PATIENCE):
    """计算目标达成、趋近收敛、平台期、最佳性能与过拟合相关指标。"""
    if not 0 < target_accuracy <= 1:
        raise ValueError("target_accuracy must be in (0, 1]")
    for name, value in (("near_convergence_patience", near_convergence_patience),
                        ("plateau_window_size", plateau_window_size),
                        ("overfitting_patience", overfitting_patience)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("accuracy_tolerance", accuracy_tolerance),
                        ("relative_loss_tolerance", relative_loss_tolerance)):
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"{name} must be a positive finite number")

    records = validate_history(records)
    steps = [record["step"] for record in records]
    validation_accuracy = [record["validation_accuracy"] for record in records]
    validation_loss = [record["validation_loss"] for record in records]
    cumulative_time = [record["cumulative_time_seconds"] for record in records]
    final = records[-1]
    time_complete = all(value is not None for value in cumulative_time)

    best_accuracy_value = max(validation_accuracy)
    best_accuracy_index = validation_accuracy.index(best_accuracy_value)
    best_loss_value = min(validation_loss)
    best_loss_index = validation_loss.index(best_loss_value)

    target_index = next((index for index, value in enumerate(validation_accuracy)
                         if value >= target_accuracy), None)

    near_threshold = best_accuracy_value * 0.99 if best_accuracy_value > 0 else None
    near_window = (_detect_near_convergence(records, near_threshold, near_convergence_patience)
                   if near_threshold else None)
    near_epoch = near_confirmed_epoch = near_accuracy = near_loss = near_time = None
    near_sustained = None
    near_post_min = None
    near_note = None
    if near_window is not None:
        near_start, near_confirmed = near_window
        near_epoch = steps[near_start]
        near_confirmed_epoch = steps[near_confirmed]
        near_accuracy = validation_accuracy[near_confirmed]
        near_loss = validation_loss[near_confirmed]
        near_time = cumulative_time[near_confirmed]
        later = validation_accuracy[near_confirmed + 1:]
        if later:
            near_sustained = all(value >= near_threshold for value in later)
            near_post_min = min(later)
            if not near_sustained:
                near_note = ("Validation accuracy fell below the near-convergence threshold after "
                             "it was confirmed, so the three-step condition was temporary.")

    plateau = _detect_plateau(records, plateau_window_size, accuracy_tolerance,
                              relative_loss_tolerance)
    overfitting_detected, possible_overfitting_epoch, overfitting_reason = _detect_overfitting(
        records, overfitting_patience)

    generalization_gaps = [record["train_accuracy"] - record["validation_accuracy"]
                           for record in records]
    max_gap = max(generalization_gaps)
    max_gap_index = generalization_gaps.index(max_gap)

    def _at(index, values):
        return None if index is None else values[index]

    result = {
        "step_label": step_label,
        "total_steps": len(records),
        "target_accuracy": target_accuracy,
        "target_reached_epoch": _at(target_index, steps),
        "target_reached_validation_accuracy": _at(target_index, validation_accuracy),
        "target_reached_validation_loss": _at(target_index, validation_loss),
        "target_reached_time_seconds": _at(target_index, cumulative_time),
        "best_validation_accuracy": best_accuracy_value,
        "best_validation_accuracy_epoch": steps[best_accuracy_index],
        "best_validation_loss": best_loss_value,
        "best_validation_loss_epoch": steps[best_loss_index],
        "final_validation_accuracy": final["validation_accuracy"],
        "final_validation_loss": final["validation_loss"],
        "final_generalization_gap": final["train_accuracy"] - final["validation_accuracy"],
        "max_generalization_gap": max_gap,
        "max_generalization_gap_epoch": steps[max_gap_index],
        "near_convergence_patience": near_convergence_patience,
        "near_convergence_threshold": near_threshold,
        "near_convergence_epoch": near_epoch,
        "near_convergence_confirmed_epoch": near_confirmed_epoch,
        "near_convergence_validation_accuracy": near_accuracy,
        "near_convergence_validation_loss": near_loss,
        "near_convergence_time_seconds": near_time,
        "near_convergence_sustained": near_sustained,
        "near_convergence_post_min_validation_accuracy": near_post_min,
        "near_convergence_note": near_note,
        "plateau_status": plateau["status"],
        "plateau_start_epoch": plateau["start_epoch"],
        "plateau_confirmed_epoch": plateau["confirmed_epoch"],
        "plateau_candidate_start_epoch": plateau["candidate_start_epoch"],
        "plateau_candidate_end_epoch": plateau["candidate_end_epoch"],
        "plateau_validation_accuracy": plateau["validation_accuracy"],
        "plateau_validation_loss": plateau["validation_loss"],
        "plateau_accuracy_spread": plateau["accuracy_spread"],
        "plateau_relative_loss_spread": plateau["relative_loss_spread"],
        "plateau_followup_validation_accuracy_change": plateau["followup_validation_accuracy_change"],
        "plateau_followup_validation_loss_change": plateau["followup_validation_loss_change"],
        "plateau_reason": plateau["reason"],
        "plateau_time_seconds": (cumulative_time[steps.index(plateau["start_epoch"])]
                                 if plateau["start_epoch"] is not None and time_complete else None),
        "plateau_window_size": plateau_window_size,
        "accuracy_tolerance": accuracy_tolerance,
        "relative_loss_tolerance": relative_loss_tolerance,
        "overfitting_patience": overfitting_patience,
        "overfitting_detected": overfitting_detected,
        "possible_overfitting_epoch": possible_overfitting_epoch,
        "overfitting_reason": overfitting_reason,
        "final_accuracy_gap_to_best": best_accuracy_value - final["validation_accuracy"],
        "final_loss_gap_to_best": final["validation_loss"] - best_loss_value,
        "total_step_time_seconds": (cumulative_time[-1] if time_complete else None),
        "steps_after_near_convergence": (len(records) - 1 - near_window[1]
                                         if near_window is not None else None),
        "validation_accuracy_gain_after_near_convergence": (
            final["validation_accuracy"] - near_accuracy if near_accuracy is not None else None),
        "extra_step_time_after_near_convergence_seconds": (
            cumulative_time[-1] - near_time
            if near_time is not None and time_complete else None),
    }
    return result


def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_run(run_dir):
    """读取冻结实验目录中的 history.csv 和 summary.json。"""
    run_dir = Path(run_dir)
    history_path = run_dir / "history.csv"
    summary_path = run_dir / "summary.json"
    for path in (history_path, summary_path):
        if not path.is_file():
            raise ValueError(f"Missing required file: {path}")
    records = read_history(history_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("summary.json must contain a JSON object")
    return records, summary


def analyze_experiment(records, summary, *, run_id, target_accuracy=None, limitations=None,
                       step_label="Epoch"):
    """在 analyze_history 基础上核对摘要并补充来源与测试集信息。"""
    records = validate_history(records)
    if "run_id" in summary and summary["run_id"] != run_id:
        raise ValueError("summary run_id does not match the analysed run directory")
    if "epochs" in summary and summary["epochs"] != len(records):
        raise ValueError("history length does not match the summary epochs")
    for history_key, summary_key in (("validation_accuracy", "final_validation_accuracy"),
                                     ("validation_loss", "final_validation_loss")):
        if summary_key in summary and not math.isclose(
                summary[summary_key], records[-1][history_key], rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"history {history_key} does not match summary {summary_key}")

    if target_accuracy is None:
        target_accuracy = summary.get("target_accuracy", DEFAULT_TARGET_ACCURACY)
    result = analyze_history(records, target_accuracy=float(target_accuracy), step_label=step_label)
    result.update({
        "source_run_id": run_id,
        "total_epochs": result["total_steps"],
        "final_test_accuracy": summary.get("test_accuracy"),
        "total_training_time_seconds": summary.get("total_training_time_seconds",
                                                   result["total_step_time_seconds"]),
        "analysis_limitations": list(limitations) if limitations else list(DEFAULT_LIMITATIONS),
    })
    return result


def _value_at(records, key, step):
    for record in records:
        if record["step"] == step:
            return record[key]
    return None


def _plot_accuracy(records, result, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    steps = [record["step"] for record in records]
    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    axis.plot(steps, [record["train_accuracy"] for record in records],
              marker="o", markersize=3, label="Training Accuracy")
    axis.plot(steps, [record["validation_accuracy"] for record in records],
              marker="o", markersize=3, label="Validation Accuracy")
    axis.axhline(result["target_accuracy"], linestyle="--", color="tab:gray",
                 label=f"Target Accuracy {result['target_accuracy']:.2f}")

    markers = (
        ("target_reached_epoch", "Target Reached", "^", "tab:orange"),
        ("near_convergence_epoch", "Near Convergence", "v", "tab:purple"),
        ("plateau_start_epoch", "Plateau Start", "s", "tab:green"),
        ("best_validation_accuracy_epoch", "Best Validation Accuracy", "*", "tab:red"),
    )
    for key, label, marker, color in markers:
        step = result.get(key)
        if step is None:
            continue
        axis.scatter([step], [_value_at(records, "validation_accuracy", step)],
                     marker=marker, s=90, color=color, zorder=5,
                     label=f"{label} ({result['step_label']} {step})")

    axis.set(title=f"Training Convergence by {result['step_label']} - Accuracy",
             xlabel=result["step_label"], ylabel="Accuracy")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="lower right")
    figure.savefig(path, dpi=150)


def _plot_loss(records, result, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    steps = [record["step"] for record in records]
    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    axis.plot(steps, [record["train_loss"] for record in records],
              marker="o", markersize=3, label="Training Loss")
    axis.plot(steps, [record["validation_loss"] for record in records],
              marker="o", markersize=3, label="Validation Loss")

    best_step = result["best_validation_loss_epoch"]
    axis.scatter([best_step], [_value_at(records, "validation_loss", best_step)],
                 marker="*", s=110, color="tab:red", zorder=5,
                 label=f"Best Validation Loss ({result['step_label']} {best_step})")

    candidate_start = result["plateau_candidate_start_epoch"]
    candidate_end = result["plateau_candidate_end_epoch"]
    if candidate_start is not None and candidate_end is not None:
        label = ("Plateau (Confirmed)" if result["plateau_status"] == "Confirmed"
                 else "Plateau Candidate")
        axis.axvspan(candidate_start - 0.5, candidate_end + 0.5, alpha=0.12,
                     color="tab:green", label=label)
    if result["overfitting_detected"] and result["possible_overfitting_epoch"] is not None:
        axis.axvspan(result["possible_overfitting_epoch"] - 0.5, steps[-1] + 0.5, alpha=0.10,
                     color="tab:red",
                     label=f"Possible Overfitting ({result['step_label']} "
                           f"{result['possible_overfitting_epoch']}+)")

    axis.set(title=f"Training Convergence by {result['step_label']} - Loss",
             xlabel=result["step_label"], ylabel="Loss")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="upper right")
    figure.savefig(path, dpi=150)


def save_analysis(records, result, output_dir):
    """写出 convergence_summary.json 与两张收敛分析图。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "convergence_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    _plot_accuracy(records, result, output_dir / "convergence_accuracy.png")
    _plot_loss(records, result, output_dir / "convergence_loss.png")


def run_convergence_analysis(run_dir, output_dir, *, limitations=None):
    """读取实验目录、计算收敛指标并保存分析产物，不修改原始实验文件。"""
    run_dir = Path(run_dir)
    records, summary = load_run(run_dir)
    result = analyze_experiment(records, summary, run_id=summary.get("run_id", run_dir.name),
                                limitations=limitations)
    result["source_files"] = {
        "history.csv": _file_digest(run_dir / "history.csv"),
        "summary.json": _file_digest(run_dir / "summary.json"),
    }
    save_analysis(records, result, output_dir)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze convergence from a training history directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_convergence_analysis(args.run_dir, args.output_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
