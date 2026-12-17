import csv
import json
import re

import pytest

from config import PROJECT_ROOT
from experiments import convergence
from experiments.convergence import (analyze_experiment, analyze_history, read_history,
                                     run_convergence_analysis, validate_history)

BASELINE_RUN = PROJECT_ROOT / "results" / "centralized" / "run_20261213_220357_seed42_2zz_9_ye"
REQUIRED_SUMMARY_KEYS = (
    "source_run_id", "total_epochs", "target_accuracy", "target_reached_epoch",
    "target_reached_time_seconds", "best_validation_accuracy", "best_validation_accuracy_epoch",
    "best_validation_loss", "best_validation_loss_epoch", "near_convergence_threshold",
    "near_convergence_epoch", "near_convergence_confirmed_epoch", "near_convergence_time_seconds",
    "plateau_start_epoch", "plateau_confirmed_epoch", "plateau_status", "plateau_window_size",
    "accuracy_tolerance", "relative_loss_tolerance", "final_validation_accuracy",
    "final_validation_loss", "final_test_accuracy", "final_generalization_gap",
    "overfitting_detected", "possible_overfitting_epoch", "total_training_time_seconds",
    "analysis_limitations",
)


def make_history(validation_accuracy, validation_loss, train_accuracy, train_loss, step_time=10.0):
    lengths = {len(validation_accuracy), len(validation_loss), len(train_accuracy), len(train_loss)}
    assert len(lengths) == 1
    return [
        {"step": index, "validation_accuracy": accuracy, "validation_loss": loss,
         "train_accuracy": train_accuracy_value, "train_loss": train_loss_value,
         "step_time_seconds": step_time}
        for index, (accuracy, loss, train_accuracy_value, train_loss_value)
        in enumerate(zip(validation_accuracy, validation_loss, train_accuracy, train_loss), start=1)
    ]


def converging_history():
    return make_history(
        [0.80, 0.86, 0.90, 0.94, 0.952, 0.965, 0.972, 0.9740, 0.9745, 0.9742, 0.9743, 0.9744, 0.9741],
        [0.90, 0.70, 0.55, 0.45, 0.38, 0.30, 0.25, 0.240, 0.238, 0.239, 0.2384, 0.2383, 0.2385],
        [0.85, 0.90, 0.93, 0.95, 0.960, 0.965, 0.970, 0.972, 0.973, 0.9735, 0.974, 0.9742, 0.9743],
        [1.00, 0.80, 0.60, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15, 0.13, 0.115, 0.10, 0.09],
    )


def base_history():
    return make_history([0.90, 0.91], [0.40, 0.39], [0.92, 0.93], [0.35, 0.33])


def test_normal_convergence_metrics():
    records = converging_history()
    before = [dict(record) for record in records]
    result = analyze_history(records)
    assert records == before
    assert result["target_reached_epoch"] == 5
    assert result["target_reached_validation_accuracy"] == pytest.approx(0.952)
    assert result["target_reached_validation_loss"] == pytest.approx(0.38)
    assert result["target_reached_time_seconds"] == pytest.approx(50.0)
    assert result["best_validation_accuracy"] == pytest.approx(0.9745)
    assert result["best_validation_accuracy_epoch"] == 9
    assert result["best_validation_loss"] == pytest.approx(0.238)
    assert result["best_validation_loss_epoch"] == 9
    assert result["near_convergence_threshold"] == pytest.approx(0.9745 * 0.99)
    assert (result["near_convergence_epoch"], result["near_convergence_confirmed_epoch"]) == (6, 8)
    assert result["near_convergence_time_seconds"] == pytest.approx(80.0)
    assert result["near_convergence_validation_accuracy"] == pytest.approx(0.9740)
    assert result["near_convergence_sustained"] is True
    assert result["plateau_status"] == "Confirmed"
    assert (result["plateau_start_epoch"], result["plateau_confirmed_epoch"]) == (8, 13)
    assert (result["plateau_candidate_start_epoch"], result["plateau_candidate_end_epoch"]) == (8, 12)
    assert result["plateau_validation_accuracy"] == pytest.approx(0.97428)
    assert result["plateau_validation_loss"] == pytest.approx(0.23874)
    assert result["plateau_time_seconds"] == pytest.approx(80.0)
    assert result["overfitting_detected"] is False
    assert result["possible_overfitting_epoch"] is None
    assert result["final_generalization_gap"] == pytest.approx(0.0002)
    assert result["total_step_time_seconds"] == pytest.approx(130.0)
    assert result["validation_accuracy_gain_after_near_convergence"] == pytest.approx(0.0001)
    assert result["extra_step_time_after_near_convergence_seconds"] == pytest.approx(50.0)
    # 目标阈值可配置，不锁定 0.95。
    assert analyze_history(records, target_accuracy=0.96)["target_reached_epoch"] == 6


def test_still_improving_and_target_not_reached():
    records = make_history(
        [0.55, 0.60, 0.65, 0.70, 0.74, 0.78, 0.82, 0.85, 0.87, 0.89],
        [1.50, 1.30, 1.10, 0.95, 0.80, 0.68, 0.57, 0.48, 0.41, 0.36],
        [0.58, 0.63, 0.68, 0.73, 0.77, 0.81, 0.85, 0.88, 0.90, 0.92],
        [1.40, 1.20, 1.00, 0.85, 0.72, 0.60, 0.50, 0.42, 0.36, 0.31],
    )
    result = analyze_history(records)
    assert result["target_reached_epoch"] is None
    assert result["target_reached_time_seconds"] is None
    assert result["best_validation_accuracy_epoch"] == 10
    assert result["near_convergence_epoch"] is None
    assert result["plateau_status"] == "Not Confirmed"
    assert result["plateau_start_epoch"] is None
    assert result["overfitting_detected"] is False


def test_single_spike_does_not_count_as_convergence():
    records = make_history(
        [0.90, 0.955, 0.90, 0.91, 0.92, 0.93, 0.935, 0.94, 0.942, 0.944],
        [0.35, 0.20, 0.36, 0.33, 0.30, 0.28, 0.26, 0.24, 0.23, 0.22],
        [0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.935, 0.94, 0.945, 0.95],
        [0.40, 0.30, 0.32, 0.28, 0.24, 0.21, 0.18, 0.16, 0.14, 0.12],
    )
    result = analyze_history(records)
    assert result["target_reached_epoch"] == 2
    assert result["target_reached_validation_accuracy"] == pytest.approx(0.955)
    assert result["near_convergence_epoch"] is None
    assert result["near_convergence_confirmed_epoch"] is None
    assert result["plateau_status"] == "Not Confirmed"
    assert result["overfitting_detected"] is False


def test_volatile_validation_metrics():
    records = make_history(
        [0.95, 0.96, 0.94, 0.965, 0.945, 0.97, 0.95, 0.968, 0.946, 0.972],
        [0.300, 0.280, 0.310, 0.270, 0.305, 0.260, 0.295, 0.255, 0.300, 0.250],
        [0.960, 0.965, 0.962, 0.970, 0.968, 0.972, 0.970, 0.975, 0.972, 0.978],
        [0.250, 0.240, 0.245, 0.230, 0.236, 0.220, 0.228, 0.210, 0.220, 0.200],
    )
    result = analyze_history(records)
    assert result["near_convergence_epoch"] is None
    assert result["near_convergence_sustained"] is None
    assert result["plateau_status"] == "Not Confirmed"
    assert result["plateau_reason"].startswith("No window satisfies both")
    assert result["overfitting_detected"] is False


def test_clear_overfitting_is_detected():
    records = make_history(
        [0.85, 0.90, 0.93, 0.95, 0.955, 0.952, 0.948, 0.944, 0.940, 0.936],
        [0.90, 0.70, 0.55, 0.45, 0.40, 0.42, 0.45, 0.49, 0.54, 0.60],
        [0.75, 0.82, 0.86, 0.89, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96],
        [1.00, 0.80, 0.60, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15, 0.12],
    )
    result = analyze_history(records)
    assert result["overfitting_detected"] is True
    assert result["possible_overfitting_epoch"] == 5
    assert "validation loss increased" in result["overfitting_reason"]
    assert (result["near_convergence_epoch"], result["near_convergence_confirmed_epoch"]) == (4, 6)
    assert result["near_convergence_sustained"] is False
    assert result["near_convergence_post_min_validation_accuracy"] == pytest.approx(0.936)
    assert result["near_convergence_note"] is not None
    assert result["final_generalization_gap"] == pytest.approx(0.024)
    assert result["plateau_status"] == "Not Confirmed"
    assert result["validation_accuracy_gain_after_near_convergence"] == pytest.approx(-0.016)


def test_short_history_reports_insufficient_evidence():
    records = make_history([0.90, 0.92, 0.94], [0.50, 0.45, 0.40],
                           [0.92, 0.94, 0.95], [0.45, 0.40, 0.35])
    result = analyze_history(records)
    assert result["total_steps"] == 3
    assert result["near_convergence_epoch"] is None
    assert result["plateau_status"] == "Not Confirmed"
    assert "fewer than the 5-step plateau window" in result["plateau_reason"]
    assert result["overfitting_detected"] is False

    single = analyze_history(make_history([0.96], [0.4], [0.97], [0.3]))
    assert single["target_reached_epoch"] == 1
    assert single["near_convergence_epoch"] is None
    assert single["plateau_status"] == "Not Confirmed"


def test_plateau_ending_at_final_step_is_not_confirmed():
    records = make_history(
        [0.950, 0.970, 0.971, 0.970, 0.970, 0.9705],
        [0.500, 0.294, 0.293, 0.293, 0.293, 0.293],
        [0.960, 0.972, 0.972, 0.971, 0.971, 0.9715],
        [0.200, 0.170, 0.160, 0.155, 0.150, 0.149],
    )
    result = analyze_history(records)
    assert result["plateau_status"] == "Insufficient Data"
    assert (result["plateau_candidate_start_epoch"], result["plateau_candidate_end_epoch"]) == (2, 6)
    assert result["plateau_start_epoch"] is None
    assert result["plateau_confirmed_epoch"] is None


def test_plateau_that_improves_later_is_not_sustained():
    records = make_history(
        [0.800, 0.900, 0.940, 0.9600, 0.9605, 0.9608, 0.9610, 0.9612, 0.975, 0.978],
        [0.600, 0.500, 0.450, 0.300, 0.300, 0.300, 0.300, 0.300, 0.300, 0.300],
        [0.820, 0.910, 0.945, 0.962, 0.963, 0.964, 0.965, 0.966, 0.978, 0.982],
        [0.900, 0.700, 0.550, 0.450, 0.400, 0.360, 0.330, 0.310, 0.250, 0.220],
    )
    result = analyze_history(records)
    assert result["plateau_status"] == "Not Sustained"
    assert (result["plateau_candidate_start_epoch"], result["plateau_candidate_end_epoch"]) == (4, 8)
    assert result["plateau_start_epoch"] is None
    assert result["plateau_confirmed_epoch"] is None


def test_duplicate_steps_are_rejected():
    records = base_history()
    records[1]["step"] = 1
    with pytest.raises(ValueError, match="unique"):
        analyze_history(records)


@pytest.mark.parametrize("steps", [[1, 3], [0, 1], [2, 1]])
def test_missing_or_misordered_steps_are_rejected(steps):
    records = base_history()
    records[0]["step"], records[1]["step"] = steps
    with pytest.raises(ValueError, match="consecutive"):
        analyze_history(records)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("validation_accuracy", float("nan"), "finite"),
    ("validation_loss", float("inf"), "finite"),
    ("train_accuracy", 1.2, "in [0, 1]"),
    ("train_loss", -0.1, "not be negative"),
    ("validation_loss", "abc", "finite"),
    ("step_time_seconds", -1.0, "not be negative"),
    ("step_time_seconds", float("nan"), "finite"),
])
def test_invalid_metric_values_are_rejected(field, value, message):
    records = base_history()
    records[0][field] = value
    with pytest.raises(ValueError, match=re.escape(message)):
        analyze_history(records)


def test_missing_metric_and_empty_history_are_rejected():
    records = base_history()
    del records[0]["train_loss"]
    with pytest.raises(ValueError, match="missing train_loss"):
        analyze_history(records)
    with pytest.raises(ValueError, match="at least one"):
        analyze_history([])
    with pytest.raises(ValueError, match="step must be an integer"):
        analyze_history([{**base_history()[0], "step": 1.5}])


@pytest.mark.parametrize("target", [0, 1.2])
def test_invalid_target_accuracy(target):
    with pytest.raises(ValueError, match="target_accuracy"):
        analyze_history(base_history(), target_accuracy=target)


def test_validation_is_repeatable():
    records = validate_history(base_history())
    assert validate_history(records) == records


def test_read_history_csv(tmp_path):
    path = tmp_path / "history.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "validation_loss",
                         "validation_accuracy", "epoch_time_seconds"])
        writer.writerow(["1", "0.5", "0.8", "0.4", "0.85", "10.5"])
        writer.writerow(["2", "0.4", "0.85", "0.35", "0.88", "9.5"])
    records = read_history(path)
    assert [record["step"] for record in records] == [1, 2]
    assert records[0]["validation_accuracy"] == pytest.approx(0.85)
    assert records[0]["step_time_seconds"] == pytest.approx(10.5)
    assert records[1]["cumulative_time_seconds"] == pytest.approx(20.0)


def test_read_history_without_time_column_and_missing_columns(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("epoch,train_loss,train_accuracy,validation_loss,validation_accuracy\n"
                    "1,0.5,0.8,0.4,0.85\n", encoding="utf-8")
    records = read_history(path)
    assert records[0]["step_time_seconds"] is None
    assert records[0]["cumulative_time_seconds"] is None

    path.write_text("epoch,train_loss,validation_loss,validation_accuracy\n"
                    "1,0.5,0.4,0.85\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns: train_accuracy"):
        read_history(path)


def test_analyze_experiment_checks_summary_consistency():
    records = converging_history()
    summary = {
        "run_id": "run_test",
        "epochs": len(records),
        "target_accuracy": 0.95,
        "final_validation_accuracy": records[-1]["validation_accuracy"],
        "final_validation_loss": records[-1]["validation_loss"],
        "test_accuracy": 0.97,
        "total_training_time_seconds": 130.5,
    }
    result = analyze_experiment(records, summary, run_id="run_test", limitations=["limited test"])
    assert result["source_run_id"] == "run_test"
    assert result["total_epochs"] == len(records)
    assert result["final_test_accuracy"] == pytest.approx(0.97)
    assert result["total_training_time_seconds"] == pytest.approx(130.5)
    assert result["analysis_limitations"] == ["limited test"]
    assert result["final_accuracy_gap_to_best"] == pytest.approx(0.0004)

    with pytest.raises(ValueError, match="epochs"):
        analyze_experiment(records, {**summary, "epochs": len(records) - 1}, run_id="run_test")
    with pytest.raises(ValueError, match="final_validation_accuracy"):
        analyze_experiment(records, {**summary, "final_validation_accuracy": 0.5}, run_id="run_test")
    with pytest.raises(ValueError, match="run_id"):
        analyze_experiment(records, summary, run_id="other_run")


def test_convergence_analysis_writes_outputs_without_touching_sources(tmp_path):
    records = converging_history()
    run_dir = tmp_path / "run_test"
    run_dir.mkdir()
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "validation_loss",
                         "validation_accuracy", "epoch_time_seconds"])
        for record in records:
            writer.writerow([record["step"], record["train_loss"], record["train_accuracy"],
                             record["validation_loss"], record["validation_accuracy"],
                             record["step_time_seconds"]])
    summary = {
        "run_id": "run_test", "epochs": len(records), "target_accuracy": 0.95,
        "final_validation_accuracy": records[-1]["validation_accuracy"],
        "final_validation_loss": records[-1]["validation_loss"],
        "test_accuracy": 0.97, "total_training_time_seconds": 130.5,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "model.pt").write_bytes(b"frozen weights placeholder")
    sources = {path.name: path.read_bytes() for path in run_dir.iterdir()}

    output_dir = tmp_path / "analysis"
    result = run_convergence_analysis(run_dir, output_dir)
    assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == sources

    saved = json.loads((output_dir / "convergence_summary.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["source_run_id"] == "run_test"
    assert saved["plateau_status"] == "Confirmed"
    assert saved["plateau_start_epoch"] == 8
    assert set(saved["source_files"]) == {"history.csv", "summary.json"}
    for key in REQUIRED_SUMMARY_KEYS:
        assert key in saved
    for name in ("convergence_accuracy.png", "convergence_loss.png"):
        assert (output_dir / name).read_bytes().startswith(b"\x89PNG")


@pytest.mark.skipif(not (BASELINE_RUN / "history.csv").is_file(),
                    reason="Formal centralized run artifacts are not available")
def test_formal_baseline_analysis():
    records, summary = convergence.load_run(BASELINE_RUN)
    result = analyze_experiment(records, summary, run_id=BASELINE_RUN.name)
    assert result["total_epochs"] == 30
    assert result["target_reached_epoch"] == 7
    assert result["near_convergence_epoch"] == 14
    assert result["near_convergence_confirmed_epoch"] == 16
    assert result["near_convergence_sustained"] is True
    assert result["best_validation_accuracy"] == pytest.approx(0.974)
    assert result["best_validation_accuracy_epoch"] == 26
    assert result["best_validation_loss_epoch"] == 29
    assert result["plateau_status"] == "Not Confirmed"
    assert result["overfitting_detected"] is False
    assert result["final_test_accuracy"] == pytest.approx(0.978)
    assert result["final_generalization_gap"] == pytest.approx(0.01940740740740743)


def test_convergence_module_has_no_training_dependencies():
    assert {"MNISTMLP", "train_one_epoch", "evaluate", "run_centralized", "FedAvg",
            "Client", "Server"}.isdisjoint(convergence.__dict__)
