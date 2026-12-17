import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
import tempfile

import pytest
import torch
from torch.utils.data import Dataset

from config import Config, PROJECT_ROOT
from experiments import comparison, run_experiments
from experiments.comparison import (accuracy_thresholds, build_result, compute_differences,
                                     training_stage_rows, write_comparison_outputs)
from experiments.convergence import analyze_history, read_history
from experiments.run_experiments import (EXTENDED_EXPERIMENTS, FIXED_EXPERIMENTS, HISTORICAL_RUNS,
                                          ExperimentSpec, execute_experiment, experiment_config,
                                          run_experiment_suite, select_specs, validate_run)
from federated_learning.federated import run_federated
from federated_learning.server import Server
from main import main, parse_args
from src.model import MNISTMLP, state_dict_digest


class TinyMNIST(Dataset):
    def __init__(self, samples=60):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.randn(samples, 1, 28, 28, generator=generator)
        self.targets = torch.arange(samples) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


def small_config(**overrides):
    values = {"num_clients": 2, "local_epochs": 1, "batch_size": 16, "seed": 7, "device": "cpu"}
    values.update(overrides)
    return Config(**values)


def write_csv(path, fieldnames, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_fake_federated_run(root, spec, base_config):
    """Create a small complete run directory that satisfies validate_run."""
    config = experiment_config(base_config, spec)
    server = Server(config, "cpu")
    initial = server.get_global_parameters()
    final = {name: value + 0.05 for name, value in initial.items()}
    digits = 64
    digest_initial = state_dict_digest(initial)
    digest_final = state_dict_digest(final)
    run_dir = Path(root) / "federated" / f"run_fake_{spec.experiment_id}"
    (run_dir / "analysis").mkdir(parents=True, exist_ok=True)

    per_round_steps = math.ceil((54000 / spec.num_clients) / base_config.batch_size) * spec.num_clients
    history_fields = ("round", "participating_clients", "train_samples", "processed_samples",
                      "optimizer_steps", "train_accuracy", "train_loss", "validation_accuracy",
                      "validation_loss", "local_training_time_seconds", "aggregation_time_seconds",
                      "validation_time_seconds", "round_time_seconds")
    history = []
    for round_id in range(1, spec.steps + 1):
        validation_accuracy = min(0.55 + 0.01 * round_id, 0.99)
        validation_loss = max(1.5 - 0.03 * round_id, 0.05)
        accuracy = min(0.6 + 0.008 * round_id, 0.99)
        loss = max(1.6 - 0.035 * round_id, 0.05)
        history.append({
            "round": round_id, "participating_clients": spec.num_clients,
            "train_samples": 54000, "processed_samples": 54000,
            "optimizer_steps": per_round_steps, "train_accuracy": accuracy, "train_loss": loss,
            "validation_accuracy": validation_accuracy, "validation_loss": validation_loss,
            "local_training_time_seconds": 1.0, "aggregation_time_seconds": 0.01,
            "validation_time_seconds": 0.1, "round_time_seconds": 1.2,
        })
    write_csv(run_dir / "history.csv", history_fields, history)

    client_fields = ("round", "client_id", "num_samples", "processed_samples", "local_epochs",
                     "train_accuracy", "train_loss", "training_time_seconds",
                     "initial_global_state_sha256", "optimizer_steps")
    client_rows = []
    per_client_steps = math.ceil((54000 / spec.num_clients) / base_config.batch_size)
    for round_id in range(1, spec.steps + 1):
        digest = hashlib.sha256(f"{spec.experiment_id}:{round_id}".encode()).hexdigest()
        for client_id in range(spec.num_clients):
            client_rows.append({
                "round": round_id, "client_id": client_id,
                "num_samples": 54000 // spec.num_clients,
                "processed_samples": 54000 // spec.num_clients,
                "local_epochs": 1, "train_accuracy": 0.6, "train_loss": 1.0,
                "training_time_seconds": 0.1, "initial_global_state_sha256": digest,
                "optimizer_steps": per_client_steps,
            })
    write_csv(run_dir / "client_history.csv", client_fields, client_rows)

    last = history[-1]
    summary = {
        "experiment_name": "Federated Learning", "experiment_type": "formal",
        "experiment_status": "completed", "run_id": run_dir.name, "seed": base_config.seed,
        "partition_type": spec.partition_type, "num_clients": spec.num_clients,
        "shards_per_client": base_config.shards_per_client, "client_fraction": 1.0,
        "local_epochs": 1, "communication_rounds": spec.steps, "completed_rounds": spec.steps,
        "batch_size": base_config.batch_size, "learning_rate": base_config.learning_rate,
        "optimizer": "SGD", "criterion": "CrossEntropyLoss", "model_name": "MNISTMLP",
        "model_parameters": 199210, "initial_global_state_sha256": digest_initial,
        "final_global_state_sha256": digest_final,
        "training_subset_indices_sha256": "0" * digits,
        "partition_indices_sha256": "1" * digits,
        "mean_client_classes": 10.0, "mean_total_variation_distance": 0.01,
        "python_version": "3.13.7", "pytorch_version": torch.__version__,
        "device": "cpu", "cuda_available": False,
        "omp_num_threads": None, "mkl_num_threads": None,
        "train_samples": 54000, "validation_samples": 6000, "test_samples": 10000,
        "total_processed_samples": 54000 * spec.steps,
        "total_optimizer_steps": per_round_steps * spec.steps,
        "final_train_accuracy": last["train_accuracy"], "final_train_loss": last["train_loss"],
        "final_validation_accuracy": last["validation_accuracy"],
        "final_validation_loss": last["validation_loss"],
        "test_accuracy": 0.9, "test_loss": 0.2, "target_accuracy": base_config.target_accuracy,
        "target_reached_round": None, "total_training_time_seconds": 60.0,
        "total_aggregation_time_seconds": 0.3, "model_path": "model.pt",
        "model_reload_verified": True, "smoke_test": False,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(final, run_dir / "model.pt")
    for name in ("accuracy.png", "loss.png"):
        (run_dir / name).write_bytes(b"\x89PNG\r\n\x1a\nfake-image")
    records = read_history(run_dir / "history.csv", step_key="round", time_key="round_time_seconds")
    analysis = analyze_history(records, step_label="Round", target_accuracy=base_config.target_accuracy)
    analysis.update(source_run_id=run_dir.name, final_test_accuracy=summary["test_accuracy"],
                    total_training_time_seconds=summary["total_training_time_seconds"])
    (run_dir / "analysis" / "convergence_summary.json").write_text(json.dumps(analysis), encoding="utf-8")
    return run_dir


def update_summary(run_dir, **changes):
    path = Path(run_dir) / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary.update(changes)
    path.write_text(json.dumps(summary), encoding="utf-8")


def test_reuse_rejects_corrupt_convergence_and_missing_clients(tmp_path):
    config = Config(results_dir=tmp_path)
    spec = FIXED_EXPERIMENTS[1]
    run_dir = make_fake_federated_run(tmp_path, spec, config)
    hashes = run_experiments.artifact_hashes(run_dir)
    analysis = run_dir / "analysis" / "convergence_summary.json"
    summary = json.loads(analysis.read_text(encoding="utf-8"))
    summary["final_validation_accuracy"] = 0
    analysis.write_text(json.dumps(summary), encoding="utf-8")
    assert "artifact SHA-256 mismatch: analysis/convergence_summary.json" in (
        run_experiments.validate_artifact_hashes(hashes, run_dir))
    (run_dir / "client_history.csv").unlink()
    problems = validate_run(spec, run_dir, config)
    assert "missing client_history.csv" in problems
    assert "convergence final_validation_accuracy does not match recomputed history" in problems


def test_duplicate_experiment_ids_are_rejected():
    with pytest.raises(ValueError, match="Duplicate experiment IDs"):
        select_specs(experiment_ids=["E02", "E02"])


def test_experiment_matrices_and_unique_ids():
    assert [spec.experiment_id for spec in FIXED_EXPERIMENTS] == [
        "E01", "E02", "E03", "E04", "E05", "E06", "E07"]
    by_id = {spec.experiment_id: spec for spec in FIXED_EXPERIMENTS}
    assert by_id["E01"].method == "centralized" and by_id["E01"].steps == 30
    assert (by_id["E02"].num_clients, by_id["E02"].partition_type) == (5, "iid")
    assert (by_id["E03"].num_clients, by_id["E03"].partition_type) == (10, "iid")
    assert (by_id["E04"].num_clients, by_id["E04"].partition_type) == (20, "iid")
    assert (by_id["E05"].num_clients, by_id["E05"].partition_type) == (10, "non-iid")
    assert (by_id["E06"].num_clients, by_id["E06"].partition_type) == (5, "non-iid")
    assert (by_id["E07"].num_clients, by_id["E07"].partition_type) == (20, "non-iid")
    assert all(spec.steps == 30 for spec in FIXED_EXPERIMENTS)

    assert [spec.experiment_id for spec in EXTENDED_EXPERIMENTS] == ["C01", "C02", "C03"]
    assert all(spec.steps == 100 for spec in EXTENDED_EXPERIMENTS)
    assert EXTENDED_EXPERIMENTS[0].method == "centralized"
    assert (EXTENDED_EXPERIMENTS[1].num_clients, EXTENDED_EXPERIMENTS[1].partition_type) == (10, "iid")
    assert (EXTENDED_EXPERIMENTS[2].num_clients, EXTENDED_EXPERIMENTS[2].partition_type) == (10, "non-iid")
    ids = [spec.experiment_id for spec in FIXED_EXPERIMENTS + EXTENDED_EXPERIMENTS]
    assert len(ids) == len(set(ids)) == 10


def test_select_specs_supports_fixed_extended_all_and_single_id():
    assert select_specs("fixed") == FIXED_EXPERIMENTS
    assert select_specs("extended") == EXTENDED_EXPERIMENTS
    assert select_specs("all") == FIXED_EXPERIMENTS + EXTENDED_EXPERIMENTS
    assert select_specs("all", ["E02"])[0].experiment_id == "E02"
    with pytest.raises(ValueError, match="Unknown experiment_id"):
        select_specs(experiment_ids=["E99"])
    with pytest.raises(ValueError, match="experiment_suite"):
        select_specs("nonsense")


def test_experiment_config_overrides_only_schedule_fields():
    base = Config(seed=7, batch_size=32, learning_rate=0.02, device="auto")
    for spec in FIXED_EXPERIMENTS + EXTENDED_EXPERIMENTS:
        config = experiment_config(base, spec)
        assert (config.device, config.local_epochs, config.client_fraction) == ("cpu", 1, 1.0)
        assert (config.seed, config.batch_size, config.learning_rate) == (7, 32, 0.02)
    assert experiment_config(base, FIXED_EXPERIMENTS[0]).centralized_epochs == 30
    assert experiment_config(base, EXTENDED_EXPERIMENTS[0]).centralized_epochs == 100
    five = experiment_config(base, FIXED_EXPERIMENTS[1])
    assert (five.num_clients, five.communication_rounds, five.partition_type) == (5, 30, "iid")
    extended_non_iid = experiment_config(base, EXTENDED_EXPERIMENTS[2])
    assert (extended_non_iid.num_clients, extended_non_iid.communication_rounds,
            extended_non_iid.partition_type) == (10, 100, "non-iid")


def test_execute_experiment_dispatches_to_training_interfaces(monkeypatch):
    calls = {}

    def fake_centralized(config):
        calls["centralized"] = config
        return {"run_id": "central"}

    def fake_federated(config, smoke_test=False):
        calls["federated"] = (config, smoke_test)
        return {"run_id": "federated"}

    monkeypatch.setattr(run_experiments, "run_centralized", fake_centralized)
    monkeypatch.setattr(run_experiments, "run_federated", fake_federated)
    base = Config(seed=42)
    assert execute_experiment(base, FIXED_EXPERIMENTS[0]) == {"run_id": "central"}
    assert calls["centralized"].centralized_epochs == 30
    assert execute_experiment(base, FIXED_EXPERIMENTS[1]) == {"run_id": "federated"}
    config, smoke = calls["federated"]
    assert smoke is False and config.num_clients == 5 and config.communication_rounds == 30
    assert config.local_epochs == 1 and config.device == "cpu"


def test_validate_run_accepts_complete_fake_run(tmp_path):
    base = Config(seed=42)
    spec = FIXED_EXPERIMENTS[2]  # E03
    run_dir = make_fake_federated_run(tmp_path, spec, base)
    assert validate_run(spec, run_dir, base) == []


def test_validate_run_rejects_mismatched_config(tmp_path):
    base = Config(seed=42)
    spec = FIXED_EXPERIMENTS[2]
    run_dir = make_fake_federated_run(tmp_path, spec, base)
    update_summary(run_dir, seed=999)
    problems = validate_run(spec, run_dir, base)
    assert any("seed" in problem for problem in problems)


def test_validate_run_rejects_smoke_and_failed_status(tmp_path):
    base = Config(seed=42)
    spec = FIXED_EXPERIMENTS[2]
    run_dir = make_fake_federated_run(tmp_path, spec, base)
    update_summary(run_dir, experiment_type="smoke_test")
    assert any("not a formal experiment" in problem for problem in validate_run(spec, run_dir, base))
    update_summary(run_dir, experiment_type="formal", experiment_status="failed")
    assert any("experiment_status" in problem for problem in validate_run(spec, run_dir, base))


def test_validate_run_rejects_missing_artifact_and_broken_history(tmp_path):
    base = Config(seed=42)
    spec = FIXED_EXPERIMENTS[2]
    run_dir = make_fake_federated_run(tmp_path, spec, base)
    (run_dir / "model.pt").unlink()
    assert any("model.pt" in problem for problem in validate_run(spec, run_dir, base))

    run_dir = make_fake_federated_run(tmp_path / "second", spec, base)
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(rows[:-1])
    assert any("history has" in problem for problem in validate_run(spec, run_dir, base))


def test_validate_run_rejects_inconsistent_accuracy(tmp_path):
    base = Config(seed=42)
    spec = FIXED_EXPERIMENTS[2]
    run_dir = make_fake_federated_run(tmp_path, spec, base)
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
        fields = list(rows[0])
    rows[-1]["train_accuracy"] = "1.5"
    write_csv(run_dir / "history.csv", fields, rows)
    assert any("accuracy" in problem for problem in validate_run(spec, run_dir, base))


@pytest.mark.skipif(not all((PROJECT_ROOT / path).is_dir() for path in HISTORICAL_RUNS.values()),
                    reason="historical formal runs are not available")
def test_validate_run_accepts_historical_runs():
    base = Config(seed=42)
    for spec in (FIXED_EXPERIMENTS[0], FIXED_EXPERIMENTS[2], FIXED_EXPERIMENTS[4]):
        run_dir = PROJECT_ROOT / HISTORICAL_RUNS[spec.experiment_id]
        analysis_dir = (PROJECT_ROOT / "results/analysis/centralized_baseline"
                        if spec.experiment_id == "E01" else run_dir / "analysis")
        assert validate_run(spec, run_dir, base, analysis_dir) == []


def _seed_registry(tmp_root, spec, run_dir):
    path = Path(tmp_root) / "comparison" / "experiment_registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"experiments": {spec.experiment_id: {
        "experiment_id": spec.experiment_id, "run_id": run_dir.name,
        "run_directory": str(run_dir), "analysis_directory": str(run_dir / "analysis"),
        "source": "new"}}}), encoding="utf-8")
    return path


def test_scheduler_reuses_valid_run_without_training(tmp_path):
    base = Config(seed=42, results_dir=tmp_path)
    spec = FIXED_EXPERIMENTS[1]  # E02
    run_dir = make_fake_federated_run(tmp_path, spec, base)
    _seed_registry(tmp_path, spec, run_dir)

    def fail(*args, **kwargs):
        raise AssertionError("execute_experiment must not be called for a reusable run")

    original = run_experiments.execute_experiment
    run_experiments.execute_experiment = fail
    try:
        snapshot = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
        result = run_experiment_suite(base, experiment_ids=["E02"])
        manifest_path = Path(result["comparison_directory"]) / "experiment_manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        record = manifest["experiments"][0]
        assert (record["experiment_id"], record["source"], record["status"]) == ("E02", "reused", "completed")
        assert record["error"] is None
        assert record["run_id"] == run_dir.name
        assert record["artifacts"]["summary.json"] == hashlib.sha256(
            (run_dir / "summary.json").read_bytes()).hexdigest()
        assert {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()} == snapshot
    finally:
        run_experiments.execute_experiment = original


def test_scheduler_runs_new_experiment_and_updates_registry(tmp_path, monkeypatch):
    base = Config(seed=42, results_dir=tmp_path)
    spec = FIXED_EXPERIMENTS[3]  # E04
    fake_run = make_fake_federated_run(tmp_path, spec, base)

    def fake_execute(config, experiment_spec):
        return {"run_id": fake_run.name}

    monkeypatch.setattr(run_experiments, "execute_experiment", fake_execute)
    result = run_experiment_suite(base, experiment_ids=["E04"])
    manifest = json.loads((Path(result["comparison_directory"]) / "experiment_manifest.json").read_text(encoding="utf-8"))
    record = manifest["experiments"][0]
    assert (record["source"], record["status"]) == ("new", "completed")
    assert record["run_id"] == fake_run.name
    registry = json.loads((tmp_path / "comparison" / "experiment_registry.json").read_text(encoding="utf-8"))
    assert registry["experiments"]["E04"]["run_id"] == fake_run.name
    assert (Path(result["comparison_directory"]) / "fixed_budget_summary.csv").is_file()


def test_scheduler_records_failure_and_does_not_mark_completed(tmp_path, monkeypatch):
    base = Config(seed=42, results_dir=tmp_path)

    def boom(config, spec):
        raise RuntimeError("simulated training failure")

    monkeypatch.setattr(run_experiments, "execute_experiment", boom)
    with pytest.raises(RuntimeError, match="Failed experiments"):
        run_experiment_suite(base, experiment_ids=["E06"])
    comparison_root = tmp_path / "comparison"
    run_directory, = [p for p in comparison_root.iterdir() if p.is_dir()]
    manifest = json.loads((run_directory / "experiment_manifest.json").read_text(encoding="utf-8"))
    record = manifest["experiments"][0]
    assert (record["experiment_id"], record["source"], record["status"]) == ("E06", "new", "failed")
    assert "simulated training failure" in record["error"]
    assert not (comparison_root / "experiment_registry.json").exists() or \
        "E06" not in json.loads((comparison_root / "experiment_registry.json").read_text(encoding="utf-8"))["experiments"]


def test_plan_only_never_trains_or_writes(tmp_path, monkeypatch):
    base = Config(seed=42, results_dir=tmp_path)
    monkeypatch.setattr(run_experiments, "validate_run", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_experiments, "execute_experiment",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no training")))
    result = run_experiment_suite(base, suite="all", plan_only=True)
    assert result["plan_only"] is True
    assert len(result["specs"]) == 10
    assert not (tmp_path / "comparison").exists()


def test_accuracy_thresholds_and_stage_rows():
    acc = [0.5, 0.82, 0.86, 0.90, 0.92, 0.95, 0.96, 0.96]
    table = [{"step": index + 1, "step_type": "round", "train_accuracy": 0.7, "train_loss": 1.0,
              "validation_accuracy": value, "validation_loss": 1.0 / (index + 1),
              "processed_samples": 100, "cumulative_processed_samples": 100 * (index + 1),
              "cumulative_time_seconds": 2.0 * (index + 1)} for index, value in enumerate(acc)]
    rows = {row["threshold"]: row for row in accuracy_thresholds(table)}
    assert rows[0.80]["reached"] and rows[0.80]["step"] == 2
    assert rows[0.80]["processed_samples"] == 200
    assert rows[0.90]["step"] == 4
    assert rows[0.95]["step"] == 6
    assert rows[0.97]["reached"] is False and rows[0.97]["step"] is None
    assert rows[0.97]["processed_samples"] is None

    stages = training_stage_rows(table, stages=(1, 2, 4, 6, 9))
    assert [row["step"] for row in stages] == [1, 2, 4, 6]
    assert stages[0]["accuracy_change_from_previous_stage_pp"] is None
    assert stages[1]["accuracy_change_from_previous_stage_pp"] == pytest.approx((0.82 - 0.5) * 100)
    assert stages[-1]["cumulative_processed_samples"] == 600


def _mini_result(test_accuracy, validation_accuracy, test_loss, validation_loss,
                 time_seconds, near_step, target_step):
    return {
        "final_test_accuracy": test_accuracy, "final_validation_accuracy": validation_accuracy,
        "final_test_loss": test_loss, "final_validation_loss": validation_loss,
        "total_training_time_seconds": time_seconds, "near_convergence_step": near_step,
        "target_reached_step": target_step,
    }


def test_compute_differences_uses_percentage_points():
    results = {
        "E01": _mini_result(0.95, 0.94, 0.10, 0.20, 100.0, 5, 3),
        "E03": _mini_result(0.85, 0.84, 0.20, 0.30, 80.0, 8, None),
        "E05": _mini_result(0.75, 0.74, 0.30, 0.40, 70.0, None, None),
    }
    differences = {entry["comparison"]: entry for entry in compute_differences(results)}
    pair = differences["Centralized vs IID-10"]
    assert pair["final_test_accuracy_difference_pp"] == pytest.approx(10.0)
    assert pair["final_validation_accuracy_difference_pp"] == pytest.approx(10.0)
    assert pair["final_test_loss_difference"] == pytest.approx(-0.10)
    assert pair["training_time_difference_seconds"] == pytest.approx(20.0)
    assert pair["near_convergence_step_difference"] == -3
    assert pair["target_reached_step_difference"] is None
    assert differences["IID-10 vs Non-IID-10"]["final_test_accuracy_difference_pp"] == pytest.approx(10.0)


@pytest.mark.skipif(not all((PROJECT_ROOT / path).is_dir() for path in HISTORICAL_RUNS.values()),
                    reason="historical formal runs are not available")
def test_unified_result_from_real_historical_runs():
    base = Config(seed=42)
    centralized = build_result("E01", "fixed", "centralized", PROJECT_ROOT / HISTORICAL_RUNS["E01"])
    federated = build_result("E03", "fixed", "federated", PROJECT_ROOT / HISTORICAL_RUNS["E03"])
    assert centralized["step_type"] == "epoch" and federated["step_type"] == "round"
    assert centralized["total_steps"] == 30 and federated["total_steps"] == 30
    assert centralized["total_processed_samples"] == federated["total_processed_samples"] == 1620000
    assert centralized["total_optimizer_steps"] == 25320
    assert federated["total_optimizer_steps"] == 25500
    assert "total_optimizer_steps" in centralized["derived_fields"]
    assert federated["derived_fields"] == []
    assert centralized["target_reached_step"] == 7
    assert federated["target_reached_step"] is None
    assert centralized["near_convergence_step"] == 14
    assert federated["near_convergence_step"] == 22
    table = comparison.load_step_table(PROJECT_ROOT / HISTORICAL_RUNS["E01"], "centralized")
    hit = next(row for row in accuracy_thresholds(table) if row["threshold"] == 0.95)
    assert hit["step"] == 7 and hit["processed_samples"] == 7 * 54000
    assert validate_run(FIXED_EXPERIMENTS[0], PROJECT_ROOT / HISTORICAL_RUNS["E01"], base,
                        PROJECT_ROOT / "results/analysis/centralized_baseline") == []


@pytest.mark.skipif(not all((PROJECT_ROOT / path).is_dir() for path in HISTORICAL_RUNS.values()),
                    reason="historical formal runs are not available")
def test_write_comparison_outputs_on_historical_subset(tmp_path):
    entries = [{"experiment_id": eid, "experiment_group": "fixed", "method": method,
                "run_dir": PROJECT_ROOT / HISTORICAL_RUNS[eid]}
               for eid, method in (("E01", "centralized"), ("E03", "federated"), ("E05", "federated"))]
    summary = write_comparison_outputs(entries, tmp_path)
    for name in ("fixed_budget_summary.csv", "extended_training_summary.csv",
                 "convergence_comparison.csv", "accuracy_thresholds.csv",
                 "training_budget_comparison.csv", "comparison_summary.json"):
        assert (tmp_path / name).is_file()
    assert "centralized_vs_federated_convergence.png" in summary["figures"]
    assert (tmp_path / "figures" / "centralized_vs_federated_convergence.png").read_bytes().startswith(b"\x89PNG")
    assert summary["experiments"]["E01"]["step_type"] == "epoch"
    assert summary["experiments"]["E03"]["step_type"] == "round"
    differences = {entry["comparison"]: entry for entry in summary["differences"]}
    assert differences["Centralized vs IID-10"]["final_test_accuracy_difference_pp"] == pytest.approx(
        (0.978 - 0.9354) * 100)


def test_postprocessing_failure_marks_experiment_failed(tmp_path, monkeypatch):
    import federated_learning.federated as federated_module

    small = TinyMNIST(60)
    monkeypatch.setattr(federated_module, "load_mnist", lambda root, download: (small, TinyMNIST(20)))

    def boom(*args, **kwargs):
        raise RuntimeError("simulated convergence failure")

    monkeypatch.setattr(federated_module, "_analyze_convergence", boom)
    config = Config(num_clients=2, local_epochs=1, batch_size=16, seed=7,
                    communication_rounds=2, results_dir=tmp_path, device="cpu", validation_ratio=0.1)
    with pytest.raises(RuntimeError, match="simulated convergence failure"):
        run_federated(config, smoke_test=True)
    runs = [path for path in (tmp_path / "federated").iterdir() if path.is_dir()]
    assert len(runs) == 1
    summary = json.loads((runs[0] / "summary.json").read_text(encoding="utf-8"))
    assert summary["experiment_status"] == "failed"
    assert summary["failed_stage"] == "convergence_analysis"
    assert "simulated convergence failure" in summary["error"]
    assert (runs[0] / "history.csv").is_file()


def test_main_experiment_cli_maps_scheduling_arguments(monkeypatch):
    recorded = {}

    def fake_suite(config, suite="fixed", experiment_ids=None, plan_only=False):
        recorded.update({"config": config, "suite": suite, "ids": experiment_ids, "plan_only": plan_only})
        return {"plan_only": plan_only}

    monkeypatch.setattr(run_experiments, "run_experiment_suite", fake_suite)
    assert main(["--mode", "experiment", "--experiment-suite", "extended", "--seed", "7"]) == 0
    assert recorded["suite"] == "extended" and recorded["ids"] is None and recorded["plan_only"] is False
    assert recorded["config"].seed == 7
    assert main(["--mode", "experiment", "--experiment-id", "E02", "--plan-only"]) == 0
    assert recorded["ids"] == ["E02"] and recorded["plan_only"] is True
    assert main(["--mode", "experiment", "--experiment-suite", "all", "--plan-only"]) == 0
    assert recorded["suite"] == "all"
    args = parse_args(["--mode", "experiment", "--experiment-suite", "all", "--plan-only"])
    assert (args.experiment_suite, args.experiment_id, args.plan_only) == ("all", None, True)
