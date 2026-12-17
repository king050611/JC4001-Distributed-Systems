"""Experiment scheduling, provenance and result validation."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import subprocess
import tempfile

import torch

from centralized_learning.centralized import run_centralized
from config import Config, PROJECT_ROOT
from experiments.comparison import write_comparison_outputs
from experiments.convergence import read_history, analyze_history
from federated_learning.federated import run_federated
from src.model import MNISTMLP, state_dict_digest, validate_state_dict


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    method: str
    steps: int
    num_clients: int = 10
    partition_type: str = "iid"
    group: str = "fixed"


FIXED_EXPERIMENTS = (
    ExperimentSpec("E01", "centralized", 30, 0, "centralized"),
    ExperimentSpec("E02", "federated", 30, 5, "iid"),
    ExperimentSpec("E03", "federated", 30, 10, "iid"),
    ExperimentSpec("E04", "federated", 30, 20, "iid"),
    ExperimentSpec("E05", "federated", 30, 10, "non-iid"),
    ExperimentSpec("E06", "federated", 30, 5, "non-iid"),
    ExperimentSpec("E07", "federated", 30, 20, "non-iid"),
)

EXTENDED_EXPERIMENTS = (
    ExperimentSpec("C01", "centralized", 100, 0, "centralized", group="extended"),
    ExperimentSpec("C02", "federated", 100, 10, "iid", group="extended"),
    ExperimentSpec("C03", "federated", 100, 10, "non-iid", group="extended"),
)

ALL_EXPERIMENTS = FIXED_EXPERIMENTS + EXTENDED_EXPERIMENTS
EXPERIMENTS_BY_ID = {spec.experiment_id: spec for spec in ALL_EXPERIMENTS}

# Explicitly specified historical runs (never selected by score or directory pattern).
HISTORICAL_RUNS = {
    "E01": "results/centralized/run_20261213_220357_seed42_2zz_9_ye",
    "E03": "results/federated/run_20261217_181503_iid_clients10_seed42_lkv5vfs_",
    "E05": "results/federated/run_20261217_182001_non-iid_clients10_seed42_qxphas6n",
}
# The V2.1 convergence analysis was saved outside its run directory.
HISTORICAL_ANALYSIS = {"E01": "results/analysis/centralized_baseline"}

MAX_PROBLEM_LIST = 8


def select_specs(suite="fixed", experiment_ids=None):
    if experiment_ids is not None:
        ids = [experiment_ids] if isinstance(experiment_ids, str) else list(experiment_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate experiment IDs")
        unknown = [experiment_id for experiment_id in ids if experiment_id not in EXPERIMENTS_BY_ID]
        if unknown:
            raise ValueError("Unknown experiment_id: " + ", ".join(unknown))
        return tuple(EXPERIMENTS_BY_ID[experiment_id] for experiment_id in ids)
    if suite == "fixed":
        return FIXED_EXPERIMENTS
    if suite == "extended":
        return EXTENDED_EXPERIMENTS
    if suite == "all":
        return ALL_EXPERIMENTS
    raise ValueError("experiment_suite must be fixed, extended or all")


def experiment_config(base_config, spec):
    """Build the training config for one experiment; scheduling options stay outside Config."""
    config = replace(base_config, device="cpu", local_epochs=1, client_fraction=1.0)
    if spec.method == "centralized":
        return replace(config, centralized_epochs=spec.steps)
    return replace(config, num_clients=spec.num_clients, partition_type=spec.partition_type,
                   communication_rounds=spec.steps)


def execute_experiment(base_config, spec):
    config = experiment_config(base_config, spec)
    if spec.method == "centralized":
        return run_centralized(config)
    if spec.method == "federated":
        return run_federated(config, smoke_test=False)
    raise ValueError(f"Unsupported method: {spec.method}")


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes(run_dir, analysis_dir=None):
    """SHA-256 of the raw result files that a comparison can be traced back to."""
    run_dir = Path(run_dir)
    analysis_dir = Path(analysis_dir) if analysis_dir else run_dir / "analysis"
    hashes = {}
    for name in ("history.csv", "client_history.csv", "summary.json", "model.pt",
                 "accuracy.png", "loss.png"):
        path = run_dir / name
        if path.is_file():
            hashes[name] = _sha256_file(path)
    for name in ("convergence_summary.json", "convergence_accuracy.png", "convergence_loss.png"):
        path = analysis_dir / name
        if path.is_file():
            hashes[f"analysis/{name}"] = _sha256_file(path)
    return hashes


def validate_artifact_hashes(expected, run_dir, analysis_dir=None):
    if not isinstance(expected, dict) or not expected:
        return ["missing artifact hashes"]
    actual = artifact_hashes(run_dir, analysis_dir)
    return [f"artifact SHA-256 mismatch: {name}" for name in expected.keys() | actual.keys()
            if expected.get(name) != actual.get(name)]


def _relative_path(path):
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(Path(path).resolve())


def _close(left, right, tol=1e-9):
    try:
        return math.isclose(float(left), float(right), rel_tol=0, abs_tol=tol)
    except (TypeError, ValueError):
        return False


def validate_run(spec, run_dir, base_config, analysis_dir=None):
    """Return a list of problems; an empty list means this run can be reused for spec."""
    run_dir = Path(run_dir)
    problems = []
    if not run_dir.is_dir():
        return [f"run directory not found: {run_dir}"]
    for name in ("history.csv", "summary.json", "model.pt", "accuracy.png", "loss.png"):
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"missing or empty artifact: {name}")
    if problems:
        return problems
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        with (run_dir / "history.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
    except (OSError, ValueError) as exc:
        return [f"unreadable result files: {exc}"]
    if not isinstance(summary, dict) or summary.get("run_id") != run_dir.name:
        return ["summary identity does not match the run directory"]
    if not _close(summary.get("test_accuracy"), summary.get("test_accuracy")) or not (
            0 <= float(summary["test_accuracy"]) <= 1):
        problems.append("invalid test_accuracy")
    if not _close(summary.get("test_loss"), summary.get("test_loss")) or float(summary["test_loss"]) < 0:
        problems.append("invalid test_loss")

    if spec.method == "federated":
        if summary.get("experiment_status") != "completed":
            problems.append(f"experiment_status is {summary.get('experiment_status')!r}")
        if summary.get("experiment_type") != "formal":
            problems.append("reused federated run is not a formal experiment")
        if summary.get("smoke_test") is not False:
            problems.append("smoke test results cannot be reused as formal experiments")
    else:
        status = summary.get("experiment_status")
        if status is not None and status != "completed":
            problems.append(f"experiment_status is {status!r}")
        if summary.get("experiment_type") == "smoke_test" or summary.get("smoke_test") is True:
            problems.append("smoke test results cannot be reused as formal experiments")

    expectations = {
        "seed": base_config.seed, "batch_size": base_config.batch_size,
        "learning_rate": base_config.learning_rate, "target_accuracy": base_config.target_accuracy,
        "model_name": "MNISTMLP", "model_parameters": 199210, "optimizer": "SGD",
        "criterion": "CrossEntropyLoss", "train_samples": 54000, "validation_samples": 6000,
        "test_samples": 10000, "device": "cpu",
    }
    for key, expected in expectations.items():
        actual = summary.get(key)
        if key in ("learning_rate", "target_accuracy"):
            same = _close(actual, expected)
        else:
            same = actual == expected
        if not same:
            problems.append(f"summary {key}={actual!r} does not match {expected!r}")

    if spec.method == "federated":
        for key, expected in (("partition_type", spec.partition_type), ("num_clients", spec.num_clients),
                              ("local_epochs", 1), ("client_fraction", 1.0),
                              ("communication_rounds", spec.steps), ("completed_rounds", spec.steps),
                              ("shards_per_client", base_config.shards_per_client)):
            if summary.get(key) != expected:
                problems.append(f"summary {key}={summary.get(key)!r} does not match {expected!r}")
        if summary.get("model_reload_verified") is not True:
            problems.append("model reload was not verified")
    else:
        if summary.get("epochs") != spec.steps:
            problems.append(f"summary epochs={summary.get('epochs')!r} does not match {spec.steps}")
        if not _close(summary.get("validation_ratio"), base_config.validation_ratio):
            problems.append("summary validation_ratio does not match config")
        if summary.get("test_samples_evaluated") != 10000:
            problems.append("test evaluation does not cover the full test split")

    step_key = "epoch" if spec.method == "centralized" else "round"
    if len(rows) != spec.steps:
        problems.append(f"history has {len(rows)} rows, expected {spec.steps}")
    try:
        steps = [int(row[step_key]) for row in rows]
        if steps != list(range(1, spec.steps + 1)):
            problems.append("history steps are not consecutive from 1")
    except (KeyError, ValueError, TypeError):
        problems.append("history step column is missing or invalid")

    metric_fields = ("train_loss", "train_accuracy", "validation_loss", "validation_accuracy")
    for index, row in enumerate(rows, start=1):
        for field in metric_fields:
            try:
                value = float(row[field])
            except (KeyError, ValueError, TypeError):
                problems.append(f"history row {index} has invalid {field}")
                continue
            if not math.isfinite(value):
                problems.append(f"history row {index} has non-finite {field}")
            elif "accuracy" in field and not 0 <= value <= 1:
                problems.append(f"history row {index} accuracy {field} is outside [0, 1]")
            elif "loss" in field and value < 0:
                problems.append(f"history row {index} has negative {field}")

    if rows:
        last = rows[-1]
        for history_key, summary_key in (("validation_accuracy", "final_validation_accuracy"),
                                         ("validation_loss", "final_validation_loss"),
                                         ("train_accuracy", "final_train_accuracy"),
                                         ("train_loss", "final_train_loss")):
            if not _close(last.get(history_key), summary.get(summary_key)):
                problems.append(f"final {history_key} does not match summary")

        if spec.method == "federated":
            try:
                processed = sum(int(row["processed_samples"]) for row in rows)
                if processed != spec.steps * 54000:
                    problems.append(f"total processed samples {processed} != {spec.steps * 54000}")
                per_round = math.ceil((54000 / spec.num_clients) / base_config.batch_size) * spec.num_clients
                for row in rows:
                    if int(row["train_samples"]) != 54000 or int(row["processed_samples"]) != 54000:
                        problems.append("round sample counts are not 54,000")
                        break
                    if int(row["participating_clients"]) != spec.num_clients:
                        problems.append("participating_clients does not match spec")
                        break
                    if int(row["optimizer_steps"]) != per_round:
                        problems.append(f"optimizer steps per round {row['optimizer_steps']} != {per_round}")
                        break
                if summary.get("total_processed_samples") != processed:
                    problems.append("summary total_processed_samples does not match history")
                total_steps = sum(int(row["optimizer_steps"]) for row in rows)
                if summary.get("total_optimizer_steps") != total_steps:
                    problems.append("summary total_optimizer_steps does not match history")
            except (KeyError, ValueError, TypeError):
                problems.append("federated history is missing required columns")
        else:
            try:
                processed = sum(int(row["train_samples"]) for row in rows)
                if any(int(row["train_samples"]) != 54000 or int(row["validation_samples"]) != 6000
                       for row in rows):
                    problems.append("centralized history has incorrect split sizes")
                if processed != spec.steps * 54000:
                    problems.append(f"total processed samples {processed} != {spec.steps * 54000}")
            except (KeyError, ValueError, TypeError):
                problems.append("centralized history is missing sample counts")

    if spec.method == "federated":
        client_history = run_dir / "client_history.csv"
        if not client_history.is_file() or client_history.stat().st_size == 0:
            problems.append("missing client_history.csv")
        else:
            try:
                with client_history.open(encoding="utf-8", newline="") as file:
                    client_rows = list(csv.DictReader(file))
                if len(client_rows) != spec.steps * spec.num_clients:
                    problems.append(f"client_history has {len(client_rows)} rows, "
                                    f"expected {spec.steps * spec.num_clients}")
                if client_rows:
                    required = ("round", "client_id", "num_samples", "processed_samples",
                                "local_epochs", "train_accuracy", "train_loss",
                                "training_time_seconds", "initial_global_state_sha256", "optimizer_steps")
                    missing = [name for name in required if name not in client_rows[0]]
                    if missing:
                        problems.append("client_history missing columns: " + ", ".join(missing))
                    else:
                        by_round = {}
                        for row in client_rows:
                            by_round.setdefault(int(row["round"]), []).append(row)
                        for round_id, history in enumerate(rows, 1):
                            round_rows = by_round.get(round_id, [])
                            if {int(row["client_id"]) for row in round_rows} != set(range(spec.num_clients)):
                                problems.append(f"client_history round {round_id} has {len(round_rows)} rows")
                                break
                            if sum(int(row["num_samples"]) for row in round_rows) != 54000:
                                problems.append(f"client_history round {round_id} sample total is not 54000")
                                break
                            if len({row["initial_global_state_sha256"] for row in round_rows}) != 1:
                                problems.append(f"client_history round {round_id} digests differ")
                                break
                            if any(int(row["local_epochs"]) != 1 for row in round_rows):
                                problems.append("client_history local_epochs is not 1")
                                break
                            if any(int(row["num_samples"]) <= 0
                                   or int(row["processed_samples"]) != int(row["num_samples"])
                                   or int(row["optimizer_steps"]) != math.ceil(
                                       int(row["num_samples"]) / base_config.batch_size)
                                   or not 0 <= float(row["train_accuracy"]) <= 1
                                   or not 0 <= float(row["train_loss"]) < math.inf
                                   or not 0 <= float(row["training_time_seconds"]) < math.inf
                                   for row in round_rows):
                                problems.append(f"invalid client metrics in round {round_id}")
                                break
                            for field in ("processed_samples", "optimizer_steps"):
                                if sum(int(row[field]) for row in round_rows) != int(history[field]):
                                    problems.append(f"client_history {field} differs in round {round_id}")
            except (OSError, ValueError, KeyError, TypeError):
                problems.append("client_history.csv is unreadable")

    try:
        state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        model = MNISTMLP()
        validate_state_dict(model, state)
        parameters = sum(value.numel() for value in state.values())
        if parameters != 199210:
            problems.append(f"model has {parameters} parameters")
        if spec.method == "federated":
            if state_dict_digest(state) != summary.get("final_global_state_sha256"):
                problems.append("saved model digest does not match summary")
            from federated_learning.server import Server
            fresh = Server(experiment_config(base_config, spec), "cpu")
            if state_dict_digest(fresh.get_global_parameters()) != summary.get("initial_global_state_sha256"):
                problems.append("initial global state digest does not match the configured seed")
    except Exception as exc:
        problems.append(f"model.pt could not be verified: {type(exc).__name__}: {exc}")

    analysis_dir = Path(analysis_dir) if analysis_dir else run_dir / "analysis"
    convergence_path = analysis_dir / "convergence_summary.json"
    if not convergence_path.is_file():
        problems.append(f"missing convergence analysis: {convergence_path}")
    else:
        try:
            convergence = json.loads(convergence_path.read_text(encoding="utf-8"))
            expected_label = "Epoch" if spec.method == "centralized" else "Round"
            time_key = "epoch_time_seconds" if spec.method == "centralized" else "round_time_seconds"
            expected = analyze_history(read_history(run_dir / "history.csv", step_key=step_key,
                                                    time_key=time_key),
                                       step_label=expected_label, target_accuracy=base_config.target_accuracy)
            expected.update(source_run_id=run_dir.name, final_test_accuracy=summary["test_accuracy"],
                            total_training_time_seconds=summary["total_training_time_seconds"])
            for key, value in expected.items():
                actual = convergence.get(key)
                equal = _close(actual, value) if type(value) is float else actual == value
                if key not in convergence or not equal:
                    problems.append(f"convergence {key} does not match recomputed history")
            for key, digest in convergence.get("source_files", {}).items():
                if key not in ("history.csv", "summary.json") or _sha256_file(run_dir / key) != digest:
                    problems.append(f"convergence source SHA-256 mismatch: {key}")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            problems.append("convergence_summary.json is unreadable")

    return problems[:MAX_PROBLEM_LIST]


def _registry_path(base_config):
    return PROJECT_ROOT / base_config.results_dir / "comparison" / "experiment_registry.json"


def _load_registry(path):
    if Path(path).is_file():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("experiments"), dict):
                return data
        except (OSError, ValueError):
            pass
    return {"experiments": {}}


def _save_registry(path, registry):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    registry["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    Path(path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")


def _candidate_for(spec, registry):
    entry = registry["experiments"].get(spec.experiment_id)
    if entry:
        run_dir = Path(entry["run_directory"])
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
        analysis_dir = Path(entry.get("analysis_directory", str(run_dir / "analysis")))
        if not analysis_dir.is_absolute():
            analysis_dir = PROJECT_ROOT / analysis_dir
        return {"run_dir": run_dir, "analysis_dir": analysis_dir, "artifacts": entry.get("artifacts")}
    if spec.experiment_id in HISTORICAL_RUNS:
        run_dir = PROJECT_ROOT / HISTORICAL_RUNS[spec.experiment_id]
        analysis_dir = (PROJECT_ROOT / HISTORICAL_ANALYSIS[spec.experiment_id]
                        if spec.experiment_id in HISTORICAL_ANALYSIS else run_dir / "analysis")
        return {"run_dir": run_dir, "analysis_dir": analysis_dir, "source": "historical"}
    return None


def _run_directory(base_config, spec, summary):
    kind = "centralized" if spec.method == "centralized" else "federated"
    return PROJECT_ROOT / base_config.results_dir / kind / summary["run_id"]


def _code_version():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT),
                              capture_output=True, text=True, timeout=15).stdout.strip()
        return {"git_head": head or None, "package_version": "V2.7"}
    except (OSError, subprocess.SubprocessError):
        return {"git_head": None, "package_version": "V2.7"}


def _manifest_record(spec, run_dir, analysis_dir, source, status, error=None, summary=None):
    record = {
        "experiment_id": spec.experiment_id,
        "experiment_spec": asdict(spec),
        "run_id": summary.get("run_id") if summary else None,
        "run_directory": _relative_path(run_dir) if run_dir else None,
        "analysis_directory": _relative_path(analysis_dir) if analysis_dir else None,
        "source": source,
        "status": status,
        "error": error,
    }
    if run_dir and Path(run_dir).is_dir() and status == "completed":
        record["artifacts"] = artifact_hashes(run_dir, analysis_dir)
    return record


def run_experiment_suite(base_config, suite="fixed", experiment_ids=None, plan_only=False):
    """Validate/reuse or execute the requested experiments, then write the comparison outputs."""
    specs = select_specs(suite, experiment_ids)
    registry_path = _registry_path(base_config)
    registry = _load_registry(registry_path)

    reusable = {}
    for spec in specs:
        candidate = _candidate_for(spec, registry)
        if candidate is not None:
            problems = validate_run(spec, candidate["run_dir"], base_config, candidate["analysis_dir"])
            if candidate.get("artifacts") is not None:
                problems.extend(validate_artifact_hashes(candidate["artifacts"], candidate["run_dir"],
                                                         candidate["analysis_dir"]))
            if not problems:
                reusable[spec.experiment_id] = candidate
                if plan_only:
                    logging.info("PLAN | %s | REUSE | %s", spec.experiment_id,
                                 _relative_path(candidate["run_dir"]))
                continue
            logging.info("PLAN | %s | previous result rejected: %s", spec.experiment_id,
                         "; ".join(problems[:2]))
        if plan_only:
            logging.info("PLAN | %s | %s | steps=%d | clients=%s | %s | %s", spec.experiment_id,
                         spec.method, spec.steps, spec.num_clients, spec.partition_type,
                         "would run (no reusable result)")
    if plan_only:
        return {"plan_only": True,
                "specs": [asdict(spec) for spec in specs],
                "reusable": sorted(reusable)}

    comparison_root = PROJECT_ROOT / base_config.results_dir / "comparison"
    comparison_root.mkdir(parents=True, exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(dir=comparison_root,
                                       prefix=f"run_{datetime.now():%Y%m%d_%H%M%S}_"))
    logging.info("Experiment suite '%s' | %d experiment(s) | output %s", suite, len(specs), output_dir.name)

    records = []
    failed = []
    for spec in specs:
        if spec.experiment_id in reusable:
            candidate = reusable[spec.experiment_id]
            summary = json.loads((Path(candidate["run_dir"]) / "summary.json").read_text(encoding="utf-8"))
            record = _manifest_record(spec, candidate["run_dir"], candidate["analysis_dir"],
                                      "reused", "completed", summary=summary)
            records.append(record)
            registry["experiments"][spec.experiment_id] = {
                "experiment_id": spec.experiment_id, "run_id": summary.get("run_id"),
                "run_directory": _relative_path(candidate["run_dir"]),
                "analysis_directory": _relative_path(candidate["analysis_dir"]),
                "source": "reused", "artifacts": record["artifacts"],
            }
            logging.info("REUSED %s | %s | validated %s", spec.experiment_id, record["run_id"],
                         record["run_directory"])
            continue

        logging.info("RUNNING %s | %s | steps=%d | clients=%s | partition=%s", spec.experiment_id,
                     spec.method, spec.steps, spec.num_clients, spec.partition_type)
        try:
            summary = execute_experiment(base_config, spec)
            run_dir = _run_directory(base_config, spec, summary)
            analysis_dir = run_dir / "analysis"
            problems = validate_run(spec, run_dir, base_config, analysis_dir)
            if problems:
                raise RuntimeError("new run failed validation: " + "; ".join(problems))
            record = _manifest_record(spec, run_dir, analysis_dir, "new", "completed", summary=summary)
            registry["experiments"][spec.experiment_id] = {
                "experiment_id": spec.experiment_id, "run_id": summary.get("run_id"),
                "run_directory": _relative_path(run_dir),
                "analysis_directory": _relative_path(analysis_dir),
                "source": "new", "artifacts": record["artifacts"],
            }
            _save_registry(registry_path, registry)
            records.append(record)
            logging.info("COMPLETED %s | %s", spec.experiment_id, summary.get("run_id"))
        except Exception as exc:
            logging.error("FAILED %s | %s: %s", spec.experiment_id, type(exc).__name__, exc)
            records.append(_manifest_record(spec, None, None, "new", "failed",
                                            error=f"{type(exc).__name__}: {exc}"))
            failed.append(spec.experiment_id)

    _save_registry(registry_path, registry)
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "suite": suite,
        "requested_experiment_ids": [spec.experiment_id for spec in specs],
        "code_version": _code_version(),
        "experiments": records,
        "comparison_status": "skipped" if failed else "pending",
    }
    manifest_path = output_dir / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if failed:
        raise RuntimeError("Failed experiments: " + ", ".join(failed))

    entries = [{"experiment_id": record["experiment_id"], "experiment_group": spec.group,
                "method": spec.method, "run_dir": PROJECT_ROOT / record["run_directory"]}
               for spec, record in zip(specs, records)]
    if entries:
        try:
            write_comparison_outputs(entries, output_dir)
        except Exception as exc:
            manifest.update(comparison_status="failed", comparison_error=str(exc))
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            raise
        manifest["comparison_status"] = "completed"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        logging.info("Comparison outputs written to %s", output_dir)
    return {"manifest": manifest, "comparison_directory": str(output_dir),
            "experiment_ids": [record["experiment_id"] for record in records]}


def format_plan(plan):
    lines = []
    for spec in plan["specs"]:
        status = "REUSE" if spec["experiment_id"] in plan.get("reusable", []) else "RUN"
        lines.append(f"{spec['experiment_id']} | {spec['method']} | steps={spec['steps']} | "
                     f"clients={spec['num_clients']} | {spec['partition_type']} | {status}")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(format_plan(run_experiment_suite(Config(), suite="all", plan_only=True)))
