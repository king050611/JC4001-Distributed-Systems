"""Run the JC4001 checks and experiment entry points."""

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import platform
import tempfile

from config import Config, PROJECT_ROOT, initialize_runtime

PROJECT_TITLE = "JC4001 Distributed Systems: Centralized and Federated Learning v2.7"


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
    parser.add_argument("--communication-rounds", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--experiment-suite", choices=("fixed", "extended", "all"))
    parser.add_argument("--experiment-id")
    parser.add_argument("--plan-only", action="store_true")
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


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    overrides = {field: value for field, value in vars(args).items()
                 if field not in ("mode", "smoke_test", "experiment_suite", "experiment_id",
                                  "plan_only") and value is not None}
    try:
        config = replace(Config(), **overrides)
        if args.mode == "centralized":
            from centralized_learning.centralized import run_centralized

            run_centralized(config)
        elif args.mode == "partition":
            from federated_learning.partition import run_partition

            run_partition(config)
        elif args.mode == "federated-check":
            from federated_learning.federated import run_framework_check

            run_framework_check(config)
        elif args.mode == "federated":
            from federated_learning.federated import run_federated

            run_federated(config, smoke_test=args.smoke_test)
        elif args.mode == "experiment":
            from experiments.run_experiments import run_experiment_suite

            experiment_ids = None if args.experiment_id is None else [args.experiment_id]
            run_experiment_suite(config, suite=args.experiment_suite or "fixed",
                                 experiment_ids=experiment_ids, plan_only=args.plan_only)
        else:
            check(config)
            logging.info("Step 1 PASS")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        logging.error("%s FAIL | %s", args.mode, exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
