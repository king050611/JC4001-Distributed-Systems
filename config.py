"""Project paths and initial experiment settings."""

from dataclasses import dataclass
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    seed: int = 42
    device: str = "auto"
    batch_size: int = 64
    learning_rate: float = 0.01
    centralized_epochs: int = 30
    num_clients: int = 10
    local_epochs: int = 1
    communication_rounds: int = 30
    client_fraction: float = 1.0
    partition_type: str = "iid"
    shards_per_client: int = 2
    validation_ratio: float = 0.1
    target_accuracy: float = 0.95
    data_dir: Path = PROJECT_ROOT / "data"
    results_dir: Path = PROJECT_ROOT / "results"
    download: bool = True

    def __post_init__(self):
        if type(self.download) is not bool:
            raise ValueError("download must be a boolean")
        for name in ("data_dir", "results_dir"):
            path = getattr(self, name)
            if not isinstance(path, (str, Path)) or not str(path).strip() or "\x00" in str(path):
                raise ValueError(f"{name} must be a directory path")
            directory = PROJECT_ROOT / path
            if any(parent.is_file() for parent in (directory, *directory.parents)):
                raise ValueError(f"{name} must point to a directory")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda")
        if self.partition_type not in ("iid", "non-iid"):
            raise ValueError("partition_type must be iid or non-iid")

        for name in ("batch_size", "centralized_epochs", "num_clients", "local_epochs",
                     "communication_rounds", "shards_per_client"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        for name in ("learning_rate", "validation_ratio", "client_fraction", "target_accuracy"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < math.inf:
                raise ValueError(f"{name} must be positive and finite")
        if self.validation_ratio >= 1:
            raise ValueError("validation_ratio must be below 1")
        if self.client_fraction > 1:
            raise ValueError("client_fraction must be at most 1")
        if self.target_accuracy > 1:
            raise ValueError("target_accuracy must be at most 1")


def initialize_runtime(config: Config) -> str:
    import random

    import numpy as np
    import torch

    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Use --device cpu or auto.")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    return device
