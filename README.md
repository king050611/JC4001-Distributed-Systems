# JC4001 Distributed Systems

V2.7 compares centralized learning with synchronous FedAvg on MNIST. Both methods use the same 54,000 training images, 6,000 validation images, 10,000 official test images, and 199,210-parameter MLP. The shared model has two 200-unit ReLU layers and returns logits for cross-entropy. Training uses SGD.

## System architecture

| Path | Responsibility |
| --- | --- |
| `main.py`, `config.py` | Command-line modes, validated configuration and device setup |
| `src/` | Dataset and split handling, model, checkpoint verification, training and evaluation |
| `centralized_learning/` | Single-model training with the full training split |
| `federated_learning/` | IID and shard-based non-IID partitioning, local SGD, round coordination and sample-weighted FedAvg |
| `experiments/` | Experiment scheduling, read-only reuse checks, convergence analysis and comparison plots |
| `tests/`, `report/` | Automated tests, freeze records and report evidence |

Each federated round starts from one global model. The server verifies client results, weights their parameters by the number of local examples, then validates the updated global model. The standalone partition and framework checks can be run with `--mode partition` and `--mode federated-check`.

## Installation and quick start

Python 3.11 or newer is recommended. The recorded CPU environment used Python 3.13.7, PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, NumPy 2.5.4, Matplotlib 3.11.2 and pytest 9.2.0.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python main.py --mode check --device cpu
python -m pytest -q
```

The initial check downloads MNIST to `data/MNIST` if needed. Add `--no-download` when the cache is available. In PyCharm, select the virtual environment interpreter, use `main.py` as the script and set the working directory to the repository root. Running the script with no arguments performs the check. Add the arguments below to run an experiment.

## Training

```powershell
python main.py --mode centralized --epochs 30 --device cpu --seed 42 --no-download
python main.py --mode federated --partition-type iid --num-clients 10 --local-epochs 1 --communication-rounds 30 --device cpu --seed 42 --no-download
python main.py --mode federated --partition-type non-iid --num-clients 10 --shards-per-client 2 --local-epochs 1 --communication-rounds 30 --device cpu --seed 42 --no-download
```

The defaults include batch size 64 and learning rate 0.01. Validation runs after every epoch or round. A formal run evaluates the final checkpoint on the official test split. Federated training curves describe sample-weighted local predictions, while validation curves describe the server's global model. `--device auto` selects CUDA when available, otherwise CPU.

## Experiment reproduction

```powershell
python main.py --mode experiment --experiment-suite all --plan-only --no-download
python -m experiments.comparison --manifest results/comparison/run_20261217_203512_6o2fr0tv/experiment_manifest.json --output-dir results/comparison/reproduced
```

The plan checks existing results without starting training. The comparison command verifies the manifest's artifact hashes and regenerates tables and figures from the recorded histories in an empty output directory. To run the prescribed training matrix, omit `--plan-only`. Any experiment without a reusable result will train. Choose `fixed` or `extended` for a smaller suite, or use `--experiment-id E03` for one configuration.

## Results and limitations

Run histories, summaries and model weights are stored in `results/centralized` and `results/federated`. The formal comparison contains seven 30-step and three 100-step experiments. See the [freeze record](report/BASELINE_FREEZE.md), [evidence guide](report/REPORT_GUIDE.md) and [SHA-256 inventory](report/V2.6_SHA256SUMS.txt). The source repository ignores datasets and generated results. The evidence archive preserves their project-relative result paths.

Formal experiments use one seed, one CPU and sequential clients. There is no estimate of network speed or variation across seeds. Client counts change both local update budgets and the label composition of the non-IID shards. The near-convergence measure refers to each run's own best validation accuracy and is distinct from reaching a common validation threshold.
