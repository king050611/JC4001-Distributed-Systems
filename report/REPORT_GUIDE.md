# JC4001 report evidence guide

## 1. Understanding federated learning

Read the FedAvg paper before composing the course summary. Address client/server responsibilities, local SGD, weighted aggregation, label heterogeneity and communication efficiency. Local data stays at the client in this design. Model updates can still disclose information, and the implementation includes no formal privacy mechanism. [McMahan et al. (2017)](https://proceedings.mlr.press/v54/mcmahan17a.html)

## 2. Centralized baseline

Use `src/dataset.py` (`load_mnist`, `split_train_validation`) for normalization and the 54,000/6,000/10,000 split. Use `src/model.py` (`MNISTMLP`) for the 784–200–200–10 network, ReLU activations and 199,210 parameters. The centralized flow (`run_centralized`) uses cross-entropy, SGD and the shared `train_one_epoch` and `evaluate` functions. E01 is the 30-epoch baseline. The official test split is evaluated after training.

## 3. Federated implementation

| Topic | Source evidence |
| --- | --- |
| Seeded IID and label-sorted shards | `federated_learning/partition.py` (`partition_iid`, `partition_non_iid`, `validate_partitions`) |
| Parameter isolation and local SGD | `federated_learning/client.py` (`Client`) and `src/trainer.py` |
| Round state and result collection | `federated_learning/server.py` (`Server.begin_round`, `receive_client_result`, `aggregate_round`) |
| Sample-count weighting | `federated_learning/aggregation.py` (`fedavg`) |
| Multi-round execution and global validation | `federated_learning/federated.py` (`run_federated`) |

For participating clients with local models (w_k) and sample counts (n_k), FedAvg updates the global parameters to Σ((n_k w_k))/Σ((n_k)). Cite the paper when explaining the algorithm. Local accuracy in the history is weighted over client-local predictions. Validation accuracy is measured on the aggregated global model.

## 4. Experiment evidence

All formal runs used seed 42, batch size 64 and SGD learning rate 0.01. Federated runs used one local epoch and full participation. See the [original manifest](../results/comparison/run_20261217_203512_6o2fr0tv/experiment_manifest.json) for exact configurations, run paths and artifact hashes.

| ID | Mode | Clients | Steps | Test accuracy | SGD updates | Near convergence | Plateau |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| E01 | centralized | — | 30 | 97.80% | 25,320 | 14 | Not Confirmed |
| E02 | iid | 5 | 30 | 95.30% | 25,350 | 23 | Not Confirmed |
| E03 | iid | 10 | 30 | 93.54% | 25,500 | 22 | Not Confirmed |
| E04 | iid | 20 | 30 | 91.64% | 25,800 | 23 | Not Confirmed |
| E05 | non-iid | 10 | 30 | 83.92% | 25,500 | 28 | Not Confirmed |
| E06 | non-iid | 5 | 30 | 84.70% | 25,350 | 27 | Not Confirmed |
| E07 | non-iid | 20 | 30 | 86.15% | 25,800 | 28 | Not Confirmed |
| C01 | centralized | — | 100 | 97.93% | 84,400 | 16 | Confirmed |
| C02 | iid | 10 | 100 | 96.53% | 85,000 | 73 | Confirmed |
| C03 | non-iid | 10 | 100 | 91.12% | 85,000 | 83 | Not Sustained |

- Use the [comparison folder](../results/comparison/run_20261217_203512_6o2fr0tv/) for the fixed-budget, extended-training, threshold and convergence tables. Use `figures/` for client-count training accuracy and loss, IID/non-IID curves, fixed-budget test accuracy and extended training. A [report-ready training cost figure](../results/delivery/training_cost_comparison.png) uses the same data and gives the tick labels more space.
- Use `results/federated/partitions/` for six matched label distributions and heatmaps. The index digests link these partitions to the federated run summaries.
- The 30-step runs processed 1,620,000 samples each. The 100-step runs processed 5,400,000 samples each. Compare optimizer updates and measured CPU time alongside epochs and rounds.

## 5. Interpretation prompts

| Observed evidence | Possible explanation | Experimental limitation |
| --- | --- | --- |
| IID accuracy fell from 95.30% to 93.54% to 91.64% as client count rose from 5 to 10 to 20. | Smaller local datasets alter each client's SGD trajectory and reduce its updates per round. | Client count and local optimization budget both change. |
| IID exceeded matched non-IID runs by 10.60, 9.62 and 5.49 percentage points. | Label skew can induce client drift. | Fixed shards per client changes label diversity across client counts. |
| From 30 to 100 steps, test accuracy rose by 0.13 pp centrally, 2.99 pp for IID-10 and 7.20 pp for non-IID-10. | The centralized baseline may enter diminishing returns earlier. | A single seed and two budgets provide no uncertainty estimate. |
| Extended runs approached their own validation peaks at steps 16, 73 and 83. Plateau starts were 89 and 95 for centralized and IID-10. The non-IID-10 plateau was not sustained. | Later local updates can continue to improve global validation metrics. | Near convergence uses 99% of each run's own peak and a patience window. It differs from a shared validation threshold. |
| IID-5 reached 95.30% on the test split while its validation curve stayed below 95%. | The splits differ in sample composition. | Threshold attainment is computed on validation history. |

Times describe serial CPU simulation. The project does not measure network overhead or parallel client performance.

## 6. Coursework and submission checklist

| Coursework item | Status and evidence |
| --- | --- |
| Understanding FL (5) | Independent student summary pending. Use Part 1 references. |
| MNIST (5), neural network (5), centralized training (5) | Implemented and verified through the dataset/model tests and E01/C01. |
| Client and partition (10), local training (5), aggregation (10), communication rounds (5) | Implemented and verified through the partition, federated and aggregation tests and federated histories. |
| Client count (10), IID vs non-IID (10), performance comparison (5) | Verified with E02–E07, E01 and the extended runs. |
| Project report (25) | The student writes, cites and submits the final English report. |

The delivery ZIP contains project source, tests, dependency declarations, technical documents, verified histories, models, figures and checksums. Before submission, confirm the course portal's format and size requirements and add the independently authored report. MNIST downloads on first use.

## References

- [McMahan et al. (2017), Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html) for FedAvg and the MNIST 2NN design.
- [LeCun et al. (1998), Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791) and the [Torchvision MNIST loader](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html) for dataset context and loading.
- [PyTorch SGD documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) for optimizer behaviour.
