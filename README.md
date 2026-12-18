# TrustGuard-FL

Federated learning experiments for binary network intrusion detection on UNSW-NB15. The study compares pooled, local and federated models, then measures how one client's corrupted labels affect the shared model.

The five clients are simulated from a public benchmark. The code does not connect to live networks or provide secure aggregation or differential privacy.

## Results

Mean macro-F1 over three seeds. Loss is the difference between each method's clean and poisoned score, in percentage points.

| Client split | Method | Clean macro-F1 | Poisoned macro-F1 | Loss (points) |
|---|---|---:|---:|---:|
| IID | FedAvg | 0.818 | 0.743 | 7.47 |
| IID | Coordinate-wise median | 0.816 | 0.813 | 0.39 |
| Non-IID | FedAvg | 0.803 | 0.741 | 6.20 |
| Non-IID | Coordinate-wise median | 0.804 | 0.814 | -0.98 |

![Macro-F1 loss under label flipping for FedAvg and coordinate-wise median, with standard deviation across seeds](reports/figures/defense.png)

*Loss relative to each method’s clean score. Error bars show standard deviation across three seeds.*

Median aggregation had a smaller average loss in these runs. Results varied considerably under non-IID allocation. Clean non-IID FedAvg also flagged 39.33% of normal test flows, so the model is unsuitable for automatic blocking at the fixed 0.5 threshold.

![Confusion matrix for clean non-IID FedAvg, showing mean counts and row rates](reports/figures/confusion.png)

*Clean non-IID FedAvg on the test set. Counts are averaged across three seeds.*

The test features were used to remove exact encoded matches from training. This overlap audit changes the training distribution. The study does not establish performance on independent networks or unseen attack families.

[Research report](reports/TrustGuard-FL-report.pdf) · [Full metrics](reports/tables/summary.csv) · [Paired results](reports/tables/paired.csv) · [Model card](MODEL_CARD.md)

## Run locally

Python 3.12 is used for the archived CPU study. From the repository root on Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.audit_results
python -m scripts.prepare
python -m scripts.run configs/smoke.json --out runs/smoke
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Preparation downloads the public data and checks its hashes. The smoke run uses a small stratified sample after the full overlap audit.

To repeat the full CPU study:

```bash
python -m scripts.run configs/study.json --out runs/study
python -m scripts.render runs/study runs/study-report
```

Use a fresh output directory for each run. The full study takes longer and requires several GB of RAM.

## Repository guide

- `src/data` — dataset validation, encoding and overlap checks
- `src/models` — random forest and neural network training
- `src/federated` — client partitioning and synchronous training
- `src/defenses` and `src/attacks` — aggregation rules and simulated label corruption
- `reports/results` — per-seed metrics, client assignments and saved model states
- `reports/tables` and `reports/figures` — summaries of the archived runs
- `scripts/audit_results.py` — checks archived confusion counts, macro-F1 and paired effects using the standard library

The audit checks internal consistency. It does not retrain models or verify ROC-AUC from predictions.

## Methods and reuse

See the [experiment protocol](EXPERIMENT_PROTOCOL.md) for preprocessing, client allocation, model settings, limitations and HPC instructions. Dataset sources and terms are in [data/README.md](data/README.md).

Code is licensed under [MIT](LICENSE). The dataset has separate terms. Citation metadata is in [CITATION.cff](CITATION.cff).

Mortadha Ghnimi, M.S. Artificial Intelligence, Grand Valley State University
