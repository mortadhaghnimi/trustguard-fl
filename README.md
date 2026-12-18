# TrustGuard-FL: Trustworthy Federated Learning for Network Intrusion and Anomaly Detection

**Mortadha Ghnimi**<br>
M.S. Artificial Intelligence, Grand Valley State University<br>
GitHub · `https://github.com/mortadhaghnimi` &nbsp; | &nbsp; Portfolio · `https://mortadhaghnimi.github.io`

[How to cite this project](CITATION.cff)

A reproducible PyTorch study of binary attack detection across five simulated clients. **Clean FedAvg reached 0.803 macro-F1 on heterogeneous clients but flagged 39.33% of normal flows.** Median aggregation limited damage in the IID label-flipping experiment. Results varied sharply with client composition.

[Research report](reports/TrustGuard-FL-report.pdf) · [Model card](MODEL_CARD.md) · [Dataset protocol](data/README.md) · [Full metrics](reports/tables/summary.csv) · [Paired effects](reports/tables/paired.csv)

## Motivation and questions

Experience with Cisco logs, CSV monitoring workflows and Random Forest classification during a network operations internship at Tunisie Telecom motivated this self-directed research project. All experiments use public UNSW-NB15 data. No company traffic, internal systems, tools or proprietary information were used.

1. How does collaborative training compare with pooled and isolated models?
2. How much does performance change under category and client-size skew?
3. How sensitive is sample-weighted averaging to one client with corrupted labels?
4. Does coordinate-wise median reduce loss relative to its own clean baseline?
5. Which input fields influence the global model's decisions?
6. How do detection, false alarms and model traffic trade off?

## Quick start

Use Python 3.12 from the repository root. Tested on Linux with CPU PyTorch 2.6.0. On Windows, activate the virtual environment with .venv\\Scripts\\Activate.ps1 in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.prepare
python -m scripts.run configs/smoke.json --out runs/smoke
python -m scripts.render runs/smoke runs/smoke-report
```

To independently check the archived confusion counts, macro-F1 values, paired effects and summary statistics without installing dependencies, run:

```bash
python -m scripts.audit_results
```

This checks internal consistency of the archived tables. It does not retrain models or independently verify AUC, feature importance, or raw data provenance.

Tests and rendering the bundled results work offline. Preparation downloads approximately 47 MB, checks SHA-256 and reports the complete audit. Even smoke mode audits both full files first, then draws stratified 2,000-row samples from each side with seed 719 and trains for two rounds. Allow several GB of RAM. Use a fresh output path per run to protect previous evidence.

### Reproduce or extend

```bash
# Regenerate six figures (PDF + PNG) and all CSV tables from included evidence
python -m scripts.render reports/results reports

# Repeat the entire published CPU experiment
python -m scripts.run configs/study.json --out runs/study
python -m scripts.render runs/study runs/study-report

# Independent subsets, each with the configured seeds
python -m scripts.run configs/study.json --stage central --out runs/central
python -m scripts.run configs/study.json --stage iid --out runs/iid
python -m scripts.run configs/study.json --stage skew --out runs/skew
python -m scripts.run configs/study.json --stage attack --out runs/attack
```

The attack stage runs both aggregators with and without poisoning under both partitions. Each stage writes metrics.csv and audit.json per seed. Client runs include clients.csv. Only full runs feed the renderer. Use --seed 17 to run a single seed. Complete every configured seed before rendering. The PDF report and narrative describe the included study only.

**HPC extension, unmeasured.** Install a cluster-compatible PyTorch 2.6.0 build before requirements, prepare data once on shared storage, then submit from an activated environment. Set site-specific account and partition at submission. The array uses one seed per task, ten clients, 40 rounds and two epochs. It requests CPU by default. Request a GPU via your scheduler if available. Device auto falls back to CPU. The RF always uses CPU. Different hardware may change numerical results.

```bash
sbatch scripts/hpc.sbatch
# After all five tasks complete
python -m scripts.render runs/hpc runs/hpc-report
```

## Architecture and trust boundary

```mermaid
flowchart TD
  A["Public CSVs • verify schema and hashes"] --> B["Fixed encoding and overlap audit"]
  B --> T["Locked global test"]
  B --> D["Distinct training inputs"]
  D --> C["Pooled RF and MLP"]
  D --> P["IID or family-wise Dirichlet"]
  P --> L["Five isolated local models"]
  P --> U["Client training • optional label flip on client 0"]
  U -->|"weights and counts"| S["FedAvg, FedProx averaging or median"]
  S -->|"broadcast next round"| U
  S --> E["Final evaluation"]
  C --> E
  L --> E
  T --> E
  E --> R["Metrics, grouped permutations and figures"]
```

A custom synchronous loop exposes the parameter vectors and exact traffic accounting. The server aggregation function takes vectors and sample counts only. Clients train on their own shards. The benchmark curator constructs shards and evaluates models in a single process with visibility into all public rows. Locality is simulated. No secure aggregation, differential privacy, transport security or protection from update inference is provided. Client counts and models can reveal information.

## Protocol

**Data.** The [dataset decision](data/README.md) explains the reversed mirror filenames and citations. The 175,341-row side is training. The 82,332-row side remains intact for global testing. Validate all 45 columns, IDs, values and category-label agreement. Exclude ID, label and attack_cat. Transform 39 nonnegative fields by log(1+x)/5 and encode proto, service and state with predetermined dictionaries. Unlisted codes share an all-zero block. The 74-dimensional encoder fits schema on one training row, learns no distribution statistics and is serialized as encoder.joblib.

For contamination control only, compare 64-bit hashes of encoded float32 feature vectors across partitions without labels. Drop 13,401 train matches and 62,719 further duplicate train rows, retaining the first occurrence. Verify zero remaining hash overlap. This conservative rule can merge distinct raw records and changes class priors. Test duplicates retain their original weight. Test features enter only the exclusion audit and evaluation. No test fitting, threshold search, epoch selection or early stopping. The decision threshold is fixed at 0.5. Session overlap and near duplicates remain possible.

**Clients.** For each seed (17, 31, 53), permute the 99,221 surviving rows and split nearly evenly for IID. For skew, independently draw a symmetric Dirichlet vector with concentration 0.4 per client for each sorted family including Normal. Allocate shuffled family rows by a multinomial draw. Retry the whole allocation if a client has fewer than floor(N/(10K)) rows, up to 100 attempts. Every training row belongs to exactly one client per partition. Attack categories only support simulation, auditing, subsampling and evaluation. The design changes both label mix and shard sizes. These are synthetic clients, not observed organizations.

**Models.** RF uses 120 trees, minimum leaf size 2 and one worker. Every neural arm starts from identical weights within a seed. The 74–64–32–1 ReLU MLP uses binary cross-entropy with logits, batch size 512 and Adam at 0.003 reset each round. Ten rounds with one epoch each give ten passes per row for pooled, local and federated training. The final checkpoint is evaluated. Isolated clients retain their own parameters. Each is scored on the same global test and their metrics are averaged equally per seed. This measures transfer beyond the local shard. No voting ensemble is used.

**Federation.** All five clients participate each round. FedAvg weights final parameters by sample count. FedProx adds μ/2 times squared distance to the broadcast weights (μ = 0.1) to discourage local drift under skew. Median takes the unweighted coordinate-wise median (midpoint for even K), limiting leverage of a single outlier while potentially suppressing honest minorities. It also changes the weighting rule, so effects cannot be attributed solely to outlier rejection.

**Threat model.** In paired trials, client 0 flips all binary training labels every round. No other data, seeds, sample counts, initialization or batching schedules change. Attackers cannot modify evaluation, other clients or server code. Report clean minus poisoned macro-F1 for each rule. Negative loss means a higher score under poisoning. Compare both loss reduction and absolute attacked performance. No adaptive adversaries or live network operations are involved.

## Observed CPU results

Means over three seeds with sample SD for macro-F1. Local rows average five individual scores before computing seed statistics. AUC is ROC-AUC. FPR = FP / (FP + TN). Precision and recall use attack as positive. Macro-F1 equally weights both classes. All values except FPR are proportions.

| Partition | Method | Macro-F1 ± SD | Accuracy | Precision | Recall | AUC | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | RF | .864 ± .0004 | .870 | .816 | .987 | .982 | 27.26% |
| Pooled | MLP | .833 ± .023 | .844 | .785 | .988 | .973 | 33.31% |
| IID | Local | .815 ± .006 | .827 | .769 | .981 | .960 | 36.25% |
| IID | FedAvg | .818 ± .010 | .829 | .772 | .980 | .961 | 35.57% |
| IID | FedProx | .806 ± .004 | .818 | .761 | .976 | .924 | 37.46% |
| IID | Median | .816 ± .006 | .828 | .770 | .980 | .960 | 35.78% |
| Skew | Local | .789 ± .004 | .802 | .777 | .916 | .894 | 33.80% |
| Skew | FedAvg | .803 ± .020 | .818 | .756 | .990 | .960 | 39.33% |
| Skew | FedProx | .792 ± .009 | .807 | .749 | .976 | .887 | 40.06% |
| Skew | Median | .804 ± .007 | .818 | .757 | .986 | .955 | 38.72% |

![Clean comparison](reports/figures/models.png)
![Distribution shift](reports/figures/shift.png)

FedAvg lost 1.45 macro-F1 points on average under skew. Its recall increased while its false-positive rate rose 3.76 points. FedProx did not improve on FedAvg here. At 6,913 float32 parameters, 2 directions × 5 clients × 10 rounds × 6,913 × 4 gives **2,765,200 bytes** per federated run. Central and local arms have zero federated rounds. This excludes dataset movement, counts, headers, retries and any security layer. No transport latency was measured.

| Partition | Rule | Poisoned macro-F1 ± SD | Mean loss in points | Poisoned FPR |
|---|---|---:|---:|---:|
| IID | FedAvg | .743 ± .022 | 7.47 | 50.59% |
| IID | Median | .813 ± .004 | 0.39 | 36.96% |
| Skew | FedAvg | .741 ± .153 | 6.20 | 39.01% |
| Skew | Median | .814 ± .045 | −0.98 | 32.69% |

![Attack](reports/figures/attack.png)
![Defense](reports/figures/defense.png)

Under skew, client 0 held 19.63%, 35.59% and 13.30% of rows respectively. FedAvg losses were −6.91, 24.77 and 0.74 points. Seed 17 gained macro-F1 while recall fell to 73.87%. Seed 31's attacked FPR reached 77.20%. Median scored below attacked FedAvg on seed 53. The mean cannot establish universal robustness.

**Explanation.** For clean skewed FedAvg, shuffle each original field jointly across its encoded columns on the same 10,000 test rows (seed 991), five repeats per model. Average within seed before summarizing. The largest mean macro-F1 drops were dload (7.02 points), proto (2.54) and swin (2.06). These indicate model reliance. Correlated features and unrealistic permutations limit causal interpretation. Counts, all nine family recalls and seed SDs appear in [summary.csv](reports/tables/summary.csv).

![Confusion matrix](reports/figures/confusion.png)
![Importance](reports/figures/importance.png)

## Limitations and next experiments

Three seeds share one laboratory test set. SD describes run variability, not statistical confidence about future sites. Deduplication substantially downweights repeated attacks. Benchmark counters may encode collection artifacts. Supervised detection does not demonstrate zero-day detection. The high FPR precludes autonomous blocking. One possible explanation for the seed variability is the interaction between malicious sample weight and local class balance. Test that hypothesis by rotating the corrupt client at fixed initialization and separating quantity skew from label skew.

Next, reserve validation groups inside training for alert-budget calibration, compare equal-weight averaging with median, sweep μ and concentration, and use independent time- or site-held-out data. Evaluate update privacy and communication under actual distributed execution before making operational claims.

## References and reuse

- [UNSW-NB15 and required dataset citations](data/README.md)
- [McMahan et al., FedAvg, AISTATS 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)
- [Li et al., FedProx, MLSys 2020](https://arxiv.org/abs/1812.06127)
- [Yin et al., Byzantine-robust distributed learning, ICML 2018](https://proceedings.mlr.press/v80/yin18a.html)

MIT applies to repository code. The dataset retains its own terms. Use the benchmark for authorized academic and defensive research.
