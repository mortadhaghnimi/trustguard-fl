# Model card · clean non-IID FedAvg

**Scope.** Research benchmark v1 for offline binary classification of UNSW-NB15 flows. The reference model is the clean skewed-client FedAvg MLP, reported across seeds 17, 31 and 53. No winning checkpoint was selected. No live traffic or employer systems were accessed.

**Inputs and output.** The 42 ordered benchmark fields map to 74 float32 values. See src/data for the exact vocabulary. Unlisted categories have an all-zero block. Missing or negative numeric values fall outside this protocol. A 64/32 ReLU network emits one logit. Apply sigmoid and classify scores ≥0.5 as attacks. Scores have no calibration guarantee. Flow completion and contextual counters may be required before scoring.

**Training.** Five synthetic clients with family-wise Dirichlet concentration 0.4, full participation, ten rounds, one local epoch per round and sample-weighted parameter averaging. The training pool contains 51,239 normal and 47,982 attack examples after filtering. See reports/results for audits and metrics. Each run saves the fitted encoder and the clean skewed FedAvg state dictionary when that arm runs. Only load trusted joblib files. Reconstruct with src.models.initial(74, seed, "cpu") and load the state dictionary with torch.load(..., weights_only=True, map_location="cpu").

**Observed performance.** Across the same 37,000 normal and 45,332 attack test flows, mean macro-F1 was 0.8032 (SD 0.0201), ROC-AUC 0.9601, recall 99.04% and FPR 39.33%. Fuzzers recall was 94.04%. Worms recall was 100% on only 44 flows. Family recall measures binary detection, never attribution. Under one simulated corrupt client, seed 31 produced 28,565 false positives and seed 17 missed 11,844 attacks.

**Risks and restrictions.** High false alarms rule out automatic blocking. No evidence supports use on current networks, previously unseen attack classes, or decisions about people. Synthetic sites lack organizational and temporal separation. A shared process can see the entire dataset. Model updates, counts and labels require separate privacy controls in any distributed design. Median needs individual updates and can weaken minority signals.

**Review before further use.** Establish a validation-only alert budget, check calibration, compare false alarms per unit time on independent authorized captures and re-evaluate per-site and rare-family performance. Monitor drift in services, prevalence and unknown codes. Require human review. No deployment or maintenance commitment.
