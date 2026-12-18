"""Check archived TrustGuard-FL metrics and paired effects using only Python's standard library."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{label}: {actual} != {expected}")


def audit(root):
    results = root / "results"
    tables = root / "tables"
    grouped = defaultdict(list)
    shares = {}
    seeds = set()
    count = 0
    for path in sorted(results.glob("*/metrics.csv")):
        meta = json.loads((path.parent / "audit.json").read_text())
        seed = int(meta["seed"])
        if seed in seeds:
            raise ValueError(f"Duplicate seed {seed}")
        seeds.add(seed)
        close(meta["train"] + meta["overlap"] + meta["duplicates"], 175341, "train audit")
        close(meta["test"], 82332, "test audit")
        clients = rows(path.parent / "clients.csv")
        for split in {r["split"] for r in clients}:
            part = [r for r in clients if r["split"] == split]
            total = sum(int(r["n"]) for r in part)
            close(total, meta["train"], "client total")
            shares[seed, split] = sum(int(r["n"]) for r in part if r["client"] == "0") / total
        for r in rows(path):
            if int(r["seed"]) != seed:
                raise ValueError("Seed mismatch")
            tn, fp, fn, tp = (int(r[k]) for k in ("tn", "fp", "fn", "tp"))
            close(tn + fp, 37000, "normal count")
            close(tp + fn, 45332, "attack count")
            expected = {
                "accuracy": (tp + tn) / (tp + tn + fp + fn),
                "precision": tp / max(tp + fp, 1),
                "recall": tp / (tp + fn),
                "fpr": fp / (fp + tn),
                "macro_f1": tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
            }
            for metric, value in expected.items():
                close(r[metric], value, f"{seed} {r['method']} {metric}")
            key = seed, r["split"], r["method"], r["poison"]
            grouped[key].append(float(r["macro_f1"]))
            count += 1
    if not seeds:
        raise ValueError("No archived runs found")
    configured = set(meta["config"]["seeds"])
    if seeds != configured:
        raise ValueError(f"Expected seeds {configured}, found {seeds}")
    means = {key: fmean(values) for key, values in grouped.items()}
    for r in rows(tables / "by_seed.csv"):
        key = int(r["seed"]), r["split"], r["method"], r["poison"]
        close(r["macro_f1"], means.pop(key), f"by_seed {key}")
    if means:
        raise ValueError("Missing by_seed rows")
    seen_pairs = set()
    for r in rows(tables / "paired.csv"):
        seed, split = int(r["seed"]), r["split"]
        if (seed, split) in seen_pairs:
            raise ValueError("Duplicate paired row")
        seen_pairs.add((seed, split))
        def score(method, poison):
            return fmean(grouped[seed, split, method, poison])
        avg = score("FedAvg", "False") - score("FedAvg", "True")
        med = score("Median", "False") - score("Median", "True")
        expected = {
            "malicious_share": shares[seed, split], "avg_loss": avg,
            "median_loss": med, "loss_reduction": avg - med,
            "attacked_median_gain": score("Median", "True") - score("FedAvg", "True"),
            "clean_median_gain": score("Median", "False") - score("FedAvg", "False"),
        }
        for key, value in expected.items():
            close(r[key], value, f"paired {seed} {split} {key}")
    if seen_pairs != set(shares):
        raise ValueError("Missing paired rows")
    for r in rows(tables / "summary.csv"):
        values = [fmean(v) for (seed, split, method, poison), v in grouped.items()
                  if (split, method, poison) == (r["split"], r["method"], r["poison"])]
        close(r["macro_f1_mean"], fmean(values), "summary mean")
        close(r["macro_f1_std"], stdev(values), "summary sample SD")
    print(f"PASS: {count} metric rows, {len(seeds)} seeds; confusion counts, macro-F1, paired effects and summary checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    audit(parser.parse_args().reports)
