"""Rebuild derived tables and figures from a complete experiment directory."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.visualization import figures


def render(root, dest):
    dirs = sorted(p.parent for p in root.glob("*/metrics.csv"))
    audits = [json.loads((d / "audit.json").read_text()) for d in dirs]
    if not audits or any(
        a["config"] != audits[0]["config"] or a["stage"] != "all" for a in audits
    ):
        raise ValueError("Need consistent all-stage runs")
    if sorted(a["seed"] for a in audits) != sorted(audits[0]["config"]["seeds"]):
        raise ValueError("Missing or duplicate seed")

    def read(name):
        return pd.concat(
            [pd.read_csv(d / f"{name}.csv") for d in dirs], ignore_index=True
        )

    raw = read("metrics")
    keys = ["split", "method", "poison"]
    data = raw.drop(columns="client").groupby(["seed"] + keys, as_index=False).mean()
    target = dest / "tables"
    target.mkdir(exist_ok=True, parents=True)
    data.to_csv(target / "by_seed.csv", index=False)
    summary = data.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(target / "summary.csv")
    imp = read("importance").groupby(["seed", "feature"])["drop"].mean().unstack()
    imp.agg(["mean", "std"]).T.sort_values("mean", ascending=False).to_csv(
        target / "importance.csv"
    )
    clients = read("clients")
    rows = []
    for (seed, split), g in data[data.split != "pooled"].groupby(["seed", "split"]):
        part = clients[(clients.seed == seed) & (clients.split == split)]
        s = g.set_index(["method", "poison"]).macro_f1
        avg = s["FedAvg", False] - s["FedAvg", True]
        med = s["Median", False] - s["Median", True]
        rows.append(
            {
                "seed": seed,
                "split": split,
                "malicious_share": part[part.client == 0].n.sum() / part.n.sum(),
                "avg_loss": avg,
                "median_loss": med,
                "loss_reduction": avg - med,
                "attacked_median_gain": s["Median", True] - s["FedAvg", True],
                "clean_median_gain": s["Median", False] - s["FedAvg", False],
            }
        )
    pairs = pd.DataFrame(rows)
    pairs.to_csv(target / "paired.csv", index=False)
    summary = pairs.drop(columns="seed").groupby("split").agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(target / "paired_summary.csv")
    clean = data[(~data.poison) & (data.split != "pooled")].pivot(
        index=["seed", "method"], columns="split", values="macro_f1"
    )
    clean["iid_minus_skew"] = clean.iid - clean["skew"]
    clean.to_csv(target / "shift.csv")
    figures(data, imp, dest / "figures")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    render(args.results, args.dest)
