"""Run one stage or a complete paired study."""

import argparse
import json
import platform
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from src.data import prepare
from src.evaluation import metrics
from src.evaluation.explain import importance
from src.federated import partition, payload, train
from src.models import forest, initial, predict, update


def run(c, root, stage, seed):
    torch.set_num_threads(c["threads"])
    torch.use_deterministic_algorithms(True)
    device = c["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, cat, z, t, family, enc, audit = prepare(c)
    audit.update(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        device=device,
        config=c,
        stage=stage,
        seed=seed,
    )
    out = root / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    joblib.dump(enc, out / "encoder.joblib")
    X, Y, Z = [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y, z)
    ]
    base = initial(x.shape[1], seed, device)
    rows = []
    splits = []

    def record(method, prob, split="pooled", poison=False, client=-1):
        federated = method in ("FedAvg", "FedProx", "Median")
        rounds = c["rounds"] if federated else 0
        row = dict(
            seed=seed,
            split=split,
            method=method,
            poison=poison,
            client=client,
            rounds=rounds,
            bytes=payload(base, c["clients"], rounds),
            **metrics(t, prob, family),
        )
        rows.append(row)
        print(
            seed, split, method, poison, client, round(row["macro_f1"], 4), flush=True
        )

    if stage in ("all", "central"):
        record("RF", forest(x, y, c, seed).predict_proba(z)[:, 1])
        pooled = deepcopy(base)
        for r in range(c["rounds"]):
            update(pooled, X, Y, c, seed * 100000 + r * 100)
        record("MLP", predict(pooled, Z))
    for split in ["iid", "skew"]:
        if stage not in ("all", "attack", split):
            continue
        parts = partition(
            cat, c["clients"], seed, None if split == "iid" else c["alpha"]
        )
        shards = [(X[i], Y[i]) for i in parts]
        for j, i in enumerate(parts):
            splits.append(
                dict(
                    seed=seed,
                    split=split,
                    client=j,
                    n=len(i),
                    positive=y[i].mean(),
                    **{k: int(sum(cat[i] == k)) for k in np.unique(cat)},
                )
            )
        for poison in [False, True] if stage in ("all", "attack") else [False]:
            methods = (
                ["FedAvg", "Median"]
                if poison or stage == "attack"
                else ["Local", "FedAvg", "FedProx", "Median"]
            )
            for method in methods:
                models = train(base, shards, c, seed, method, poison)
                for j, model in enumerate(models):
                    record(
                        method,
                        predict(model, Z),
                        split,
                        poison,
                        j if method == "Local" else -1,
                    )
                    if (split, method, poison) == ("skew", "FedAvg", False):
                        torch.save(model.state_dict(), out / "fedavg.pt")
                        pd.DataFrame(importance(model, Z, t, c, seed)).to_csv(
                            out / "importance.csv", index=False
                        )
    if splits:
        pd.DataFrame(splits).to_csv(out / "clients.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument(
        "--stage", choices=["all", "central", "iid", "skew", "attack"], default="all"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    if not 5 <= c["clients"] <= 10 or c["alpha"] <= 0:
        raise ValueError("Check clients and alpha")
    for s in c["seeds"] if a.seed is None else [a.seed]:
        run(c, a.out, a.stage, s)
