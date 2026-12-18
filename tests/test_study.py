"""Integrity checks for the published benchmark, independent of raw CSV access."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.evaluation import metrics


@pytest.mark.parametrize("seed", [17, 31, 53])
def test_archive(seed):
    d = Path("reports/results") / str(seed)
    a = json.loads((d / "audit.json").read_text())
    assert a["train"] + a["overlap"] + a["duplicates"] == 175341
    m = pd.read_csv(d / "metrics.csv")
    assert len(m) == 22 and (m[["tn", "fp", "tp", "fn"]].sum(axis=1) == 82332).all()
    assert np.allclose(m.fpr, m.fp / 37000)
    assert np.allclose(m.recall, m.tp / 45332)
    assert (m[m.rounds > 0].bytes == 2765200).all()
    clients = pd.read_csv(d / "clients.csv")
    assert (clients.groupby("split").n.sum() == a["train"]).all()
    assert len(pd.read_csv(d / "importance.csv")) == 210


def test_degenerate_predictions():
    y = np.array([0, 1, 1])
    assert metrics(y, np.zeros(3), np.array(["Normal", "A", "B"]))[
        "macro_f1"
    ] == f1_score(y, [0, 0, 0], average="macro")
