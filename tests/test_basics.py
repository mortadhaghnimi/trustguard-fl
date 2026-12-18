import numpy as np
import torch

from src.data import FEATURES, clean
from src.evaluation import metrics
from src.models import forest, initial, predict, update


def test_overlap():
    x = np.array([[1], [1], [2], [3]])
    keep, n = clean(x, np.array([[2]]))
    assert keep.tolist() == [0, 3] and n == 1
    assert not {"id", "attack_cat", "label"}.intersection(FEATURES)


def test_metrics():
    m = metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.5, 0.4, 0.8]),
        np.array(["Normal", "Normal", "A", "B"]),
    )
    assert m["auc"] == 0.75 and m["recall_A"] == 0 and m["recall_B"] == 1
    for k in ("macro_f1", "accuracy", "precision", "recall", "fpr"):
        assert m[k] == 0.5


def test_pooled():
    c = {"trees": 3, "batch": 8, "lr": 0.003, "epochs": 1}
    x = torch.arange(40).float().reshape(-1, 2)
    y = torch.arange(20).float() % 2
    assert forest(x, y, c, 1).predict_proba(x).shape == (20, 2)
    p = predict(update(initial(2, 1, "cpu"), x, y, c, 1), x)
    assert np.isfinite(p).all() and p.shape == (20,)
