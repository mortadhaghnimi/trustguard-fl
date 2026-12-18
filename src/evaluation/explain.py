"""Grouped permutation of an original field, including its entire dummy block."""

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.data import CATS, NUM
from src.models import predict


def importance(model, x, y, c, seed):
    rng = np.random.default_rng(991)
    idx = rng.permutation(len(y))[: c["explain_n"]]
    z = x[idx].clone()
    target = y[idx]

    def score():
        return f1_score(target, predict(model, z) >= 0.5, average="macro")

    baseline = score()
    start = 0
    for feature, width in [(k, 1) for k in NUM] + [
        (k, len(v)) for k, v in CATS.items()
    ]:
        block = z[:, start : start + width]
        original = block.clone()
        for repeat in range(c["permutations"]):
            block.copy_(
                original[torch.as_tensor(rng.permutation(len(idx)), device=z.device)]
            )
            yield {
                "seed": seed,
                "feature": feature,
                "repeat": repeat,
                "baseline": baseline,
                "drop": baseline - score(),
            }
        block.copy_(original)
        start += width
    assert start == z.shape[1]
