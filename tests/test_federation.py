import numpy as np
import pytest
import torch

from src.attacks import client_labels
from src.defenses import aggregate
from src.federated import partition, payload


@pytest.mark.parametrize("alpha", [None, 0.4])
def test_partition(alpha):
    cats = np.repeat(np.arange(10), 500)
    a = partition(cats, 5, 17, alpha)
    b = partition(cats, 5, 17, alpha)
    assert all(np.array_equal(i, j) for i, j in zip(a, b))
    assert np.array_equal(np.sort(np.concatenate(a)), np.arange(len(cats)))
    if alpha:
        assert np.std([np.mean(cats[i] == 0) for i in a]) > 0.01


def test_aggregate():
    v = list(torch.tensor([[1.0, 9], [3.0, 2], [100.0, 5]]))
    assert torch.allclose(aggregate(v, [1, 2, 1]), torch.tensor([26.75, 4.5]))
    assert aggregate(v, [1, 2, 1], True).tolist() == [3, 5]
    assert aggregate(v[:2], [1, 2], True).tolist() == [2, 5.5]
    assert payload(torch.nn.Linear(2, 1), 5, 10) == 1200


def test_poison():
    y = torch.tensor([0.0, 1.0])
    assert client_labels(y, 0, True).tolist() == [1, 0]
    assert (
        client_labels(y, 1, True).tolist()
        == client_labels(y, 0, False).tolist()
        == y.tolist()
        == [0, 1]
    )
