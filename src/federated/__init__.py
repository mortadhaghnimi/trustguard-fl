"""Sequential cross-silo simulation. All participants join every round."""

from copy import deepcopy

import numpy as np
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from src.attacks import client_labels
from src.defenses import aggregate
from src.models import update


def partition(categories, k, seed, alpha=None):
    rng = np.random.default_rng(seed)
    if not alpha:
        return list(np.array_split(rng.permutation(len(categories)), k))
    for _ in range(100):
        buckets = [[] for _ in range(k)]
        for cat in np.unique(categories):
            idx = rng.permutation(np.flatnonzero(categories == cat))
            counts = rng.multinomial(len(idx), rng.dirichlet(np.full(k, alpha)))
            for b, part in zip(buckets, np.split(idx, counts.cumsum()[:-1])):
                b.extend(part)
        if min(map(len, buckets)) >= max(1, len(categories) // (k * 10)):
            return [rng.permutation(b) for b in buckets]
    raise ValueError("Cannot meet minimum client size")


def train(base, shards, c, seed, method, poison=False):
    server = deepcopy(base)
    clients = [(x, client_labels(y, i, poison)) for i, (x, y) in enumerate(shards)]
    local = method == "Local"
    models = [deepcopy(base) for _ in clients] if local else None
    for r in range(c["rounds"]):
        vectors = []
        for i, (x, y) in enumerate(clients):
            m = models[i] if local else deepcopy(server)
            update(
                m,
                x,
                y,
                c,
                seed * 100000 + r * 100 + i,
                c["mu"] if method == "FedProx" else 0,
            )
            if not local:
                vectors.append(parameters_to_vector(m.parameters()).detach())
        if not local:
            merged = aggregate(
                vectors, [len(y) for _, y in clients], method == "Median"
            )
            vector_to_parameters(merged, server.parameters())
    return models if local else [server]


def payload(model, n, rounds):
    return (
        2 * n * rounds * sum(p.numel() * p.element_size() for p in model.parameters())
    )
