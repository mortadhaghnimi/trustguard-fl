"""Common optimizer and architecture for every neural arm."""

import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn


def forest(x, y, c, seed):
    return RandomForestClassifier(
        n_estimators=c["trees"], min_samples_leaf=2, random_state=seed, n_jobs=1
    ).fit(x, y)


def initial(width, seed, device):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
    ).to(device)


def update(model, x, y, c, seed, mu=0.0):
    """One round. Reset Adam for every method, including pooled and local."""
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    anchor = [p.detach().clone() for p in model.parameters()]
    g = torch.Generator().manual_seed(seed)
    for _ in range(c["epochs"]):
        for idx in torch.randperm(len(y), generator=g).split(c["batch"]):
            idx = idx.to(x.device)
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[idx]).flatten(), y[idx]
            )
            if mu:
                loss = loss + mu / 2 * sum(
                    (p - a).square().sum() for p, a in zip(model.parameters(), anchor)
                )
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, x):
    return torch.sigmoid(model(x).flatten()).cpu().numpy()
