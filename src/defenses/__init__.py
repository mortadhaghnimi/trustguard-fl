"""Server only receives dense parameter vectors and sample counts."""

import torch


def aggregate(vectors, sizes, median=False):
    stack = torch.stack(vectors)
    weights = stack.new_tensor(sizes)
    if (
        len(weights) != len(stack)
        or (weights <= 0).any()
        or not torch.isfinite(stack).all()
    ):
        raise ValueError("Invalid client input")
    if median:
        return torch.quantile(stack, 0.5, dim=0)
    return (weights / weights.sum()) @ stack
