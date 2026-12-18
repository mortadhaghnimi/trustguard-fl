"""Offline stress test on benchmark labels only."""


def client_labels(y, client, poison):
    return 1 - y if poison and client == 0 else y.clone()
