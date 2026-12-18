"""Pinned public dataset, deterministic encoding and overlap audit."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

RAW = Path("data/raw")
HASH = {
    "testing": "0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6",
    "training": "7ec02e7e44d72bd265716b33fda0c7f2188b658e3a4ae1aa2c4b306134cd818c",
}
FEATURES = [
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
]
CATS = {
    "proto": [
        "tcp",
        "udp",
        "icmp",
        "arp",
        "esp",
        "gre",
        "ospf",
        "sctp",
        "ipv6",
        "igmp",
        "rtp",
    ],
    "service": [
        "-",
        "http",
        "dns",
        "ftp",
        "ftp-data",
        "smtp",
        "ssh",
        "pop3",
        "ssl",
        "dhcp",
        "snmp",
        "radius",
        "irc",
    ],
    "state": [
        "FIN",
        "INT",
        "CON",
        "REQ",
        "RST",
        "ACC",
        "CLO",
        "ECO",
        "PAR",
        "URN",
        "no",
    ],
}
NUM = [f for f in FEATURES if f not in CATS]
FAMILIES = {
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
}


def read(key, download=False):
    p = RAW / f"{key}.csv"
    if download and not p.exists():
        RAW.mkdir(exist_ok=True, parents=True)
        url = f"https://raw.githubusercontent.com/tichill/UNSW_DATA/master/UNSW_NB15_{key}-set.csv"
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != HASH[key]:
            raise ValueError("Mirror checksum mismatch")
        tmp.replace(p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != HASH[key]:
        raise ValueError("Invalid checksum")
    d = pd.read_csv(p)
    if (
        list(d) != ["id", *FEATURES, "attack_cat", "label"]
        or len(d) != {"testing": 175341, "training": 82332}[key]
    ):
        raise ValueError("Unexpected schema")
    if (
        not d.id.is_unique
        or d.isna().any().any()
        or set(d.attack_cat) != FAMILIES
        or not (d.label == d.attack_cat.ne("Normal").astype(int)).all()
    ):
        raise ValueError("Invalid records")
    if not np.isfinite(d[NUM]).all().all() or (d[NUM] < 0).any().any():
        raise ValueError("Invalid numeric features")
    return d


def scale(x):
    return np.log1p(x) / 5


def encoder():
    # All domains and transforms fixed in code. Fit records schema only.
    return ColumnTransformer(
        [
            ("numeric", FunctionTransformer(scale), NUM),
            (
                "cat",
                OneHotEncoder(
                    categories=list(CATS.values()),
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                list(CATS),
            ),
        ]
    )


def fingerprints(x):
    return pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()


def clean(x, z):
    """Exclude test matches, then retain first occurrence per encoded training row."""
    a, b = fingerprints(x), fingerprints(z)
    overlap = np.isin(a, b)
    keep = ~overlap & ~pd.Series(a).duplicated().to_numpy()
    if np.intersect1d(a[keep], b).size:
        raise ValueError("Cross-split leakage")
    return np.flatnonzero(keep), int(overlap.sum())


def sample(idx, d, n):
    if not n or n >= len(idx):
        return idx
    return train_test_split(
        idx, train_size=n, stratify=d.attack_cat.iloc[idx], random_state=719
    )[0]


def prepare(cfg, download=False):
    train, test = [read(k, download) for k in HASH]
    enc = encoder().fit(train[FEATURES].iloc[:1])
    x, z = [enc.transform(d[FEATURES]).astype("float32") for d in (train, test)]
    keep, n = clean(x, z)
    a, b = (
        sample(keep, train, cfg["train"]),
        sample(np.arange(len(z)), test, cfg["test"]),
    )
    audit = {
        "overlap": n,
        "duplicates": len(x) - n - len(keep),
        "train": len(a),
        "test": len(b),
        "dimensions": x.shape[1],
        "train_counts": train.attack_cat.iloc[a].value_counts().to_dict(),
        "test_counts": test.attack_cat.iloc[b].value_counts().to_dict(),
        "sha256": HASH,
    }
    return (
        x[a],
        train.label.to_numpy()[a],
        train.attack_cat.to_numpy()[a],
        z[b],
        test.label.to_numpy()[b],
        test.attack_cat.to_numpy()[b],
        enc,
        audit,
    )
