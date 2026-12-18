"""Paper figures. Error bars show sample SD over seeds."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#165586"
TEAL = "#008476"
RED = "#C4512B"
INK = "#172F43"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "font.size": 11,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E2E8EF",
    }
)


def figures(data, imp, path):
    path.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout(pad=1.4)
        for ext in ["png", "pdf"]:
            fig.savefig(path / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    clean = data[~data.poison]

    def panel(name, title, labels, series, xlabel="Macro-F1", limit=True):
        fig, ax = plt.subplots(figsize=(7.6, 5.4 if len(labels) > 6 else 4.5))
        y = np.arange(len(labels))
        for i, (label, arr, color) in enumerate(series):
            pos = y + 0.32 * (i - (len(series) - 1) / 2)
            ax.errorbar(
                arr.mean(),
                pos,
                xerr=arr.std().fillna(0),
                fmt="o" if i == 0 else "s",
                capsize=4,
                color=color,
                label=label,
                ms=7,
            )
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.grid(False, axis="y")
        if limit:
            ax.margins(x=0.13)
        else:
            ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel(xlabel + "  (mean ± SD across seeds)")
        ax.set_title(title, loc="left", pad=12)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, ncol=2
        )
        save(fig, name)

    def wide(d, cols):
        return d.pivot(index="seed", columns="method", values="macro_f1")[cols]

    methods = ["RF", "MLP", "Local", "FedAvg", "FedProx", "Median"]
    panel(
        "models",
        "Clean comparison · pooled and IID clients",
        methods,
        [("Macro-F1", wide(clean[clean.split != "skew"], methods), BLUE)],
    )
    panel(
        "shift",
        "Changing the client distribution",
        methods[2:],
        [
            (l, wide(clean[clean.split == s], methods[2:]), c)
            for l, s, c in [("IID", "iid", BLUE), ("Dirichlet", "skew", RED)]
        ],
    )
    labels = ["IID", "Dirichlet"]

    def paired(method, p):
        return data[(data.method == method) & (data.poison == p)].pivot(
            index="seed", columns="split", values="macro_f1"
        )[["iid", "skew"]]

    panel(
        "attack",
        "FedAvg · one client flips all labels",
        labels,
        [
            ("Clean", paired("FedAvg", False), BLUE),
            ("Poisoned", paired("FedAvg", True), RED),
        ],
    )
    panel(
        "defense",
        "Loss relative to each rule’s clean score",
        labels,
        [
            (m, 100 * (paired(m, False) - paired(m, True)), color)
            for m, color in [("FedAvg", RED), ("Median", TEAL)]
        ],
        "Macro-F1 loss in points",
        False,
    )
    d = clean[(clean.method == "FedAvg") & (clean.split == "skew")]
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    counts = d[["tn", "fp", "fn", "tp"]].mean().to_numpy().reshape(2, 2)
    rates = counts / counts.sum(1, keepdims=True)
    ax.grid(False)
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(rates):
        ax.text(
            j,
            i,
            f"{v:.1%}\n{counts[i, j]:,.1f}",
            ha="center",
            va="center",
            color="white" if v > 0.55 else INK,
            fontsize=14,
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"],
        xlabel="Predicted",
        ylabel="Actual",
    )
    ax.set_title("Clean non-IID FedAvg\nRow rates and mean counts per seed", pad=12)
    save(fig, "confusion")
    top = imp.mean().nlargest(10).index
    panel(
        "importance",
        "Clean non-IID FedAvg · permutation importance",
        top,
        [("Test subset", imp[top] * 100, TEAL)],
        "Macro-F1 decrease in points",
        False,
    )
