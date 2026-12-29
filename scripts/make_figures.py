"""Draw the README figures from results/comparison.csv and the models.

    python scripts/make_figures.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bytesize.data import CLASSES, load  # noqa: E402
from bytesize.evaluate import predict  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = [("ours", "this repo", "#257de0", "o"),
          ("other", "other tiny models", "#f47230", "D"),
          ("standard", "standard networks, 4 bytes per weight", "#00b894", "s")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def human(n):
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= size:
            return f"{n / size:.3g} {unit}"
    return f"{n:,.0f} B"


def size_chart(dataset, labels, limits, title):
    rows = [r for r in csv.DictReader((ROOT / "results/comparison.csv").open()) if r["dataset"] == dataset]
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160)
    for kind, name, color, marker in GROUPS:
        chosen = [r for r in rows if (r["kind"] if r["kind"] in ("ours", "standard") else "other") == kind]
        ax.scatter([int(r["bytes"]) for r in chosen], [float(r["accuracy"]) for r in chosen], s=62, color=color,
                   marker=marker, edgecolor="white", linewidth=1.2, label=name, zorder=3)
    for r in rows:
        spot = labels.get(r["name"]) or labels.get(r["name"] + "|" + r["author"])
        if spot:
            text, dx, dy, align = spot
            ax.annotate(text, (int(r["bytes"]), float(r["accuracy"])), (dx, dy), textcoords="offset points",
                        ha=align, va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    sizes = [int(r["bytes"]) for r in rows]
    ax.set_xlim(min(sizes) / 1.8, max(sizes) * 1.8)
    ax.xaxis.set_major_formatter(lambda v, _: human(v))
    ax.set_ylim(*limits)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("size, log scale")
    ax.set_ylabel("test accuracy")
    ax.grid(color=GRID, linewidth=0.8)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=14)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / f"assets/{dataset}_size_vs_accuracy.png")
    plt.close(fig)


def pipeline():
    """The steps of a one-liner on a real test digit."""
    source = (ROOT / "models/mnist/mnist_146_numpy.py").read_text()
    X = load("mnist", "test")[0][0]
    weights = source.split('"')[1].encode()
    with np.errstate(over="ignore"):
        W = np.array([*weights]) ** np.c_[9:19]
    edges = X * np.gradient(np.gradient(X))
    low = np.fft.irfftn(edges).T[:3, :3]
    scores = W @ low.flat
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.5), dpi=160, width_ratios=[1, 1, 1.35, 1.25])
    ax[0].imshow(X, cmap="gray_r")
    ax[0].set_title("1. A 28 × 28 image", loc="left", fontsize=11)
    top = abs(edges[0, 0]).max()
    ax[1].imshow(edges[0, 0], cmap="RdBu", vmin=-top, vmax=top)
    ax[1].set_title("2. Edge maps (1 of 6)", loc="left", fontsize=11)
    values = low.reshape(9, 6).T
    ax[2].imshow(values, cmap="RdBu", vmin=-abs(values).max(), vmax=abs(values).max())
    ax[2].set_title("3. 54 low frequencies", loc="left", fontsize=11)
    for a in ax[:3]:
        a.set_xticks([])
        a.set_yticks([])
        a.spines[:].set_color(GRID)
    best = scores.argmin()
    ax[3].barh(range(10), scores / abs(scores).max(), height=0.62,
               color=["#257de0" if k == best else "#c4c4c4" for k in range(10)])
    ax[3].axvline(0, color=MUTED, linewidth=0.8)
    ax[3].set_yticks(range(10))
    ax[3].invert_yaxis()
    ax[3].set_xticks([])
    ax[3].tick_params(length=0)
    ax[3].spines[:].set_visible(False)
    ax[3].set_title(f"4. Lowest score wins: {best}", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "assets/how_it_works.png")
    plt.close(fig)


def samples(model):
    """The first test image of each CIFAR-10 class, with the model's answer."""
    X, y = load("cifar10", "test")
    names = CLASSES["cifar10"]
    first = [np.flatnonzero(y == k)[:3] for k in range(10)]
    answers = {i: a for i, a in zip(np.concatenate(first), predict(model.read_bytes(), X[np.concatenate(first)]))}
    fig, ax = plt.subplots(3, 10, figsize=(13, 4.9), dpi=140)
    for k in range(10):
        for r in range(3):
            i = first[k][r]
            a = ax[r, k]
            a.imshow(X[i], interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            a.spines[:].set_visible(False)
            right = answers[i] == k
            a.set_xlabel(("✓ " if right else "✗ ") + names[answers[i]], fontsize=9, color=INK if right else "#b3261e")
        ax[0, k].set_title(names[k], fontsize=10.5, weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "assets/cifar10_samples.png")
    plt.close(fig)


MNIST_LABELS = {
    "mnist_120_pylab": ("120 B, 86.6%", 0, -13, "center"),
    "mnist_123_pylab": ("123 B, 90.6%", 14, -4, "left"),
    "mnist_302_numpy": ("302 B, 95.0%", 6, -13, "left"),
    "96-byte Jelly program": ("96 B in Jelly", 0, -14, "center"),
    "128-byte Jelly program": ("128 B in Jelly", 0, 13, "center"),
    "Original 154-byte program": ("Miles Cranmer's\noriginal, 154 B", 6, 22, "left"),
    "mnist_784_net_numpy": ("784 B, 97.7%", 9, -4, "left"),
    "mnist_865_net_numpy": ("865 B, 98.2%", 9, 0, "left"),
    "3-cent microcontroller net": ("3-cent chip", 9, 0, "left"),
    "Kilobyte Models CNN2": ("Kilobyte Models", 9, 0, "left"),
    "Philleo-993": ("Philleo-993", 0, 13, "center"),
    "Four-agent classifier": ("four AI agents, 1,957 B", 9, 7, "left"),
    "Linear classifier": ("linear classifier", 0, 13, "center"),
    "LeNet-5": ("LeNet-5 (1998)", 0, -14, "right"),
}
CIFAR_LABELS = {
    "cifar_142_numpy": ("142 B, 30.8%", 9, -5, "left"),
    "smol-cifar 143": ("smol-cifar, 143 B", 9, 0, "left"),
    "smol-cifar 498": ("smol-cifar,\n498 B, 46.4%", -9, 8, "right"),
    "cifar_1118_net_numpy": ("1,118 B, 54.1%", 9, -4, "left"),
    "cifar_4516_net_numpy": ("4,516 B, 66.9%", 0, 13, "center"),
    "Small CNN for 8 KB of memory": ("small CNN, 5.4 KB", 9, 0, "left"),
    "Small CNN for 64 KB of memory": ("small CNN, 58 KB", 9, 0, "left"),
    "uNAS": ("µNAS, 11.4 KB", 9, 0, "left"),
    "Cifaraki": ("Cifaraki, 34.5 KB", 0, 13, "center"),
    "ResNet-20": ("ResNet-20", 0, -14, "center"),
    "ResNet-110": ("ResNet-110", 0, 13, "center"),
    "ResNet-18": ("ResNet-18", 0, -14, "center"),
    "ViT-H/14": ("ViT-H/14, 2.5 GB", 0, 12, "right"),
}

if __name__ == "__main__":
    size_chart("mnist", MNIST_LABELS, (84, 100.6), "MNIST: size against accuracy")
    size_chart("cifar10", CIFAR_LABELS, (20, 104), "CIFAR-10: size against accuracy")
    pipeline()
    samples(ROOT / "models/cifar10/cifar_4516_net_numpy.py")
