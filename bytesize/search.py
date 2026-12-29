"""Find the best classifier that fits in a number of bytes.

    python -m bytesize.search --dataset cifar10 --budget 500
    python -m bytesize.search --dataset mnist --budget 130 --module pylab

Tries both families, chooses on held-out training images, and opens the test
set once, for the winner.
"""
import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import net, oneliner
from .data import HELD_OUT, load
from .evaluate import predict


def _fit(job):
    F, y, Fv, yv, power, seed, seconds = job
    weights, _ = oneliner.search(F, y, seed, seconds, power)
    return oneliner.accuracy(Fv, yv, weights, power), weights


def search_oneliners(dataset, budget, module="numpy", seeds=4, finalists=2, minutes=2, images=20000):
    """Return candidates as (held-out accuracy, source), best first."""
    X, y = load(dataset, "train")
    fit = np.arange(images)
    held = np.arange(len(y) - HELD_OUT, len(y))
    ranked = []
    pool = Pool()
    sample = X[np.r_[fit[:6000], held[:3000]]]
    found = oneliner.templates(dataset, budget, module)
    for t, F in oneliner.features_of_many(found, dataset, sample, pool):
        ranked.append((oneliner.ridge_score(F[:6000], y[:6000], F[6000:], y[held[:3000]]), t))
    print(f"  compared {len(ranked)} designs", flush=True)
    ranked.sort(key=lambda r: -r[0])
    # Designs that cut the same list short in the same place are the same program.
    ranked = [r for i, r in enumerate(ranked) if not any(
        q[0] == r[0] and (q[1].fft, q[1].count) == (r[1].fft, r[1].count) for q in ranked[:i])]
    results = []
    for guide, t in ranked[:finalists]:
        F = oneliner.features(t, X[np.r_[fit, held]], pool)
        runs = pool.map(_fit, [(F[:images], y[fit], F[images:], y[held], t.power, s, 60 * minutes)
                               for s in range(seeds)], chunksize=1)
        score, weights = max(runs)
        results.append((score, t.render(weights)))
        print(f"  {t.size()} bytes  {t.features()}  free weights {guide:.2%}, characters {score:.2%}", flush=True)
    pool.close()
    return sorted(results, reverse=True)


def net_shapes(dataset, budget, top=3):
    """Channel layouts that use most of the budget, a few per depth."""
    widths = [4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48]
    chosen = []
    # A digit is told apart by its whole layout, so MNIST nets need enough layers
    # for the last one to see the full image. CIFAR-10 also works with fewer.
    deep = [(4, [2, 1, 2, 1, 1])]
    shallow = [(1, [2, 1]), (2, [2, 2, 1]), (3, [2, 1, 2, 1])]
    for depth, strides in deep if dataset == "mnist" else shallow + deep:
        fits = []
        for c in itertools.combinations_with_replacement(widths, depth):
            if (c[0] * 3) % 4 and dataset == "cifar10":
                continue
            size = net.size_of(c, dataset)
            if 0.85 * budget <= size <= budget - 2:
                fits.append((c[-1] / c[0] > 2, budget - size, c))
        chosen += [(c, strides) for _, _, c in sorted(fits)[:top]]
    return chosen


def search_nets(dataset, budget, epochs=30, seeds=2, threads=None):
    shapes = net_shapes(dataset, budget)
    if not shapes:
        return []
    trial = []
    for channels, strides in shapes:
        weights, score = net.train(dataset, channels, strides, max(4, epochs // 4), threads=threads, log=None)
        print(f"  {net.size_of(channels, dataset)} bytes  channels {channels}  short run {score:.2%}", flush=True)
        trial.append((score, channels, strides))
    _, channels, strides = max(trial)
    results = []
    for seed in range(seeds):
        weights, score = net.train(dataset, channels, strides, epochs, seed, threads=threads)
        source = net.render(weights, strides, dataset)
        if len(source.encode()) <= budget:
            results.append((score, source))
    return sorted(results, reverse=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    ap.add_argument("--budget", type=int, required=True, help="largest allowed program, in bytes")
    ap.add_argument("--family", choices=["auto", "oneliner", "net"], default="auto")
    ap.add_argument("--module", choices=["numpy", "pylab"], default="numpy",
                    help="pylab saves 4 bytes in one-liners but needs matplotlib")
    ap.add_argument("--epochs", type=int, default=30, help="for nets")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=2, help="for one-liners: search time per seed")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args()
    results = []
    if a.family != "net" and a.budget < 700 or a.family == "oneliner":
        print("one-liners", flush=True)
        results += search_oneliners(a.dataset, a.budget, a.module, max(a.seeds, 4), minutes=a.minutes)
    if a.family != "oneliner":
        print("nets", flush=True)
        results += search_nets(a.dataset, a.budget, a.epochs, a.seeds, a.threads)
    if not results:
        raise SystemExit("nothing fits: try a larger budget")
    score, source = max(results)
    X, y = load(a.dataset, "test")
    test = np.mean(predict(source, X) == y)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.dataset}_{len(source.encode())}_{a.module if 'argmin' in source else 'net'}.py"
    path.write_text(source)
    print(f"\nbest: {len(source.encode())} bytes, held-out {score:.2%}, test {test:.2%}\n{path}")


if __name__ == "__main__":
    main()
