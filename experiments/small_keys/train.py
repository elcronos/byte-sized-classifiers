"""Train the 124, 127, 302 and 349 byte MNIST programs. NumPy only, fixed seeds.

    python experiments/small_keys/train.py                 # all four, about two minutes
    python experiments/small_keys/train.py --mode main     # only the 127-byte one
    python experiments/small_keys/train.py --mode energy   # only the 124-byte one
    python experiments/small_keys/train.py --mode levels   # the 302 and 349 byte ones

Each program is written to out/small_keys and compared with the file in models/.
"""

import argparse
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from bytesize.data import load

C = np.array([c for c in range(32, 127) if c not in [34, 92]])


def book(exponent, sign=-1, mod=0):
    b = C[:, None] ** np.arange(exponent, exponent + 10)
    if mod:
        b = b % mod
    b = sign * b.astype("d")
    b -= b.mean(1, keepdims=True)
    return b * (0.5 / b.std())


def soft(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def curvature(x, p):
    """Full softmax Hessian, including correlations between different features."""
    m = x.shape[1]
    h = np.empty((m, 10, m, 10))
    for i in range(10):
        for j in range(i + 1):
            z = p[:, i] * ((i == j) - p[:, j])
            h[:, i, :, j] = h[:, j, :, i] = x.T @ (x * z[:, None])
    return h.reshape(m * 10, -1)


def fit(x, y):
    """Fit regularized multinomial regression by damped Newton steps."""
    t = np.eye(10)[y]
    w = np.zeros((x.shape[1], 10))
    for it in range(12):
        p = soft(x @ w)
        h = curvature(x, p) + np.eye(w.size) * 15
        g = x.T @ (t - p) - 15 * w
        w += np.linalg.solve(h, g.ravel()).reshape(w.shape) * (0.5 if it == 0 else 1)
    return w


def quality(x, y, w, s=0.5):
    """Return accuracy and two smooth estimates of the classification margin."""
    z = x @ w
    idx = np.arange(len(y))
    v = z[idx, y]
    z[idx, y] = -1e6
    m = v - z.max(1)
    return np.array(
        [(m > 0).mean(), (m / (s + abs(m))).mean(), (m / (0.12 + abs(m))).mean()]
    )


def anneal(h, c, b, seed, init=None, steps=70, pop=64, temp=0.25, end=0.001):
    # batched heuristic with gumbel perturbations
    rng = np.random.default_rng(seed)
    m = len(c)
    k = (
        rng.integers(len(b), size=(m, pop))
        if init is None
        else np.broadcast_to(init, (pop, m)).T.copy()
    )
    diag = h.reshape(m, 10, m, 10)[np.arange(m), :, np.arange(m), :]
    local = (0.5 * ((b @ diag) * b).sum(2) + c @ b.T).astype("f")
    f = b[k].transpose(1, 0, 2).reshape(pop, -1)
    grad = (f @ h).astype("f")
    h = h.reshape(m, 10, -1).astype("f")
    diag = diag.astype("f")
    b = b.astype("f")
    for it, t in enumerate(np.geomspace(temp, end, steps)):
        a = rng.random((m, pop, len(b)), dtype="f")
        np.maximum(a, 1e-8, out=a)
        np.log(a, out=a)
        np.negative(a, out=a)
        np.log(a, out=a)
        a *= t if it < steps - 2 else 0
        for j in rng.permutation(m):
            old = b[k[j]]
            delta = (grad[:, 10 * j : 10 * j + 10] - old @ diag[j]) @ b.T
            delta += local[j]
            delta += a[j]
            k[j] = delta.argmin(1)
            grad += (b[k[j]] - old) @ h[j]
    return k.T.copy()


def coarse(x, y, b, ks, s=0.5):
    # rows are independent hypotheses
    z = b[ks].astype("f").transpose(0, 2, 1) @ x.astype("f").T
    lab = np.arange(len(y))
    v = z[:, y, lab]
    z[:, y, lab] = -np.inf
    m = v - z.max(1)
    return (m / (abs(m) + s)).mean(1)


def refine(x, y, b, initial, iterations=180, seed=42):
    rng = np.random.default_rng(seed)
    q = best = initial.copy()
    for i in range(iterations):
        # Compare groups of replacement bytes using a changing softmax temperature.
        step = (i % 90) / 90
        u = rng.choice([0.7, 0.9, 1.1, 1.4, 1.8, 2.8])
        n = rng.integers(1600, 5300)
        idx = rng.integers(len(y), size=n)
        t = x[idx]
        lab = y[idx]
        weights = b[q]
        p = soft((t @ weights) * u)
        c = p[np.arange(n), lab] ** rng.uniform(0.04, 0.65)
        size = rng.integers(7, len(q))
        if i % 4 == 0:
            size = len(q)
        j = rng.choice(len(q), size=size, replace=False)
        part = t[:, j].copy()
        g = part.T @ ((p - np.eye(10)[lab]) * c[:, None]) / u
        h = curvature(part * np.sqrt(c[:, None]), p)
        normal = h.diagonal().mean()
        h /= normal
        g /= normal
        r = g * rng.uniform(0.65, 1.6) - (h @ weights[j].ravel()).reshape(size, 10)
        temp = rng.uniform(0.012, 0.21) * (1 - 0.63 * step)
        prop = anneal(
            h,
            r,
            b,
            int(rng.integers(2**32)),
            q[j],
            steps=int(rng.integers(8, 28)),
            pop=60,
            temp=temp,
            end=temp * 0.08,
        )
        new = np.tile(q, (len(prop), 1))
        new[:, j] = prop
        new = np.unique(new, axis=0)
        if len(new) < 2:
            continue
        ix = rng.integers(len(y), size=2800)
        s = 0.6 if i < iterations * 0.7 else 0.18
        vals = coarse(x[ix], y[ix], b, new, s)
        new = new[np.argsort(vals)[-5:]]
        new = np.vstack([new, best, q])
        ix = rng.integers(len(y), size=12000)
        vals = coarse(x[ix], y[ix], b, new, s)
        z = vals + rng.gumbel(size=len(vals)) * 0.003 * (1 - step)
        q = new[z.argmax()]
        if vals.argmax() != len(vals) - 2:
            candidate = new[vals.argmax()]
            rr = quality(x, y, b[candidate])
            prev = quality(x, y, b[best])
            if (rr - prev) @ np.array([0.3, 1 - i / iterations, i / iterations]) > 1e-8:
                best = candidate.copy()
                yield i, best
        if i % 13 == 12:
            q = best.copy()


def features(images):
    """One image per row. Use the real part of the first 2 by 3 spatial frequencies."""
    for batch in np.array_split(images, 300):
        g = np.stack(np.gradient(batch, axis=(1, 2)), 1)
        h = np.stack(np.gradient(g, axis=(1, 2, 3)), 1)
        z = np.fft.fftn(batch[:, None, None] * h, axes=(1, 2, 3, 4)).real
        yield z.transpose(0, 4, 3, 2, 1)[:, :2, :3].copy().reshape(len(batch), 36)


def training_data():
    images, y = load("mnist", "train")
    x = np.vstack(list(features(images)))
    return x / x[:50000].std(0).mean(), y


def initialize(x, y, b, modulo=False):
    """Anneal many printable keys near a float solution, then rank on held-out training rows."""
    size = 30000 if modulo else 32000
    t = x[:size]
    w = fit(t, y[:size])
    if modulo:
        config = [(0.24, 0.92), (0.42, 1.3), (0.7, 1.55)]
    else:
        config = [
            (0.095, 0.79),
            (0.2, 0.9),
            (0.2, 1.25),
            (0.32, 1.05),
            (0.32, 1.55),
            (0.52, 1.5),
        ]
    options = []
    for i, (temperature, scale) in enumerate(config):
        H = curvature(t, soft(t @ w * temperature))
        H /= H.diagonal().mean()
        grad = -(H @ w.ravel()).reshape(w.shape) / w.std()
        if modulo:
            keys = anneal(H, grad * scale, b, seed=233 + i, pop=48, steps=48, temp=0.35)
        else:
            keys = anneal(
                H,
                grad * scale,
                b,
                seed=700 + i,
                pop=96,
                steps=130,
                temp=0.64,
                end=0.012,
            )
        scores = coarse(x[size:36000], y[size:36000], b, keys)
        options.extend(keys[scores.argsort()[-(4 if modulo else 6) :]])
    options = np.array(options)
    start = 30000 if modulo else 32000
    scores = coarse(x[start:], y[start:], b, options)
    return options[scores.argmax()]


def emit(key, modulo):
    symbol = C[key].astype("u1").tobytes()
    gen = b"9:19]%99" if modulo else b"15:25]"
    return (
        b'from numpy import*;d=gradient;p=argmax([*b"'
        + symbol
        + b'"]**c_['
        + gen
        + b"@fft.fftn(X*d(d(X))).T[:2,:3].flat)"
    )


def train(x, y, modulo):
    b = book(9, 1, 99) if modulo else book(15, 1)
    q = initialize(x[:50000], y[:50000], b, modulo)
    print("Initial key", C[q].astype("u1").tobytes(), flush=True)
    schedule = [(116, 90, 68)] if modulo else [(170, 80, 79), (515, 120, 119)]
    for seed, steps, last in schedule:
        for i, k in refine(x[:50000], y[:50000], b, q, seed=seed, iterations=steps):
            if i > last:
                break
            q = k
    print(
        "Final training and validation accuracy",
        quality(x[:50000], y[:50000], b[q])[0],
        quality(x[50000:], y[50000:], b[q])[0],
    )
    return emit(q, modulo)


def save(filename, source, out):
    dest = out / filename
    out.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(source)
    same = (ROOT / "models/mnist" / filename).read_bytes() == source
    note = "same as" if same else "differs from"
    print(f"{filename}: {len(source)} bytes, {note} the file in models/", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "out/small_keys")
    parser.add_argument("--mode", choices=["all", "main", "energy", "levels"], default="all")
    args = parser.parse_args()
    if args.mode in ("energy", "all"):
        from energy import train_energy

        save("mnist_124_numpy.py", train_energy(), args.out)
    if args.mode != "energy":
        x, y = training_data()
    if args.mode in ("main", "all"):
        save("mnist_127_numpy.py", train(x, y, False), args.out)
    if args.mode in ("levels", "all"):
        from controls import rebuild

        rebuild(x, y, args.out)
