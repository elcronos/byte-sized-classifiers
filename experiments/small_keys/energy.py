"""Reproduce the 124-byte squared-gradient model from MNIST training data."""

from train import C, load, np

B = -(C[:, None] ** np.arange(11, 21)).astype(float) / 2.0**63
B -= B.mean(1, keepdims=True)


def features(x):
    g = np.stack(np.gradient(x.astype("f"), axis=(1, 2)), 1)
    z = np.fft.ifftn(g * g, axes=(1, 2))[:, :, :4]
    a = np.fft.irfft(z, axis=-1)[:, :, :, :4]
    return a.transpose(0, 3, 2, 1).reshape(len(x), -1)


def report(x, y, k):
    z = x @ B[k]
    t = z[np.arange(len(y)), y]
    z[np.arange(len(y)), y] = -9999
    m = t - z.max(1)
    return np.round(
        [
            (m[:50000] > 0).mean(),
            (m[50000:] > 0).mean(),
            (m[:50000] / (abs(m[:50000]) + 0.3)).mean(),
        ],
        5,
    )


def key(k):
    return bytes(C[k].astype("u1"))


def soft(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def curvature(x, p):
    m = x.shape[1]
    P = np.empty((m, 10, m, 10))
    for i in range(10):
        for j in range(i + 1):
            t = p[:, i] * ((i == j) - p[:, j])
            a = x.T @ (x * t[:, None])
            P[:, i, :, j] = P[:, j, :, i] = a
    return P.reshape(m * 10, m * 10)


def anneal(H, c, B, k0=None, pop=128, steps=150, seed=0, T=0.15, Tend=0.001):
    rng = np.random.default_rng(seed)
    d = len(c)
    k = rng.integers(len(B), size=(d, pop))
    if k0 is not None:
        k[:] = np.broadcast_to(k0, (pop, d)).T
    h = H.reshape(d, 10, d, 10)
    ht = h[np.arange(d), :, np.arange(d), :]
    diag = 0.5 * (B @ ht * B).sum(2) + c @ B.T
    f = B[k]
    b = B.astype("f")
    g = (f.transpose(1, 0, 2).reshape(pop, -1) @ H).astype("f")
    h = H.reshape(d, 10, -1).astype("f")
    ht = ht.astype("f")
    diag = diag.astype("f")
    k = k.copy()
    for t, temp in enumerate(np.geomspace(T, Tend, steps)):
        noise = np.maximum(rng.random((d, pop, len(B)), dtype="f"), 1e-08)
        np.log(noise, out=noise)
        np.negative(noise, out=noise)
        np.log(noise, out=noise)
        noise *= temp if t < steps - 3 else 0
        for j in rng.permutation(d):
            old = b[k[j]]
            inc = (g[:, j * 10 : j * 10 + 10] - old @ ht[j]) @ b.T
            inc += diag[j]
            inc += noise[j]
            new = inc.argmin(1)
            g += (b[new] - old) @ h[j]
            k[j] = new
    return k.T.copy()


def linear(x, y, reg=120, iters=80):
    t = np.eye(10)[y]
    I = np.eye(x.shape[1]) * reg
    inv = np.linalg.inv(x.T @ x + I)
    w = inv @ x.T @ t * 11
    for i in range(iters):
        p = soft(x @ w)
        w += inv @ (x.T @ (t - p) - I @ w * 0.02) * 4
    for i in range(6):
        p = soft(x @ w)
        grad = x.T @ (t - p) - I @ w * 0.02
        w += np.linalg.solve(
            curvature(x, p) + np.eye(w.size) * reg * 0.02, grad.ravel()
        ).reshape(w.shape)
    return w


def tr(x, y, b, k):
    z = x @ b[k]
    m = z[np.arange(len(y)), y]
    z[np.arange(len(y)), y] = -10000000000.0
    g = m - z.max(1)
    return np.round(
        [
            np.mean(g[:50000] > 0),
            np.mean(g[50000:] > 0),
            np.mean(g[:50000] / (0.5 + abs(g[:50000]))),
        ],
        5,
    )


def sscore(x, y, keys, b):
    zz = (
        (b[keys].astype("f") @ np.eye(10, dtype="f"))
        .transpose(1, 0, 2)
        .reshape(len(keys[0]), -1)
    )
    g = (x.astype("f") @ zz).reshape(len(x), len(keys), 10)
    t = g[np.arange(len(y)), :, y].copy()
    g[np.arange(len(y)), :, y] = -999
    h = t - g.max(2)
    return (h / (0.5 + abs(h))).mean(0) + 0.8 * (h > 0).mean(0)


def margins(x, y, keys, b=B):
    qq = b[keys].transpose(1, 0, 2).reshape(len(keys[0]), -1).astype("f")
    z = (x.astype("f") @ qq).reshape(len(y), len(keys), 10)
    t = z[np.arange(len(y)), :, y].copy()
    z[np.arange(len(y)), :, y] = -10000000000.0
    return t - z.max(2)


def score(x, y, keys, smoothing=0.62, bs=32):
    out = []
    for i in range(0, len(keys), bs):
        m = margins(x, y, keys[i : i + bs])
        out.append(np.array([(m > 0).mean(0), (m / (abs(m) + smoothing)).mean(0)]).T)
    return np.vstack(out)


def delta(x, y, q, k=1.1, power=0.35):
    z = x @ B[q] * k
    p = soft(z)
    w = p[np.arange(len(y)), y] ** power
    g = x.T @ ((p - np.eye(10)[y]) * w[:, None]) / k
    h = curvature(x * np.sqrt(w[:, None]), p)
    s = h.diagonal().mean()
    return (h / s, g / s)


def evolve(x, y, init, seed=32, iter=200, ns=64, reheat=1):
    rng = np.random.default_rng(seed)
    a = x[:50000].astype("f")
    lab = y[:50000]
    bestq = init.copy()
    pop = init[None]
    for it in range(iter):
        s = 0.72 if it < iter * 0.72 else 0.25
        pool = pop[: min(len(pop), 6)]
        q = pool[min(rng.geometric(0.48) - 1, len(pool) - 1)] if it % 4 else bestq
        idx = rng.integers(len(lab), size=rng.choice([3000, 6000, 10000]))
        k = rng.uniform(0.9, 2.8)
        power = rng.uniform(0.08, 0.63)
        h, g = delta(a[idx], lab[idx], q, k, power)
        nl = rng.integers(5, min(30, len(q)) + 1)
        if it % 4 == 0:
            nl = len(q)
        v = rng.choice(len(q), size=nl, replace=False)
        j = (10 * v[:, None] + np.arange(10)).ravel()
        h = h[np.ix_(j, j)]
        qv = q[v]
        c = g[v] * rng.uniform(0.6, 1.5) - (h @ B[qv].ravel()).reshape(nl, 10)
        temp = rng.uniform(0.003, 0.11) * reheat
        prop = anneal(
            h,
            c,
            B,
            qv,
            pop=ns,
            steps=rng.integers(7, 24),
            seed=seed + it,
            T=temp,
            Tend=0.002,
        )
        q1 = np.tile(q, (len(prop), 1))
        q1[:, v] = prop
        qs = np.unique(np.vstack([pop, q1]), axis=0)
        if len(qs) > 16:
            idx = rng.choice(len(lab), 6000, replace=False)
            approx = score(a[idx], lab[idx], qs, smoothing=s)
            ix = np.argsort(approx[:, 1] + 0.1 * approx[:, 0])[-8:]
            qs = np.unique(np.vstack([pop, qs[ix]]), axis=0)
        idx = rng.choice(len(lab), 18000, replace=False)
        ss = score(a[idx], lab[idx], qs, smoothing=s)
        rank = np.argsort(ss[:, 1] + 0.12 * ss[:, 0])[::-1]
        pop = qs[rank[:6]]
        pop = np.vstack([pop, bestq])
        if it % 3 == 0 or it == iter - 1:
            ss = score(a, lab, pop, smoothing=s)
            ii = (ss[:, 1] + 0.22 * ss[:, 0]).argmax()
            cur = pop[ii]
            if not np.array_equal(cur, bestq) or it % 30 == 0:
                bestq = cur.copy()
                print(
                    it,
                    report(x, y, bestq),
                    key(bestq),
                    flush=True,
                )
    return bestq


def deep(a, y, seed=34):
    x = a.astype("d") / a[:50000].std(0).mean()
    t = x[:30000]
    l = y[:30000]
    w = linear(t, l, iters=40)
    print(
        "Energy float validation",
        np.mean((x[50000:] @ w).argmax(1) == y[50000:]),
        flush=True,
    )
    p = soft(t @ w * 0.43)
    h = curvature(t, p)
    h /= h.diagonal().mean()
    c = -(h @ w.ravel()).reshape(w.shape)
    best = 0
    for j, f in enumerate([0.79, 1.3, 2.0]):
        q = anneal(
            h,
            c * f / w.std(),
            B,
            None,
            pop=110,
            steps=150,
            seed=seed + j,
            T=0.48,
            Tend=0.006,
        )
        s = sscore(t[:5000], l[:5000], q, B)
        for k in q[np.argsort(-s)[:8]]:
            score = tr(x, y, B, k)
            if score[0] > best:
                best = score[0]
                pick = k
        print(j, tr(x, y, B, pick), C[pick].astype("u1").tobytes(), flush=True)
    return evolve(x, y, pick, seed=seed, iter=28, ns=64)


def train_energy():
    images, y = load("mnist", "train")
    xx = np.vstack([features(batch) for batch in np.array_split(images, 300)])
    k = deep(xx, y, seed=34)
    return (
        b'from numpy import*;p=argmin([*b"'
        + key(k)
        + b'"]**c_[11:21]@fft.irfftn(square(gradient(X))).T[:4,:4].flat)'
    )
