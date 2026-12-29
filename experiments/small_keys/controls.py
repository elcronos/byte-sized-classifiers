"""Give each of the 360 weights its own small integer, on the same 36 features."""

from train import coarse, curvature, fit, np, quality, save, soft


def quantize(x, y, w, levels, seed, steps=800, pop=90):
    # Hessian based variable precision for the final linear layer
    t = x[:32000]
    W = w.ravel()
    num = w.size
    p = soft(t @ w * 0.40)
    h = curvature(t, p)
    h /= np.mean(h.diagonal())
    c = -(W @ h)
    rng = np.random.default_rng(seed)
    # per-chain scale, each class gets the same scale
    g = np.linspace(0.65, 4.2, pop)[:, None] * (w.std() * 2 / (levels - 1))
    U = rng.integers(levels, size=(pop, num), dtype="i")
    v = U * g
    r = (v @ h + c).astype("f")
    d = h.astype("f")
    g = g.astype("f")
    values = np.arange(levels, dtype="f")[None]
    for it, temp in enumerate(np.geomspace(0.79, 0.006, steps)):
        noise = rng.random((num, pop, levels), dtype="f")
        np.maximum(noise, 1e-8, out=noise)
        np.log(noise, out=noise)
        np.negative(noise, out=noise)
        np.log(noise, out=noise)
        noise *= temp if it < steps - 3 else 0
        for j in rng.permutation(num):
            delta = values - U[:, j, None]
            energy = delta * (r[:, j, None] / g + 0.5 * d[j, j] * delta) + noise[j]
            new = energy.argmin(1)
            r += ((new - U[:, j]) * g[:, 0])[:, None] * d[j]
            U[:, j] = new
    return U.reshape(pop, -1, 10)


def refinegrid(x, y, U, levels, seed=65, iters=12):
    rng = np.random.default_rng(seed)
    u = U.astype("i").copy()
    for i in range(iters):
        ids = rng.choice(len(y), 11000, replace=False)
        z = x[ids] @ u
        k = rng.choice([0.7, 1.0, 1.25, 1.5]) * 2.5 / (levels - 1)
        a = x[ids]
        t = y[ids]
        p = soft(z * k)
        w = p[np.arange(len(t)), t] ** 0.4
        h = curvature(a * np.sqrt(w[:, None]), p) * k
        g = (a.T @ ((p - np.eye(10)[t]) * w[:, None])).ravel()
        delta = np.arange(levels) - u.ravel()[:, None]
        base = delta * g[:, None] + 0.5 * h.diagonal()[:, None] * delta * delta
        # pairs of scalar changes, rank with Hessian
        H = (
            h[:, None, :, None] * delta[:, :, None, None] * delta[None, None, :, :]
            + base[:, :, None, None]
            + base[None, None]
        )
        H[np.arange(u.size), :, np.arange(u.size), :] = 1e12
        flat = H.ravel()
        first = np.argpartition(flat, 64)[:64]
        rows, offs, rows2, offs2 = np.unravel_index(first, H.shape)
        A = np.tile(u.ravel(), (65, 1))
        A[np.arange(64), rows] = offs
        A[np.arange(64), rows2] = offs2
        A = np.unique(A.reshape(65, len(u), 10), axis=0)
        s = 0.75 if i < 5 else 0.38
        v = coarse(x[:10000], y[:10000], np.arange(levels), A, s)
        best = A[np.argsort(v)[-5:]]
        scores = np.array([quality(x, y, vv, s) for vv in np.vstack([u[None], best])])
        j = np.argmax(scores @ np.array([0.8, 1.0, 0.8]))
        if j:
            u = best[j - 1]
    return u


def encode(weights, levels):
    """Return an exact binary table and a separate, self-contained printable program."""
    n = 0
    for value in weights.T.ravel()[::-1]:
        n = n * levels + int(value)
    payload = n.to_bytes(((levels**360 - 1).bit_length() + 7) // 8, "big")
    # The Python representation uses base 36, which int() handles directly.
    digits = np.base_repr(n, base=36)
    text = (
        'from numpy import*;d=gradient;n=int("'
        + digits
        + '",36);p=argmax(array([n//'
        + str(levels)
        + "**i%"
        + str(levels)
        + " for i in range(360)]).reshape(10,36)@fft.fftn(X*d(d(X))).T[:2,:3].flat)"
    )
    return payload, text.encode("ascii")


def decode(payload, levels):
    n = int.from_bytes(payload, "big")
    return np.array([n // levels**i % levels for i in range(360)]).reshape(10, 36).T


def rebuild(x, y, out):
    u = x[:50000]
    lab = y[:50000]
    w = fit(u, lab)
    for levels, filename in ((5, "mnist_302_numpy.py"), (8, "mnist_349_numpy.py")):
        config = (36, 220, 64)
        options = quantize(u, lab, w, levels, *config)
        scores = np.array([quality(u, lab, v)[0] for v in options])
        best = options[scores.argmax()]
        if levels == 5:
            best = refinegrid(u, lab, best, levels)
        p, source = encode(best, levels)
        np.testing.assert_array_equal(best, decode(p, levels))
        print(f"{levels} levels validation", quality(x[50000:], y[50000:], best)[0])
        save(filename, source, out)
