"""One-line classifiers in the style of Miles Cranmer's 154-byte MNIST program.

    p=argmin([*b"weights"]**c_[9:19]@fft.irfftn(X*d(d(X))).T[:3,:3].flat)

The features are low frequencies of an edge map. Each weight character is
raised to ten powers, one per class. The powers overflow 64-bit integers, so
one character gives ten numbers that look random, and choosing the character
means choosing one of 93 such columns.
"""
import time
import warnings
from dataclasses import dataclass

import numpy as np

CHARS = np.array([c for c in range(32, 127) if c not in (34, 92)])


@dataclass(frozen=True)
class Template:
    """A one-liner with everything fixed except its weight characters."""
    formula: str        # edge map, such as X*d(d(X))
    fft: str            # irfftn, rfftn or fftn
    slice: str          # which low frequencies, such as [:3,:3]
    count: int          # how many of them get a weight
    full: bool = True   # False: keep only the first `count`
    module: str = "numpy"
    power: int = 9      # first of the ten powers

    def features(self):
        cut = "" if self.full else f"[:{self.count}]"
        prefix = "fft." if self.module == "numpy" else ""
        return f"{prefix}{self.fft}({self.formula}).T{self.slice}.flat{cut}"

    def render(self, weights):
        return (f"from {self.module} import*\nd=gradient\n"
                f'p=argmin([*b"{weights}"]**c_[{self.power}:{self.power + 10}]@{self.features()})')

    def size(self):
        return len(self.render("")) + self.count


SHAPES = {
    "mnist": [(f"[:{a},:{b}]", a * b) for a in range(1, 6) for b in range(1, 6)],
    "cifar10": [(f"[0,:{a},:{b}]", a * b) for a in range(1, 5) for b in range(1, 5)]
    + [(f"[:2,:{a},:{b}]", 2 * a * b) for a in range(1, 4) for b in range(1, 4)]
    + [(f"[:,:{a},:{b}]", None) for a in range(1, 4) for b in range(1, 4)],
}
FORMULAS = {"X*d(d(X))": 2, "X*d(d(d(X)))": 3}


def templates(dataset, budget, module="numpy"):
    """Every template whose program is exactly or just under `budget` bytes."""
    axes = {"mnist": 2, "cifar10": 3}[dataset]
    found = []
    for formula, depth in FORMULAS.items():
        planes = np.prod([axes + i for i in range(depth)])
        for fft in ("irfftn", "rfftn", "fftn"):
            for text, cells in SHAPES[dataset]:
                if cells is None:  # all colour frequencies: depends on the transform
                    a, b = int(text[4]), int(text[7])
                    cells = {"irfftn": 4, "rfftn": 2, "fftn": 3}[fft] * a * b
                whole = Template(formula, fft, text, int(cells * planes), True, module)
                room = budget - (whole.size() - whole.count)
                if whole.count <= room:
                    if whole.count >= room - 8:
                        found.append(whole)
                    continue
                for count in range(room, 9, -1):  # cut the list short to fit
                    part = Template(formula, fft, text, count, False, module)
                    if part.size() <= budget:
                        found.append(part)
                        break
    return found


def _features(job):
    expression, images = job
    warnings.simplefilter("ignore")
    scope = {}
    exec("from numpy import*\nd=gradient\nfftn=fft.fftn;rfftn=fft.rfftn;irfftn=fft.irfftn", scope)
    code = compile(f"asarray({expression})", "features", "eval")
    out = []
    for image in images:
        scope["X"] = image
        out.append(eval(code, scope).real)
    return np.array(out, np.float32)


def features(template, images, pool):
    """Compute the template's features with the same code the program will run."""
    expression = template.features()
    return np.concatenate(pool.map(_features, [(expression, part) for part in np.array_split(images, min(16, len(images)))]))


def features_of_many(found, dataset, images, pool):
    """Yield (template, features), computing each transform only once."""
    corner = {"mnist": "[:5,:5]", "cifar10": "[:,:4,:4]"}[dataset]
    low = {}
    for t in found:
        key = t.formula, t.fft
        if key not in low:
            jobs = [(f"fft.{t.fft}({t.formula}).T{corner}", part) for part in np.array_split(images, min(16, len(images)))]
            low[key] = np.concatenate(pool.map(_features, jobs))
        cut = eval(f"lambda x: x{t.slice}.reshape(-1)[:{t.count}]")
        yield t, np.array([cut(x) for x in low[key]])


def codebook(power=9):
    """The ten numbers each character stands for, after 64-bit overflow."""
    with np.errstate(over="ignore"):
        return (CHARS[:, None].astype(np.int64) ** np.arange(power, power + 10)) / 2.0 ** 63


def ridge_score(F, y, Fv, yv):
    """Held-out accuracy with unrestricted weights: a fast guide to good features."""
    mean, std = F.mean(0), F.std(0) + 1e-9
    A = np.c_[(F - mean) / std, np.ones(len(F))].astype(float)
    B = np.c_[(Fv - mean) / std, np.ones(len(Fv))]
    w = np.linalg.solve(A.T @ A + 0.003 * len(F) * np.eye(A.shape[1]), A.T @ np.eye(10)[y])
    return np.mean((B @ w).argmax(1) == yv)


def _loss(S, y):
    top = S.max(1, keepdims=True)
    return (np.log(np.exp(S - top).sum(1)) + top[:, 0] - S[np.arange(len(y)), y]).mean()


def _polish(F, y, chosen, W, scale, sweeps=4, tries=10, rng=None):
    """Coordinate descent on the exact softmax loss, one character at a time."""
    F = F.astype(np.float32)
    W = W.astype(np.float32)
    n, m = F.shape
    Y = np.eye(10, dtype=np.float32)[y]
    chosen = chosen.copy()
    for _ in range(sweeps):
        S = -F @ W[chosen]
        scales = scale * np.exp(np.linspace(-0.6, 0.6, 9))
        losses = [_loss(S * s, y) for s in scales]
        scale, current = scales[int(np.argmin(losses))], min(losses)
        S = S * np.float32(scale)
        changed = 0
        for j in rng.permutation(m):
            P = np.exp(S - S.max(1, keepdims=True))
            P /= P.sum(1, keepdims=True)
            f = np.float32(-scale) * F[:, j]
            gradient = f @ (P - Y) / n
            H = -(P * (f * f)[:, None]).T @ P / n
            H[np.arange(10), np.arange(10)] += (f * f) @ P / n
            old = W[chosen[j]]
            step = W - old
            guess = step @ gradient + 0.5 * ((step @ H) * step).sum(1)
            guess[chosen[j]] = np.inf
            best = None
            for k in np.argsort(guess)[:tries]:
                if guess[k] > 0:
                    break
                S2 = S + f[:, None] * (W[k] - old)
                loss = _loss(S2, y)
                if loss < current - 1e-7:
                    current, best, chosen[j] = loss, S2, k
            if best is not None:
                S, changed = best, changed + 1
        if not changed:
            break
    return chosen, current, scale


def _slope(F, w, Y):
    """Gradient and curvature of the softmax loss at weights w."""
    n, m = F.shape
    S = F @ w
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    H = np.empty((m, 10, m, 10))
    for a in range(10):
        for b in range(a, 10):
            d = P[:, a] * ((a == b) - P[:, b])
            H[:, a, :, b] = H[:, b, :, a] = (F * d[:, None]).T @ F / n
    return F.T @ (P - Y) / n, H


def unrestricted(F, y, smoothing=0.6, steps=6):
    """Best weights if any number were allowed, by Newton's method.

    Heavy label smoothing keeps the loss close to quadratic, which is what
    the annealing below relies on. Returns the weights and the curvature.
    """
    m = F.shape[1]
    Y = np.eye(10)[y] * (1 - smoothing) + smoothing / 10
    w = np.zeros((m, 10))
    for _ in range(steps):
        g, H = _slope(F, w, Y)
        move = np.linalg.solve(H.reshape(10 * m, -1) + 1e-7 * np.eye(10 * m), g.ravel())
        w -= move.reshape(m, 10)
        if abs(move).max() < 1e-3:
            break
    return w, H


def anneal(H, target, W, scales, sweeps, rng):
    """Simulated annealing over the characters, many chains at once.

    The loss is treated as quadratic, so changing a character is priced from
    the curvature alone, without looking at the images again.
    """
    m, chains = len(target), len(scales)
    H = H.transpose(0, 2, 1, 3).astype(np.float32)                        # m, m, 10, 10
    choice = rng.integers(0, len(W), (chains, m))
    scaled = (-W[None] * scales[:, None, None]).astype(np.float32)        # chains, 93, 10
    row = np.arange(chains)
    off = scaled[row[:, None], choice] - target.astype(np.float32)        # chains, m, 10
    pull = np.einsum("ijab,rjb->ria", H, off, optimize=True)
    for t in np.geomspace(2e-2, 3e-5, sweeps):
        for j in rng.permutation(m):
            step = scaled - scaled[row, choice[:, j]][:, None]
            cost = np.einsum("rka,ra->rk", step, pull[:, j])
            cost += 0.5 * ((step @ H[j, j]) * step).sum(2)
            pick = (cost / t - rng.gumbel(size=cost.shape)).argmin(1)     # sample at temperature t
            move = step[row, pick]
            choice[:, j] = pick
            pull += np.einsum("iab,rb->ria", H[:, j], move)
    off = scaled[row[:, None], choice] - target
    return choice, 0.5 * np.einsum("ria,ijab,rjb->r", off, H, off, optimize=True)


def _swap_pairs(F, y, Y, chosen, W, scale, part, checks=40):
    """Change two characters at once: price every pair, test the most promising."""
    W = W.astype(np.float32)
    w = (-W[chosen] * scale).astype(np.float32)
    g, H = _slope(F[part], w, Y[part])
    m = len(chosen)
    H = H.transpose(0, 2, 1, 3)
    steps = -W[None] * scale - w[:, None]                                 # m, 93, 10
    alone = np.einsum("jka,ja->jk", steps, g)
    alone += 0.5 * np.einsum("jka,jab,jkb->jk", steps, H[np.arange(m), np.arange(m)], steps, optimize=True)
    found = []
    for i in range(m):
        half = np.einsum("ka,jab->jkb", steps[i], H[i, i + 1:])           # later positions only
        for j in range(i + 1, m):
            cost = alone[i][:, None] + alone[j] + half[j - i - 1] @ steps[j].T
            k = int(cost.argmin())
            found.append((cost.flat[k], i, j, *divmod(k, len(W))))
    S = F @ w
    current, best = _loss(S, y), None
    for guess, i, j, k, l in sorted(found)[:checks]:
        if guess >= 0:
            break
        loss = _loss(S + F[:, i, None] * steps[i, k] + F[:, j, None] * steps[j, l], y)
        if loss < current - 1e-6:
            current, best = loss, (i, j, k, l)
    if best:
        i, j, k, l = best
        chosen = chosen.copy()
        chosen[i], chosen[j] = k, l
    return chosen, current, best is not None


def search(F, y, seed=0, seconds=60, power=9, start=None, log=None):
    """Choose the characters. Give it longer, or more seeds, for better ones.

    1. Anneal on a quadratic model of the loss, many chains at once.
    2. Polish on the real loss, one character and then two at a time.
    3. Until time runs out: scramble a few characters and polish again.
    """
    deadline = time.time() + seconds
    rng = np.random.default_rng(seed)
    W = codebook(power)
    Y = np.eye(10, dtype=np.float32)[y]
    F = (F / np.sqrt((F.astype(float) ** 2).mean())).astype(np.float32)
    m = F.shape[1]
    part = slice(0, 8000)  # enough images to rank pairs; losses use them all

    def polish(chosen, scale=None, limit=100):
        S = -F @ W[chosen].astype(np.float32)
        grid = np.geomspace(0.01, 30, 40) if scale is None else scale * np.exp(np.linspace(-0.4, 0.4, 7))
        scale = grid[int(np.argmin([_loss(S * np.float32(s), y) for s in grid]))]
        chosen, loss, scale = _polish(F, y, chosen, W, scale, rng=rng)
        better = True
        while better and limit and time.time() < deadline:
            chosen, loss, better = _swap_pairs(F, y, Y, chosen, W, scale, part)
            if better:
                chosen, loss, scale = _polish(F, y, chosen, W, scale, sweeps=1, rng=rng)
            limit -= 1
        return loss, chosen, scale

    if start is None:
        target, H = unrestricted(F.astype(float), y)
        guess = np.sqrt((target ** 2).mean() / (W ** 2).mean())
        choice, energy = anneal(H, target, W, guess * np.geomspace(0.1, 1, 32), 300, rng)
        rough = [polish(choice[r], limit=0) for r in np.argsort(energy)[:6]]
        best = polish(min(rough, key=lambda r: r[0])[1])
    else:
        best = polish(np.array([list(CHARS).index(ord(c)) for c in start]))
    while time.time() < deadline:
        chosen = best[1].copy()
        spots = rng.choice(m, min(m, int(rng.integers(2, 6))), replace=False)
        chosen[spots] = rng.integers(0, len(W), len(spots))
        trial = polish(chosen, best[2])
        if trial[0] < best[0]:
            best = trial
            if log:
                log(f"  seed {seed} loss {best[0]:.4f}, {deadline - time.time():.0f}s left", flush=True)
    return "".join(map(chr, CHARS[best[1]])), best[0]


def accuracy(F, y, weights, power=9):
    with np.errstate(over="ignore"):
        W = np.array([ord(c) for c in weights])[:, None] ** np.arange(power, power + 10)
    return np.mean((F.astype(float) @ W).argmin(1) == y)
