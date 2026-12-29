"""Ternary convolutional nets that unpack themselves from a string.

    python -m bytesize.net --dataset cifar10 --channels 8,8 --strides 2,2,1

Every weight is -1, 0 or +1. Four weights make a number from 0 to 80, which is
stored as one printable character. A net has no biases, so scaling its input
scales every later value by the same factor and never changes the largest
score: training divides by the standard deviation to keep numbers tame, and the
generated program leaves that division out.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from .data import HELD_OUT, load

_CHAR = {}
for _k in range(32, 127):
    if _k not in (34, 92):  # quote and backslash would need escaping
        _CHAR.setdefault(_k % 81, chr(_k))
_CHAR[92 % 81] = "\\\\"  # the one value only a backslash can hold: two bytes


def pack(w):
    """Pack (3, 3, in, out) weights in {-1, 0, 1} into text, four per character."""
    digits = (w.ravel().astype(int) + 1)
    digits = np.r_[digits, np.ones(-len(digits) % 4, int)].reshape(4, -1)
    return "".join(_CHAR[v] for v in [1, 3, 9, 27] @ digits)


def shuffle_channels(weights, tries=300, seed=0):
    """Reorder hidden channels, which changes nothing, to use fewer backslashes."""
    rng = np.random.default_rng(seed)
    weights = [w.copy() for w in weights]
    size = lambda i: sum(len(pack(w)) for w in weights[i:i + 2])
    for _ in range(3):
        for i in range(len(weights) - 1):
            best = size(i), weights[i], weights[i + 1]
            a, b = weights[i], weights[i + 1]
            for _ in range(tries):
                order = rng.permutation(a.shape[3])
                weights[i], weights[i + 1] = a[..., order], b[:, :, order]
                if size(i) < best[0]:
                    best = size(i), weights[i], weights[i + 1]
            _, weights[i], weights[i + 1] = best
    return weights


def render(weights, strides, dataset, shuffle=True):
    """Write the whole classifier as a short numpy program."""
    if shuffle:
        weights = shuffle_channels(weights)
    layers = ",".join(f'(b"{pack(w)}",{w.shape[3]},{s})' for w, s in zip(weights, strides))
    unpack = "[*b]//3**c_[:4]%3-1"
    if all(w.size % 4 == 0 for w in weights):
        unpack = f"({unpack}).reshape(3,3,-1,c)"
    else:
        unpack = f"resize({unpack},(3,3,X.shape[2],c))"
    grey = "X=X[:,:,None]\n" if dataset == "mnist" else ""
    return (f"from numpy import*\n{grey}for b,c,s in{layers}:"
            f'X*=X>0;a=c_[:len(X)-2:s]+r_[:3];X=einsum("abcde,bdef",(X-mean(X))[a][:,:,a],{unpack})\n'
            "p=argmax(X.sum((0,1)))")


def size_of(channels, dataset):
    """Bytes for a net with these hidden channels, assuming no backslashes."""
    ends = [1 if dataset == "mnist" else 3, *channels, 10]
    weights = [np.zeros((3, 3, a, b), int) for a, b in zip(ends, ends[1:])]
    return len(render(weights, [1] * len(weights), dataset, shuffle=False))


def train(dataset, channels, strides, epochs=30, seed=0, lr=0.1, use_all=False,
          augment=None, batch=250, threads=None, log=print):
    """Train and return (weights, held-out accuracy). use_all trains on all images."""
    import torch
    import torch.nn.functional as F
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    X, y = load(dataset, "train")
    X = torch.tensor(X).float() / 255
    X = X[:, None] if X.ndim == 3 else X.permute(0, 3, 1, 2)
    y = torch.tensor(y)
    Xv, yv = X[-HELD_OUT:], y[-HELD_OUT:]
    n = len(X) if use_all else len(X) - HELD_OUT
    flip = dataset == "cifar10" if augment is None else augment
    ends = [X.shape[1], *channels, 10]
    params = [torch.nn.Parameter(torch.randn(b, a, 3, 3)) for a, b in zip(ends, ends[1:])]

    def ternary(w, through):
        scaled = w / w.abs().mean((1, 2, 3), keepdim=True)
        t = scaled.round().clamp(-1, 1)
        return scaled + (t - scaled).detach() if through else t

    def net(x, through=True):
        for i, w in enumerate(params):
            x = F.relu(x)
            dims = (1, 2, 3)
            x = (x - x.mean(dims, keepdim=True)) / (x.std(dims, keepdim=True, unbiased=False) + 1e-3)
            x = F.conv2d(x, ternary(w, through), stride=strides[i]) / w[0].numel() ** 0.5
        return x.mean((2, 3)) * 4

    def held_out():
        with torch.no_grad():
            p = torch.cat([net(b, False) for b in Xv.split(500)]).argmax(1)
        return (p == yv).float().mean().item()

    steps = epochs * (n // batch)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    start = time.time()
    for epoch in range(epochs):
        order = torch.randperm(n)
        for k in range(n // batch):
            i = order[k * batch:(k + 1) * batch]
            x = X[i].flip(3) if flip and k % 2 else X[i]
            loss = F.cross_entropy(net(x), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(-1.5, 1.5)
        if log and (epoch % 5 == 4 or epoch == epochs - 1):
            log(f"  {channels} seed {seed} epoch {epoch + 1}/{epochs} "
                f"held-out {held_out():.2%} {time.time() - start:.0f}s", flush=True)
    weights = [ternary(p, False).detach().permute(2, 3, 1, 0).numpy().astype(np.int8) for p in params]
    return weights, held_out()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    numbers = lambda s: [int(v) for v in s.split(",")]
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], default="cifar10")
    ap.add_argument("--channels", type=numbers, default=[8, 8], help="hidden channels, such as 12,16,16")
    ap.add_argument("--strides", type=numbers, help="one per layer, one more than --channels; default fits 1 to 4 hidden layers")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--all", action="store_true", help="train on every image; held-out score is then meaningless")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args()
    strides = a.strides or {1: [2, 1], 2: [2, 2, 1], 3: [2, 1, 2, 1], 4: [2, 1, 2, 1, 1]}.get(len(a.channels), [])
    if len(strides) != len(a.channels) + 1:
        ap.error("--strides needs one number per layer: one more than --channels")
    weights, score = train(a.dataset, a.channels, strides, a.epochs, a.seed, a.lr, a.all, threads=a.threads)
    source = render(weights, strides, a.dataset)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.dataset}_{len(source.encode())}_net_seed{a.seed}.py"
    path.write_text(source)
    print(f"{len(source.encode())} bytes, held-out {score:.2%}: {path}")


if __name__ == "__main__":
    main()
