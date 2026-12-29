"""How far do 77 to 1,540 bytes of weights go on CIFAR-10, if code is free?

    python experiments/weights_only/cifar10.py

The features are fixed: colour contrasts, edge directions, symmetry and texture
on a coarse grid. Only the weights in the .bin files next to this script are learned.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from bytesize.data import load  # noqa: E402


def features(images):
    n = len(images)
    x = images.astype(np.float32)

    # Fold horizontally: distance to the center matters more than left vs right.
    def pool(a):
        p = a.reshape(n, 4, 8, 4, 8).mean((2, 4))
        return ((p[:, :, :2] + p[:, :, :1:-1]) / 2).reshape(n, 8)

    gray = x.mean(1)
    red, green, blue = x.transpose(1, 0, 2, 3)
    parts = [(pool(gray) - 120) / 60, pool(red - green) / 25, pool(blue - green) / 30]
    y, z = np.gradient(gray, axis=(1, 2))
    # Orient horizontal gradients toward the center on both sides.
    z[:, :, 16:] *= -1
    mag = np.hypot(y, z)
    energy = pool(mag)
    parts += [np.sqrt(energy / 16) - 1]
    # Eight unsigned direction bins and coarse signed gradients.
    for angle in np.arange(8) * np.pi / 8:
        projection = z * np.cos(angle) + y * np.sin(angle)
        aligned = np.maximum(np.abs(projection) - 0.92387953 * mag, 0)
        parts.append(np.sqrt(100 * pool(aligned) / (energy + 3)) - 1)
    parts += [pool(y) / 6, pool(z) / 6]
    # Distinguish sharp edges and texture from soft color transitions.
    for axis in (1, 2):
        d = np.diff(gray, axis=axis, n=2)
        d = np.concatenate([d.take([0], axis), d, d.take([-1], axis)], axis)
        parts.append(pool(np.abs(d)) / (energy + 3) - 0.5)
    parts += [
        np.sqrt(pool(mag**2)) / (energy + 3) - 1,
        pool(np.abs(red - blue)) / 35 - 0.5,
        pool(np.abs(gray - gray[:, :, ::-1])) / 50 - 0.7,
        (gray.std((1, 2))[:, None] - 50) / 25,
        np.ones((n, 1)),
    ]
    return np.hstack(parts).astype("f")


def scale_inputs(a):
    b = a.astype(float).copy()
    v = b[:, :152].reshape(-1, 19, 8)
    v[:, [0, 1, 2, 17, 18]] *= 0.5
    v[:, 12:14] *= 0.25
    v[:, [3, 14, 15, 16]] *= 1.5
    return b


def codebook(bits):
    """Ten weights for every code: a base raised to ten powers, with 64-bit overflow."""
    bases = np.random.default_rng(42).permutation(256)[: 2**bits].astype(np.int64)
    with np.errstate(over="ignore"):
        w = (bases[:, None] ** np.arange(11, 21, dtype=np.int64)) / 2.0**63
    return w - w.mean(1, keepdims=True)


def weights(size):
    """154 features by 10 classes, from a file of `size` bytes."""
    blob = (HERE / f"cifar{size}.bin").read_bytes()
    assert len(blob) == size
    if size == 1540:
        return np.frombuffer(blob, "i1").reshape(154, 10)
    bits = size * 8 // 154
    n = int.from_bytes(blob, "little")
    return codebook(bits)[[n >> bits * i & 2**bits - 1 for i in range(154)]]


def predict(images, size):
    """Classify N x 32 x 32 x 3 uint8 images."""
    parts = np.array_split(images.transpose(0, 3, 1, 2), len(images) // 500 or 1)
    return (scale_inputs(np.vstack([features(p) for p in parts])) @ weights(size)).argmax(1)


if __name__ == "__main__":
    X, y = load("cifar10", "test")
    for size in (77, 116, 154, 1540):
        print(f"{size:5d} bytes of weights  {np.mean(predict(X, size) == y):.2%}", flush=True)
