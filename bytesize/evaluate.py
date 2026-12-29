"""Score classifier programs exactly as written, one image at a time.

    python -m bytesize.evaluate models/mnist/*.py models/cifar10/*.py

A program finds one uint8 image in X and leaves its class number in p.
Its size is the size of the file. The programs are executed: read other
people's files before scoring them.
"""
import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .data import CLASSES, load

_images = None


def _load_worker(images):
    global _images
    _images = images
    warnings.simplefilter("ignore")


def _run(job):
    source, start, stop = job
    code = compile(source, "classifier", "exec")
    out = []
    for i in range(start, stop):
        scope = {"X": _images[i].copy()}
        exec(code, scope)
        out.append(int(scope["p"]))
    return out


def predict(source, images, workers=None):
    """Run a program on every image and return its answers."""
    edges = np.linspace(0, len(images), 33).astype(int)
    jobs = [(source, a, b) for a, b in zip(edges, edges[1:]) if b > a]
    with Pool(workers, _load_worker, (images,)) as pool:
        return np.concatenate(pool.map(_run, jobs, chunksize=1))


def dataset_of(path):
    return "cifar10" if "cifar" in str(path).lower() else "mnist"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--dataset", choices=CLASSES, help="default: taken from the path")
    ap.add_argument("--per-class", action="store_true")
    a = ap.parse_args()
    for path in a.files:
        name = a.dataset or dataset_of(path.resolve())
        X, y = load(name, "test")
        source = path.read_bytes()
        p = predict(source, X)
        print(f"{len(source):5d} bytes  {np.mean(p == y):.2%}  {path}", flush=True)
        if a.per_class:
            for k, label in enumerate(CLASSES[name]):
                print(f"      {label:<11}{np.mean(p[y == k] == k):.0%}")


if __name__ == "__main__":
    main()
