"""Download MNIST and CIFAR-10 and load them as numpy arrays."""
import gzip
import io
import os
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("BYTESIZE_DATA", Path(__file__).resolve().parent.parent / "data"))
HELD_OUT = 5000  # the last training images, used to choose between models
CLASSES = {
    "mnist": [str(d) for d in range(10)],
    "cifar10": "airplane automobile bird cat deer dog frog horse ship truck".split(),
}
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
CIFAR_URL = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/"


def _download(url, name):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}", flush=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


def _mnist(split):
    prefix = {"train": "train", "test": "t10k"}[split]
    read = lambda name, skip: np.frombuffer(
        gzip.open(_download(MNIST_URL + name, name)).read(), np.uint8, offset=skip)
    X = read(f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    return X, read(f"{prefix}-labels-idx1-ubyte.gz", 8)


def _cifar10(split):
    import pyarrow.parquet as pq
    from PIL import Image
    path = _download(CIFAR_URL + f"{split}-00000-of-00001.parquet", f"cifar_{split}.parquet")
    table = pq.read_table(path).to_pydict()
    X = np.stack([np.array(Image.open(io.BytesIO(i["bytes"]))) for i in table["img"]])
    return X, np.array(table["label"])


def load(dataset, split):
    """Return (images, labels) as uint8 pixels and integers. split: "train" or "test"."""
    cached = CACHE / f"{dataset}_{split}.npz"
    if not cached.exists():
        X, y = {"mnist": _mnist, "cifar10": _cifar10}[dataset](split)
        part = cached.with_name(f"{os.getpid()}_{cached.name}")  # two runs may start at once
        np.savez(part, X=X, y=y.astype(np.int64))
        part.replace(cached)
    with np.load(cached) as z:
        return z["X"], z["y"]
