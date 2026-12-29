"""Fast checks that need no dataset. Run: python -m pytest"""
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pytest

from bytesize import net, oneliner, search
from bytesize.evaluate import dataset_of

MODELS = sorted(Path(__file__).parent.parent.glob("models/*/*.py"))


def run(source, image):
    scope = {"X": image.copy()}
    exec(source, scope)
    return scope["p"]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_file_name_gives_its_size_and_it_runs(path):
    if "pylab" in path.name:
        pytest.importorskip("pylab")
    assert len(path.read_bytes()) == int(re.search(r"_(\d+)_", path.name)[1])
    shape = (32, 32, 3) if dataset_of(path) == "cifar10" else (28, 28)
    image = np.random.default_rng(0).integers(0, 256, shape, np.uint8)
    assert 0 <= run(path.read_text(), image) <= 9


@pytest.mark.parametrize("dataset,channels,strides", [
    ("cifar10", (8, 6), [2, 2, 1]), ("mnist", (4,), [2, 1]), ("cifar10", (9, 5, 7), [2, 1, 2, 1])])
def test_generated_net_matches_a_plain_convolution(dataset, channels, strides):
    rng = np.random.default_rng(1)
    ends = [1 if dataset == "mnist" else 3, *channels, 10]
    weights = [rng.integers(-1, 2, (3, 3, a, b)) for a, b in zip(ends, ends[1:])]
    source = net.render(weights, strides, dataset)
    for _ in range(5):
        image = rng.integers(0, 256, (28, 28) if dataset == "mnist" else (32, 32, 3), np.uint8)
        x = image.reshape(*image.shape[:2], -1).astype(float)
        for w, s in zip(weights, strides):
            x = np.maximum(x, 0)
            x = (x - x.mean()) / x.std()
            size = range(0, len(x) - 2, s)
            x = np.array([[np.tensordot(x[i:i + 3, j:j + 3], w, 3) for j in size] for i in size])
        assert run(source, image) == x.sum((0, 1)).argmax()


@pytest.mark.parametrize("dataset,budget", [("mnist", 130), ("mnist", 143), ("cifar10", 200)])
def test_templates_fit_the_budget(dataset, budget):
    found = oneliner.templates(dataset, budget)
    assert found
    for t in found:
        assert len(t.render("!" * t.count)) == t.size() <= budget


def test_net_shapes_fit_the_budget():
    for channels, _ in search.net_shapes("cifar10", 1100):
        assert net.size_of(channels, "cifar10") <= 1100


def test_character_search_learns():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 600)
    F = rng.normal(size=(10, 20))[y] + 0.2 * rng.normal(size=(600, 20))
    weights, _ = oneliner.search(F, y, seconds=2)
    assert oneliner.accuracy(F, y, weights) > 0.6


def test_shared_features_match_the_program():
    images = np.random.default_rng(2).integers(0, 256, (5, 32, 32, 3), np.uint8)
    found = oneliner.templates("cifar10", 200)[::25]
    with Pool(1) as pool:
        for t, F in oneliner.features_of_many(found, "cifar10", images, pool):
            assert np.allclose(F, oneliner.features(t, images, pool), rtol=1e-4, atol=1e-2)
