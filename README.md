# Byte-sized classifiers

**Image classifiers a few hundred bytes long, weights included, for MNIST and CIFAR-10.**

This whole program reads handwritten digits and gets 91.6% of the MNIST test images right. It is 138 bytes long, and one MNIST image is 784.

```python
from numpy import*
d=gradient
p=argmin([*b"|rbYB~;rGnK[:dg5blX(dn(@|!A@SOgQ'O_.SK(|4Sk@+]kP"]**c_[9:19]@fft.fftn(X*d(d(X))).T[:2,:4].flat)
```

The text in quotes is the trained model. The idea comes from [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563), who posted a 154-byte MNIST classifier with 95.1% accuracy in December 2026. This repo:

- goes smaller on MNIST, at a cost in accuracy, and gives larger and more accurate versions
- extends the idea to **CIFAR-10**, from 142 bytes to 4.5 KB
- asks [how small the weights alone can get](docs/how-small-can-the-weights-get.md)
- includes tools to **train a classifier for any byte budget** you choose

![How it works, on a real test image](assets/how_it_works.png)

[How it works, step by step](docs/how-it-works.md)

## Results

Every program below was run exactly as written on all 10,000 test images. Size counts everything in the file: imports, code and weights. Python and numpy themselves do not count.

### MNIST

| Bytes | Accuracy | Program | Type |
| ---: | ---: | --- | --- |
| 124 | 86.62% | [numpy](models/mnist/mnist_124_numpy.py) | one-liner |
| 126 (122 with pylab) | 87.50% | [numpy](models/mnist/mnist_126_numpy.py), [pylab](models/mnist/mnist_122_pylab.py) | one-liner |
| **127** | **90.60%** | [numpy](models/mnist/mnist_127_numpy.py) | one-liner |
| 138 (134 with pylab) | 91.64% | [numpy](models/mnist/mnist_138_numpy.py), [pylab](models/mnist/mnist_134_pylab.py) | one-liner |
| 144 (140 with pylab) | 92.61% | [numpy](models/mnist/mnist_144_numpy.py), [pylab](models/mnist/mnist_140_pylab.py) | one-liner |
| 145 | 93.44% | [numpy](models/mnist/mnist_145_refit_numpy.py) | one-liner, refit* |
| 146 (142 with pylab) | 92.85% | [numpy](models/mnist/mnist_146_numpy.py), [pylab](models/mnist/mnist_142_pylab.py) | one-liner |
| 146 | 93.65% | [numpy](models/mnist/mnist_146_refit_numpy.py) | one-liner, refit* |
| **302** | **95.01%** | [numpy](models/mnist/mnist_302_numpy.py) | one-liner, 5 values per weight |
| 349 | 95.55% | [numpy](models/mnist/mnist_349_numpy.py) | one-liner, 8 values per weight |
| 568 | 95.22% | [numpy](models/mnist/mnist_568_net_numpy.py) | small net |
| **784** | **97.71%** | [numpy](models/mnist/mnist_784_net_numpy.py) | small net, the size of one raw MNIST image |
| 865 | 98.17% | [numpy](models/mnist/mnist_865_net_numpy.py) | small net |

The `pylab` versions are four bytes shorter and need matplotlib.

\* The search for these two started from the public 54-character key in [ajanraj/mnist](https://github.com/ajanraj/mnist), not from scratch.

**What the extra bytes buy.** The 127, 302 and 349 byte programs look at the same 36 numbers. Only the way they store the weights differs, and that alone is worth five points of accuracy. [More on this](docs/how-small-can-the-weights-get.md).

### CIFAR-10

Ten classes of small colour photos. Guessing gets 10%.

| Bytes | Accuracy | Program | Type |
| ---: | ---: | --- | --- |
| 142 | 30.79% | [numpy](models/cifar10/cifar_142_numpy.py) | one-liner |
| 189 | 33.42% | [numpy](models/cifar10/cifar_189_numpy.py) | one-liner |
| 337 | 39.27% | [numpy](models/cifar10/cifar_337_numpy.py) | one-liner |
| 578 | 42.47% | [numpy](models/cifar10/cifar_578_numpy.py) | one-liner |
| 579 | 45.88% | [numpy](models/cifar10/cifar_579_net_numpy.py) | small net |
| 661 | 47.13% | [numpy](models/cifar10/cifar_661_net_numpy.py) | small net |
| **733** | **50.80%** | [numpy](models/cifar10/cifar_733_net_numpy.py) | small net |
| 1,118 | 54.07% | [numpy](models/cifar10/cifar_1118_net_numpy.py) | small net |
| 1,213 | 55.90% | [numpy](models/cifar10/cifar_1213_net_numpy.py) | small net |
| 1,663 | 60.15% | [numpy](models/cifar10/cifar_1663_net_numpy.py) | small net |
| 2,250 | 61.62% | [numpy](models/cifar10/cifar_2250_net_numpy.py) | small net |
| 3,028 | 64.98% | [numpy](models/cifar10/cifar_3028_net_numpy.py) | small net |
| **4,516** | **66.94%** | [numpy](models/cifar10/cifar_4516_net_numpy.py) | small net |

Three test images per class, with the answers of the 4,516-byte net:

![CIFAR-10 samples and predictions](assets/cifar10_samples.png)

## Compared with other people's models

### MNIST

![MNIST size against accuracy](assets/mnist_size_vs_accuracy.png)

| Model | Size | Accuracy | What the size counts |
| --- | ---: | ---: | --- |
| [ke_vgeniy](https://github.com/paperpaper886/mnist-byte-golf-bench), in Jelly | 96 B | 95.13% | code and weights |
| [Solstice Emporium](https://github.com/paperpaper886/mnist-byte-golf-bench), in Jelly | 128 B | 97.18% | code and weights |
| **This repo, numpy** | **127 B** | **90.60%** | code and weights |
| **This repo, pylab** | **134 B** | **91.64%** | code and weights |
| [ajanraj](https://github.com/ajanraj/mnist), pylab | 143 B | 95.31% | code and weights |
| Lennon J. Shikhman, pylab | 143 B | 95.08% | code and weights |
| [Solstice Emporium](https://x.com/SolsticeEm73365/status/2137307196853739661), numpy | 147 B | 95.26% | code and weights |
| Gary Stafford, numpy | 149 B | 95.02% | code and weights |
| Benedict W. J. Irwin, pylab | 150 B | 95.11% | code and weights |
| [Miles Cranmer, the original](https://x.com/MilesCranmer/status/2137236204248764563), numpy | 154 B | 95.11% | code and weights |
| **This repo, numpy** | **302 B** | **95.01%** | code and weights |
| [3-cent microcontroller net](https://cpldcpu.com/2024/05/02/machine-learning-mnist-inference-on-the-3-cent-microcontroller/) | 424 B | 90.07% | weights |
| [Kilobyte Models](https://arxiv.org/abs/2608.00860) | 524 B | 96.41% | model data |
| [lillycham](https://github.com/lillycham/mnist-golf), machine code | 600 B | 95.10% | code and weights |
| **This repo, numpy** | **784 B** | **97.71%** | code and weights |
| **This repo, numpy** | **865 B** | **98.17%** | code and weights |
| [Philleo-993](https://github.com/jphilleo/mnist-golf-1000), PyTorch | 993 B | 99.25% | code and weights, compressed |
| [Four AI agents](https://arxiv.org/abs/2609.21032) | 1,957 B | 99.41% | code and weights, compressed |
| [Linear classifier, 1998](https://gwern.net/doc/ai/nn/cnn/1998-lecun.pdf) | 31.4 KB | 88.0% | 7,850 weights at 4 bytes |
| [LeNet-5, 1998](https://gwern.net/doc/ai/nn/cnn/1998-lecun.pdf) | 240 KB | 99.05% | 60,000 weights at 4 bytes |

**Where ours stands.** From 143 bytes, other people's one-liners are more accurate than ours. Ours are the smallest numpy and pylab programs we know of, but below 147 bytes they score 87% to 94%, not 95%. [Jelly](https://github.com/DennisMitchell/jellylanguage) is a language designed for very short programs, and its best entries beat ours at every size below 600 bytes.

### CIFAR-10

![CIFAR-10 size against accuracy](assets/cifar10_size_vs_accuracy.png)

| Model | Size | Accuracy | Size relative to our 4,516 B | What the size counts |
| --- | ---: | ---: | ---: | --- |
| **This repo** | **142 B** | **30.79%** | 0.03× | code and weights |
| [smol-cifar](https://arkaung.github.io/smol-cifar/) | 143 B | 25.92% | 0.03× | code and weights |
| **This repo** | **189 B** | **33.42%** | 0.04× | code and weights |
| [smol-cifar](https://arkaung.github.io/smol-cifar/) | 225 B | 31.87% | 0.05× | code and weights |
| [smol-cifar](https://arkaung.github.io/smol-cifar/) | 258 B | 36.96% | 0.06× | code and weights |
| [smol-cifar](https://arkaung.github.io/smol-cifar/) | 413 B | 43.69% | 0.09× | code and weights |
| [smol-cifar](https://arkaung.github.io/smol-cifar/) | 498 B | 46.36% | 0.11× | code and weights |
| **This repo** | **733 B** | **50.80%** | 0.16× | code and weights |
| **This repo** | **1,663 B** | **60.15%** | 0.37× | code and weights |
| **This repo** | **4,516 B** | **66.94%** | 1× | code and weights |
| [Small CNN for 8 KB of memory](https://arxiv.org/abs/2005.04968) | 5.39 KB | 60.4% | 1.2× | model |
| [µNAS](https://arxiv.org/abs/2010.14246) | 11.4 KB | 86.49% | 2.5× | weights at 1 byte |
| [Cifaraki](https://github.com/anadim/cifaraki) | 34.5 KB | 94.35% | 7.6× | code and weights, compressed |
| [Small CNN for 64 KB of memory](https://arxiv.org/abs/2005.04968) | 58.2 KB | 65.7% | 13× | model |
| [ResNet-20](https://arxiv.org/abs/1512.03385) | 1.08 MB | 91.25% | 240× | 0.27M weights at 4 bytes |
| [ResNet-110](https://arxiv.org/abs/1512.03385) | 6.8 MB | 93.57% | 1,500× | 1.7M weights at 4 bytes |
| [MobileNetV2](https://github.com/huyvnphan/PyTorch-CIFAR10) | 8.9 MB | 93.91% | 2,000× | 2.24M weights at 4 bytes |
| [ResNet-18](https://github.com/huyvnphan/PyTorch-CIFAR10) | 44.7 MB | 93.07% | 9,900× | 11.2M weights at 4 bytes |
| [ViT-H/14](https://arxiv.org/abs/2010.11929) | 2.5 GB | 99.50% | 560,000× | 632M weights at 4 bytes |

**Where ours stands.** Ours lead below 200 bytes. smol-cifar leads from 258 to about 600 bytes. From 733 bytes to 4.5 KB we found no other published model at these sizes, which doesn't prove there are none. The larger models are much more accurate: this repo is about how much survives in very little space, not about replacing them.

**How to read these tables.** We ran our own programs, the original and the versions by Shikhman, Stafford, Irwin and Solstice Emporium (147 bytes) ourselves. All other scores are as reported by their authors or by the [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench). Sizes are not all counted the same way, so read the last column before comparing. The data is in [`results/comparison.csv`](results/comparison.csv), checked on 29 December 2026. New entries appear daily, so corrections are welcome.

## Quick start

```sh
git clone https://github.com/elcronos/byte-sized-classifiers
cd byte-sized-classifiers
pip install -r requirements.txt

python -m bytesize.evaluate models/mnist/mnist_138_numpy.py   # score one program
python -m bytesize.evaluate models/*/*.py                     # score them all
python -m pytest                                              # quick checks, no download
```

The first run downloads MNIST (11 MB) or CIFAR-10 (145 MB) into `data/`. Running a classifier needs only 64-bit numpy 2 or newer. Training the nets also needs PyTorch. No GPU is needed.

To use a program yourself, put one image in `X`, run it and read `p`:

```python
from bytesize.data import load, CLASSES
images, labels = load("cifar10", "test")
scope = {"X": images[0].copy()}
exec(open("models/cifar10/cifar_4516_net_numpy.py").read(), scope)
print(CLASSES["cifar10"][int(scope["p"])])
```

`X` must be a writable array of raw 0 to 255 pixels, 28 × 28 for MNIST or 32 × 32 × 3 for CIFAR-10.

## Train your own, for any budget

Give the largest size you allow. The search tries many designs, chooses on held-out training images, and scores the winner on the test set once:

```sh
python -m bytesize.search --dataset mnist --budget 130
python -m bytesize.search --dataset cifar10 --budget 900
```

| Option | Meaning |
| --- | --- |
| `--family oneliner` or `net` | Try only one type. By default both are tried below 700 bytes, and only nets above. |
| `--minutes 10` | One-liners: search time per seed. Longer gives better characters. |
| `--epochs 40` | Nets: training length. |
| `--seeds 8` | Independent attempts. |
| `--module pylab` | One-liners four bytes shorter that need matplotlib. |

To train one particular net, give its layers:

```sh
python -m bytesize.net --dataset cifar10 --channels 8,8,8 --seed 0
```

### Reproduce the nets

| Program | Command, after `python -m bytesize.net` |
| --- | --- |
| MNIST 568 B | `--dataset mnist --channels 4,4,4,8 --epochs 15` |
| MNIST 784 B | `--dataset mnist --channels 4,8,8,8 --epochs 15` |
| MNIST 865 B | `--dataset mnist --channels 8,8,8,8 --epochs 15` |
| CIFAR-10 579 B | `--channels 8,8` |
| CIFAR-10 661 B | `--channels 8,10` |
| CIFAR-10 733 B | `--channels 8,8,8` |
| CIFAR-10 1,118 B | `--channels 9,12,12` |
| CIFAR-10 1,213 B | `--channels 12,12,12` |
| CIFAR-10 1,663 B | `--channels 12,16,16` |
| CIFAR-10 2,250 B | `--channels 12,16,16,16 --epochs 25` |
| CIFAR-10 3,028 B | `--channels 16,24,24 --epochs 25` |
| CIFAR-10 4,516 B | `--channels 16,32,32` |

Expect small differences in size and accuracy between machines, library versions and seeds. The 579, 1,118, 1,663 and 4,516 byte nets were trained with an earlier version of this script that used the same recipe, so their exact weights will not come back. On 4 CPU cores the smallest nets take about two minutes and the largest about ten.

### Reproduce the 124, 127, 302 and 349 byte programs

```sh
python experiments/small_keys/train.py
```

It needs only numpy, uses fixed seeds and tells you whether each result matches the file in `models/`. The two refits come from [numpy-minis](https://github.com/elcronos/numpy-minis), which has the training code for the 145-byte one.

### What to expect from the search

A five-minute run of `--dataset mnist --budget 138 --family oneliner` on 4 CPU cores found a 138-byte program with 90.3% test accuracy. The 91.64% version in this repo comes from a longer search with an earlier version of the script, so the exact 126, 138, 144 and 146 byte one-liners are not reproduced by a single command. More `--minutes` and `--seeds` close the gap.

## What is in the repo

```
models/          the finished programs, named by size
bytesize/        evaluate.py  score a program exactly as written
                 search.py    find the best program for a byte budget
                 oneliner.py  one-liner designs and the character search
                 net.py       train small nets and write them as short programs
                 data.py      download and load the images
experiments/     small_keys/    train the 124, 127, 302 and 349 byte programs
                 weights_only/  how far 37 to 1,540 bytes of weights go
scripts/         rebuild the results table and the figures
results/         every number in this README, with sources (CSV and JSON)
docs/            how it works, and how small the weights can get
tests/           fast checks
```

## Fair testing

- Weights and designs are chosen on training images. The last 5,000 training images are held out to choose between candidates (10,000 for the 124, 127, 145, 302 and 349 byte programs).
- The 146-byte refit is an exception: its full search was not kept, and it is listed because it scored higher on the test images than a later one that did better on held-out images (93.48%). Treat its 93.65% as slightly optimistic.
- Otherwise, test images were used only for scoring. Several sizes were scored during this project, so treat differences of a few tenths of a percent as noise.
- numpy does a lot of work for these programs, and it is far larger than 154 bytes. The size counted is what had to be written and learned.

## Credits

- **Miles Cranmer** had the original idea and wrote the 154-byte program: edge maps, low frequencies, and weights from overflowing powers of characters. He reports finding it with an AI model and [PySR](https://github.com/MilesCranmer/PySR).
- **Lennon J. Shikhman, Benedict W. J. Irwin and Gary Stafford** shortened it in the comments. Our one-liners reuse the `T[:3,:3].flat` slice and the `pylab` import from those versions.
- **[smol-cifar](https://github.com/arkaung/smol-cifar)** unpacks base-3 weights with `3**c_[:4]`. Using that form made our nets shorter.
- **[ajanraj](https://github.com/ajanraj/mnist)** anneals characters on a quadratic model of the loss. Our character search uses the same idea with its own code. The 145-byte and 146-byte refits started from the 54-character key published there, which uses the 3 × 3 slice by **Solstice Emporium**.
- MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. CIFAR-10 is by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.

Code in this repo is under the [MIT licence](LICENSE). Programs by other people belong to their authors and are linked, not included. Miles Cranmer's program is quoted once in `docs/` to explain it.
