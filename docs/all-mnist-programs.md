# Every MNIST program

All were run exactly as written on the 10,000 test images. The [README](../README.md) shows a shorter list.
Some sizes here are beaten by a smaller or equally small program. They are kept for comparison.

| Bytes | Accuracy | Program | Type |
| ---: | ---: | --- | --- |
| 124 (120 with pylab) | 86.62% | [numpy](../models/mnist/mnist_124_numpy.py), [pylab](../models/mnist/mnist_120_pylab.py) | one-liner |
| 126 (122 with pylab) | 87.50% | [numpy](../models/mnist/mnist_126_numpy.py), [pylab](../models/mnist/mnist_122_pylab.py) | one-liner |
| 127 (123 with pylab) | 90.60% | [numpy](../models/mnist/mnist_127_numpy.py), [pylab](../models/mnist/mnist_123_pylab.py) | one-liner |
| 138 (134 with pylab) | 91.64% | [numpy](../models/mnist/mnist_138_numpy.py), [pylab](../models/mnist/mnist_134_pylab.py) | one-liner |
| 144 (140 with pylab) | 92.61% | [numpy](../models/mnist/mnist_144_numpy.py), [pylab](../models/mnist/mnist_140_pylab.py) | one-liner |
| 145 | 93.44% | [numpy](../models/mnist/mnist_145_refit_numpy.py) | one-liner, refit |
| 146 (142 with pylab) | 92.85% | [numpy](../models/mnist/mnist_146_numpy.py), [pylab](../models/mnist/mnist_142_pylab.py) | one-liner |
| 146 | 93.65% | [numpy](../models/mnist/mnist_146_refit_numpy.py) | one-liner, refit |
| 302 | 95.01% | [numpy](../models/mnist/mnist_302_numpy.py) | one-liner, 5 values per weight |
| 349 | 95.55% | [numpy](../models/mnist/mnist_349_numpy.py) | one-liner, 8 values per weight |
| 568 | 95.22% | [numpy](../models/mnist/mnist_568_net_numpy.py) | small net |
| 784 | 97.71% | [numpy](../models/mnist/mnist_784_net_numpy.py) | small net |
| 865 | 98.17% | [numpy](../models/mnist/mnist_865_net_numpy.py) | small net |

The `pylab` versions use the same weights, are four bytes shorter and need matplotlib.

The two refits started from the public 54-character key in [ajanraj/mnist](https://github.com/ajanraj/mnist).
The 146-byte refit was chosen partly on test images, so treat its score as slightly optimistic.
