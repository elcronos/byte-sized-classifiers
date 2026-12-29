# How small can the weights get?

The main results count everything in the file. These experiments ask what happens
when the weights and the code are measured separately.

## One character per feature is a tight squeeze

The [127-byte program](../models/mnist/mnist_127_numpy.py) looks at 36 low frequencies
of a digit and stores one character for each. A character stands for ten weights, one
per digit, but there are only 93 characters, so only 93 possible sets of ten.

Keep the same 36 features and let every weight be chosen on its own:

| How the 360 weights are stored | Weights | Whole program | MNIST accuracy |
| --- | ---: | ---: | ---: |
| one character per feature | 36 B | [127 B](../models/mnist/mnist_127_numpy.py) | 90.60% |
| each weight is one of 5 values | 105 B | [302 B](../models/mnist/mnist_302_numpy.py) | 95.01% |
| each weight is one of 8 values | 135 B | [349 B](../models/mnist/mnist_349_numpy.py) | 95.55% |
| ordinary 32-bit numbers | 1,440 B | not a single program | 96.36% |

The features were good enough for 96% all along. The 127-byte program loses most of
its accuracy in how the weights are written down, not in what it looks at.

The 302 and 349 byte programs write all 360 weights as one huge number in base 36.
`n//5**i%5` reads weight `i` back out.

To train all four programs of this family, including the 124-byte one, run
`python experiments/small_keys/train.py`. It uses only numpy and fixed seeds.
With numpy 2.3.5 on 64-bit Linux it rebuilt the files here byte for byte. Other versions may give
slightly different characters.

## MNIST with 37 bytes of weights

If code costs nothing, 37 bytes of weights reach **95.67%**. That is more than Miles
Cranmer's 154-byte program, which has 57 bytes of weights. The
[whole program](../experiments/weights_only/mnist_37.py) is 1,231 bytes, so it is a
poor choice when everything counts: 784 bytes gets 97.71%.

Three things make it work:

- **Fewer, cheaper characters.** 50 characters are kept. About half choose from only 40 characters.
  Packed together they fill 37 bytes, or 46 printable characters.
- **A second look.** Each digit is also straightened and resized, and the same weights are used again.
- **A hand-written rule about loops.** Digits such as 0, 6, 8 and 9 have holes, and the code
  checks for them. This is knowledge in the code, not in the weights. Without it the
  score is 95.23%.

The search started from the public 54-character key in [ajanraj/mnist](https://github.com/ajanraj/mnist).

```sh
python -m bytesize.evaluate --dataset mnist experiments/weights_only/mnist_37.py
```

## CIFAR-10 with 77 to 1,540 bytes of weights

154 fixed features describe colour contrasts, edge directions, symmetry and texture.
Only the weights are learned.

| Weights | How they are stored | CIFAR-10 accuracy |
| ---: | --- | ---: |
| 77 B | 16 possible sets of ten per feature | 44.37% |
| 116 B | 64 possible sets | 51.44% |
| 154 B | 256 possible sets, one byte per feature | 53.91% |
| 1,540 B | one byte per weight | 65.73% |

These sizes leave out the feature code, so do not compare them with the programs in
the main table.

```sh
python experiments/weights_only/cifar10.py
```

## Where these come from

These experiments were first published in [numpy-minis](https://github.com/elcronos/numpy-minis).
It also has work that is not copied here: refits of other people's MNIST programs,
a packer for storing many programs together, and CIFAR-10 networks from 66 to 561 KB.
