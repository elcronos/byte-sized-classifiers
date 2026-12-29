# How it works

## The one-liners

Here is Miles Cranmer's original, 154 bytes with the weights inside:

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

`X` is one 28 × 28 image and `p` is the digit it reads.

![The four steps on a real test image](../assets/how_it_works.png)

1. **Find the edges.** `d(d(X))` measures how fast the brightness changes, twice.
   Multiplying by `X` keeps only the parts that lie on ink. One image becomes
   six edge maps: horizontal and vertical changes, and combinations of them.
2. **Keep the big shapes.** `fft.irfftn` splits the edge maps into waves, from
   slow ones that describe the overall shape to fast ones that describe fine
   detail. Digits differ in overall shape, so a few dozen of the slowest are enough.
3. **Turn text into weights.** A classifier needs one weight per feature per
   digit. Storing 54 × 10 numbers normally takes far more than 154 bytes. Here
   each feature gets one character. The character's code, such as 71 for `G`, is
   raised to ten different powers. These numbers are too big for a 64-bit
   integer, so they wrap around and come out looking random. One character
   therefore gives ten weights.
4. **Pick a digit.** Multiply, add up ten scores, and take the smallest. Some
   programs here use `argmax` and take the largest instead. The idea is the same.

Nobody can choose ten weights freely with one character: there are only 93
usable characters, so only 93 possible sets of ten. Training means searching for
the combination of characters that works best. That works because the features
already do most of the job. With free weights they reach about 97% on held-out
images.

### What we changed

| Change | Bytes saved | Cost |
| --- | ---: | --- |
| `fftn` in place of `irfftn` | 2 | Scores become complex. `argmin` compares real parts first, so it still works. |
| `c_[9:19]` in place of `c_[11:21]` | 1 | Different random-looking weights, so a new search. |
| 48 or 36 weights in place of 54 | 6 or 18 | Less information, and most of the accuracy we lose. |

### How the search works

`bytesize/oneliner.py` works in three stages, on training images only:

1. Near a good solution the loss is almost a bowl. Its shape can be computed once,
   and then the effect of changing a character is known without looking at the
   images again. Simulated annealing uses this to try many character sets quickly.
2. The best results are polished on the real loss, changing one character at a
   time and then every pair of characters.
3. Until time runs out, a few characters are scrambled and polished again.

Longer runs and more seeds give better characters.

## The nets

CIFAR-10 photos vary too much for one step of edge finding. From roughly 600 bytes up, a small
convolutional net does better. This is a whole program apart from its strings:

```python
from numpy import*
for b,c,s in(b"...",8,2),(b"...",8,2),(b"...",10,1):X*=X>0;a=c_[:len(X)-2:s]+r_[:3];X=einsum("abcde,bdef",(X-mean(X))[a][:,:,a],([*b]//3**c_[:4]%3-1).reshape(3,3,-1,c))
p=argmax(X.sum((0,1)))
```

Each pass of the loop is one layer with weights `b`, `c` output channels and stride `s`:

- `X*=X>0` sets negative values to zero (ReLU).
- `X-mean(X)` centres the values.
- `[a][:,:,a]` cuts out every 3 × 3 patch.
- `[*b]//3**c_[:4]%3-1` unpacks each character into four weights, each -1, 0 or +1.
- `einsum` multiplies patches by weights and adds up.

The final layer has ten channels. Adding each over the image gives one score per class.

### Bytes that cost nothing

These changes make the program shorter without changing any answer:

- **No division by the standard deviation.** The net has no biases, so scaling
  the input scales every score equally and the largest stays the largest.
  Training still divides, to keep the numbers in a sensible range.
- **Plain indexing** replaces numpy's long `sliding_window_view`.
- **Reordering hidden channels.** A backslash in a string costs two bytes. Channel
  order is arbitrary, so we shuffle until few backslashes are left.

### Training

Weights are kept as ordinary numbers while training and rounded to -1, 0 or +1
each time they are used. Gradients pass straight through the rounding. Two
settings mattered most: centring and scaling the whole image together
instead of each channel separately, and never letting the hidden weights grow beyond 1.5.
