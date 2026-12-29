"""Tools for training and measuring image classifiers a few hundred bytes long."""
import os

# One image at a time through tiny matrices: BLAS threads only add overhead.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
