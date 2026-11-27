"""Per-variable summary statistics printed by SINGLE, ported from TESTS.CPP."""

import math

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def basic_stats(x):
    """Mean, min, max and interquartile range, as basic_stats() in TESTS.CPP."""
    n = x.shape[0]
    mean = 0.0
    for i in range(n):          # Sequential sum, like the C++ (np.sum is pairwise)
        mean += x[i]
    mean /= n
    work = np.sort(x)
    k25 = int(0.25 * (n + 1))
    k75 = n - 1 - k25
    return mean, work[0], work[n - 1], work[k75] - work[k25]


@njit(cache=True, error_model="numpy")
def relative_entropy(x):
    """Histogram entropy relative to its maximum, as entropy() in TESTS.CPP."""
    n = x.shape[0]
    if n >= 10000:
        nbins = 20
    elif n >= 1000:
        nbins = 10
    elif n >= 100:
        nbins = 5
    else:
        nbins = 3
    counts = np.zeros(nbins, dtype=np.int64)
    xmin = x[0]
    xmax = x[0]
    for i in range(1, n):
        if x[i] < xmin:
            xmin = x[i]
        if x[i] > xmax:
            xmax = x[i]
    factor = (nbins - 0.00000000001) / (xmax - xmin + 1.e-60)
    for i in range(n):
        k = int(factor * (x[i] - xmin))
        counts[k] += 1
    ent_sum = 0.0
    for i in range(nbins):
        if counts[i] > 0:
            p = counts[i] / n
            ent_sum -= p * math.log(p)
    return ent_sum / math.log(float(nbins))


def summarize(values):
    """Return (mean, min, max, iqr, range/iqr, relative entropy) for the valid values.

    The C++ reads past the array when a variable has no valid cases (bad FTI
    parameters); here all statistics are NaN in that case.
    """
    v = np.ascontiguousarray(values, dtype=np.float64)
    if v.shape[0] == 0:
        nan = float("nan")
        return nan, nan, nan, nan, nan, nan
    mean, vmin, vmax, iqr = basic_stats(v)
    ent = relative_entropy(v)
    return mean, vmin, vmax, iqr, (vmax - vmin) / (iqr + 1.e-60), ent
