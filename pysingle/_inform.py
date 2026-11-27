"""Entropy and mutual information of price-change words, ported from INFORM.CPP.

Both take x in REVERSE chronological order (x[0] is the current bar), as the
C++ does.
"""

import math

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def entropy(nx, wordlen, x):
    nb = 1
    for _ in range(wordlen):
        nb *= 2
    bins = np.zeros(nb, dtype=np.int64)

    for i in range(wordlen, nx):
        k = 1 if x[i - 1] > x[i] else 0
        for j in range(1, wordlen):
            k *= 2
            if x[i - j - 1] > x[i - j]:
                k += 1
        bins[k] += 1

    ent = 0.0
    for i in range(nb):
        p = bins[i] / (nx - wordlen)
        if p > 0.0:
            ent -= p * math.log(p)
    return ent / math.log(nb)


@njit(cache=True, error_model="numpy")
def mut_inf(nx, wordlen, x):
    nb = 2
    for _ in range(wordlen):
        nb *= 2
    bins = np.zeros(nb, dtype=np.int64)
    dep0 = 0.0
    dep1 = 0.0

    n = nx - wordlen - 1
    m = nb // 2

    for i in range(n):
        k = 1 if x[i] > x[i + 1] else 0
        if k:
            dep1 += 1
        else:
            dep0 += 1
        for j in range(1, wordlen + 1):
            k *= 2
            if x[i + j] > x[i + j + 1]:
                k += 1
        bins[k] += 1

    dep0 /= n
    dep1 /= n

    MI = 0.0
    for i in range(m):
        hist_marg = (bins[i] + bins[i + m]) / n
        p = bins[i] / n
        if p > 0.0:
            MI += p * math.log(p / (hist_marg * dep0))
        p = bins[i + m] / n
        if p > 0.0:
            MI += p * math.log(p / (hist_marg * dep1))
    return MI
