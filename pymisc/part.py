"""PART.CPP: partition an array into roughly equal-size bins without splitting ties.

An exact port of Masters' partition().  Its two properties (from his comments):

1. If npart is at least the number of distinct values, the result has one bin
   per distinct value.
2. With few or no ties and npart much less than n, the bins have equal or very
   nearly equal sizes.

Values closer than 1e-12 * (1 + |a| + |b|) count as ties, as in the C++.
"""

import math

import numpy as np
from numba import njit

from pysingle._numerics import qsortdsi


@njit(cache=True, error_model="numpy")
def _partition(n, data, npart, bnds, bins):
    """The body of partition(); returns the final number of partitions."""
    if npart > n:  # Defend against a careless user
        npart = n
    np_ = npart

    x = np.empty(n, dtype=np.float64)
    ix = np.empty(n, dtype=np.int64)
    indices = np.empty(n, dtype=np.int64)
    bin_end = np.empty(np_, dtype=np.int64)

    # Sort the data and give tied values the same integer rank
    for i in range(n):
        x[i] = data[i]
        indices[i] = i
    qsortdsi(0, n - 1, x, indices)

    k = 0
    ix[0] = 0
    for i in range(1, n):
        if x[i] - x[i - 1] >= 1.e-12 * (1.0 + math.fabs(x[i]) + math.fabs(x[i - 1])):
            k += 1
        ix[i] = k

    # Initial bounds: equal numbers of cases, ignoring ties
    k = 0
    for i in range(np_):
        j = (n - k) // (np_ - i)
        k += j
        bin_end[i] = k - 1

    # Iterate until no internal bound splits a tie
    ibound_best = 0
    isplit_best = 0
    while True:
        tie_found = False
        for ibound in range(np_ - 1):
            if ix[bin_end[ibound]] == ix[bin_end[ibound] + 1]:  # Splits a tie: remove it
                for i in range(ibound + 1, np_):
                    bin_end[i - 1] = bin_end[i]
                np_ -= 1
                tie_found = True
                break
        if not tie_found:
            break

        # Find the split of a remaining bin whose smaller side is largest
        istart = 0
        nbest = -1
        for ibound in range(np_):
            istop = bin_end[ibound]
            for i in range(istart, istop):
                if ix[i] == ix[i + 1]:
                    continue
                nleft = i - istart + 1
                nright = istop - i
                if nleft < nright:
                    if nleft > nbest:
                        nbest = nleft
                        ibound_best = ibound
                        isplit_best = i
                else:
                    if nright > nbest:
                        nbest = nright
                        ibound_best = ibound
                        isplit_best = i
            istart = istop + 1

        if nbest < 0:  # No split possible (more partitions asked than distinct values)
            continue

        ibound = np_ - 1
        while ibound >= ibound_best:
            bin_end[ibound + 1] = bin_end[ibound]
            ibound -= 1
        bin_end[ibound_best] = isplit_best
        np_ += 1

    for ibound in range(np_):
        bnds[ibound] = x[bin_end[ibound]]

    istart = 0
    for ibound in range(np_):
        istop = bin_end[ibound]
        for i in range(istart, istop + 1):
            bins[indices[i]] = ibound
        istart = istop + 1

    return np_


def partition(data, npart):
    """Partition data into at most npart bins without splitting tied values.

    Returns (npart, bounds, bins):
      npart   the number of bins found (fewer than asked when ties force it,
              and never more than len(data))
      bounds  float array of length npart: the upper bound (inclusive) of each bin
      bins    int array, the bin (0 .. npart-1) of each value of data
    """
    data = np.ascontiguousarray(data, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("data must be one-dimensional")
    n = len(data)
    npart = int(npart)
    if n < 1 or npart < 1:   # the C++ has undefined behaviour here
        raise ValueError("partition needs at least one value and npart >= 1")
    bnds = np.empty(min(npart, n), dtype=np.float64)
    bins = np.empty(n, dtype=np.int64)
    found = _partition(n, data, npart, bnds, bins)
    return found, bnds[:found].copy(), bins
