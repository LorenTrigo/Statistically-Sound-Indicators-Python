"""Govinda Khalsa's Follow Through Index, ported from FTI.CPP.

The C++ FTI class keeps state between process() calls only as scratch space,
so it is expressed here as plain functions over arrays, which numba compiles
efficiently.
"""

import math

import numpy as np
from numba import njit

from ._numerics import PI, qsortdsi


@njit(cache=True, error_model="numpy")
def find_coefs(period, half_length, c):
    """FIR lowpass filter coefficients (Otnes) for one period, into c[0..half_length]."""
    d0 = 0.35577019
    d = (0.35577019, 0.2436983, 0.07211497, 0.00630165)

    fact = 2.0 / period
    c[0] = fact
    fact *= PI
    for i in range(1, half_length + 1):
        c[i] = math.sin(i * fact) / (i * PI)

    c[half_length] *= 0.5

    sumg = c[0]
    for i in range(1, half_length + 1):
        s = d0
        fact = i * PI / half_length
        for j in range(1, 4):
            s += 2.0 * d[j] * math.cos(j * fact)
        c[i] *= s
        sumg += 2.0 * c[i]

    for i in range(half_length + 1):
        c[i] /= sumg


@njit(cache=True, error_model="numpy")
def make_coefs(min_period, max_period, half_length):
    coefs = np.empty((max_period - min_period + 1, half_length + 1))
    for p in range(min_period, max_period + 1):
        find_coefs(p, half_length, coefs[p - min_period])
    return coefs


@njit(cache=True, error_model="numpy")
def process(data, icase, use_log, min_period, max_period, half_length, lookback,
            beta, noise_cut, coefs, filtered, width, fti, sorted_idx,
            y, diff_work, leg_work, sort_work):
    """FTI::process() for the chronological series `data` with current bar icase.

    Fills filtered/width/fti (one entry per period) and sorted_idx (indices of
    the FTI local maxima, largest first).  Returns the number of entries in
    sorted_idx.  y, diff_work, leg_work and sort_work are scratch arrays of
    lengths lookback+half_length, lookback, lookback and nper.
    """
    nper = max_period - min_period + 1
    extreme_type = 0
    extreme_value = 0.0
    n_legs = 0
    longest_leg = 0.0
    prior = 0.0

    k = icase
    for i in range(lookback - 1, -1, -1):
        if use_log:
            y[i] = math.log(data[k])
        else:
            y[i] = data[k]
        k -= 1

    # Least-squares line through the most recent half_length+1 points, extended
    xmean = -0.5 * half_length
    ymean = 0.0
    for i in range(half_length + 1):
        ymean += y[lookback - 1 - i]
    ymean /= half_length + 1.0

    xsq = 0.0
    xy = 0.0
    for i in range(half_length + 1):
        xdiff = -i - xmean
        ydiff = y[lookback - 1 - i] - ymean
        xsq += xdiff * xdiff
        xy += xdiff * ydiff
    slope = xy / xsq
    for i in range(half_length):
        y[lookback + i] = (i + 1.0 - xmean) * slope + ymean

    for iperiod in range(min_period, max_period + 1):
        cptr = coefs[iperiod - min_period]

        for iy in range(half_length, lookback):
            s = cptr[0] * y[iy]
            for i in range(1, half_length + 1):
                s += cptr[i] * (y[iy + i] + y[iy - i])

            if iy == lookback - 1:
                filtered[iperiod - min_period] = s

            diff_work[iy - half_length] = abs(y[iy] - s)

            if iy == half_length:
                extreme_type = 0
                extreme_value = s
                n_legs = 0
                longest_leg = 0.0
            elif extreme_type == 0:
                if s > extreme_value:
                    extreme_type = -1
                elif s < extreme_value:
                    extreme_type = 1
            elif iy == lookback - 1:
                if extreme_type != 0:
                    leg_work[n_legs] = abs(extreme_value - s)
                    n_legs += 1
                    if leg_work[n_legs - 1] > longest_leg:
                        longest_leg = leg_work[n_legs - 1]
            else:
                if extreme_type == 1 and s > prior:
                    leg_work[n_legs] = extreme_value - prior
                    n_legs += 1
                    if leg_work[n_legs - 1] > longest_leg:
                        longest_leg = leg_work[n_legs - 1]
                    extreme_type = -1
                    extreme_value = prior
                elif extreme_type == -1 and s < prior:
                    leg_work[n_legs] = prior - extreme_value
                    n_legs += 1
                    if leg_work[n_legs - 1] > longest_leg:
                        longest_leg = leg_work[n_legs - 1]
                    extreme_type = 1
                    extreme_value = prior

            prior = s

        # Sorting values (not indices), so any correct sort gives the same result
        diff_work[:lookback - half_length].sort()
        i = int(beta * (lookback - half_length + 1)) - 1
        if i < 0:
            i = 0
        width[iperiod - min_period] = diff_work[i]

        noise_level = noise_cut * longest_leg
        s = 0.0
        n = 0
        for i in range(n_legs):
            if leg_work[i] > noise_level:
                s += leg_work[i]
                n += 1
        if n > 0:
            s /= n
        else:
            s = np.nan  # C++ divides 0.0 by 0, which also gives NaN
        fti[iperiod - min_period] = s / (width[iperiod - min_period] + 1.e-5)

    n = 0
    for i in range(nper):
        if i == 0 or i == nper - 1 or (fti[i] >= fti[i - 1] and fti[i] >= fti[i + 1]):
            sort_work[n] = -fti[i]
            sorted_idx[n] = i
            n += 1

    qsortdsi(0, n - 1, sort_work, sorted_idx)
    return n


@njit(cache=True, error_model="numpy")
def fti_series(close, front_bad, use_log, min_period, max_period, half_length,
               lookback, beta, noise_cut, which, output):
    """Compute one FTI-derived indicator for icase = front_bad .. n-1.

    which: 0=lowpass, 1=best period, 2=best width, 3=best FTI (raw; the
    caller applies the igamma compression).
    """
    nper = max_period - min_period + 1
    coefs = make_coefs(min_period, max_period, half_length)
    filtered = np.empty(nper)
    width = np.empty(nper)
    fti = np.empty(nper)
    sorted_idx = np.empty(nper, dtype=np.int64)
    y = np.empty(lookback + half_length)
    diff_work = np.empty(lookback)
    leg_work = np.empty(lookback)
    sort_work = np.empty(nper)

    for icase in range(front_bad, close.shape[0]):
        process(close, icase, use_log, min_period, max_period, half_length,
                lookback, beta, noise_cut, coefs, filtered, width, fti, sorted_idx,
                y, diff_work, leg_work, sort_work)
        k = sorted_idx[0]
        if which == 0:
            if use_log:
                output[icase] = math.exp(filtered[k])
            else:
                output[icase] = filtered[k]
        elif which == 1:
            output[icase] = min_period + k
        elif which == 2:
            if use_log:
                value = filtered[k]
                term = width[k]
                output[icase] = 0.5 * (math.exp(value + term) - math.exp(value - term))
            else:
                output[icase] = width[k]
        else:
            output[icase] = fti[k]
