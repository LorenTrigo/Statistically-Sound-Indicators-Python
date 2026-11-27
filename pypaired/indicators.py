"""Paired-market indicators, ported from COMP_VAR.CPP, SPEARMAN.CPP and
PURIFY.CPP of Paired.

Market 1 is the market the indicator is about (e.g. a stock); market 2 is the
reference (e.g. the OEX index):
  CORRELATION      Spearman rho of the two closes over the lookback (x50)
  DEVIATION        how far log close 1 is from its regression on log close 2
  (LOG) PURIFY     close 1 (or its log) minus what market 2's trend,
                   acceleration and volatility predict
  TREND/CMMA DIFF  TREND or CMMA of market 1 minus that of market 2
TREND_CMMA.CPP is identical to Mult's, so trend()/cmma() come from pymult.
"""

import math

import numpy as np
from numba import njit

from pysingle._numerics import legendre_3, normal_cdf, qsortds
from pymult.indicators import cmma, log_true_range, trend
from ._svd import backsub, svdcmp

VAR_CORRELATION = 10
VAR_DELTA_CORRELATION = 12
VAR_DEVIATION = 14
VAR_PURIFY = 16
VAR_LOG_PURIFY = 18
VAR_TREND_DIFF = 20
VAR_CMMA_DIFF = 22


@njit(cache=True, error_model="numpy")
def spearman(n, var1, var2, x, y):
    """Spearman rho (-1 to 1) with tie correction; x, y are work arrays."""
    for i in range(n):
        x[i] = var1[i]
        y[i] = var2[i]

    qsortds(0, n - 1, x, y)
    x_tie = 0.0
    j = 0
    while j < n:
        val = x[j]
        k = j + 1
        while k < n:
            if x[k] > val:
                break
            k += 1
        ntied = k - j
        x_tie += float(ntied) * ntied * ntied - ntied
        rank = 0.5 * (float(j) + float(k) + 1.0)
        while j < k:
            x[j] = rank
            j += 1

    qsortds(0, n - 1, y, x)
    y_tie = 0.0
    j = 0
    while j < n:
        val = y[j]
        k = j + 1
        while k < n:
            if y[k] > val:
                break
            k += 1
        ntied = k - j
        y_tie += float(ntied) * ntied * ntied - ntied
        rank = 0.5 * (float(j) + float(k) + 1.0)
        while j < k:
            y[j] = rank
            j += 1

    dn = float(n)
    ssx = (dn * dn * dn - dn - x_tie) / 12.0
    ssy = (dn * dn * dn - dn - y_tie) / 12.0
    rankerr = 0.0
    for j in range(n):
        diff = x[j] - y[j]
        rankerr += diff * diff
    return 0.5 * (ssx + ssy - rankerr) / math.sqrt(ssx * ssy + 1.e-20)


@njit(cache=True, error_model="numpy")
def _correlation(delta, p1, p2, close1, close2, output):
    n = close1.shape[0]
    lookback = int(p1 + 0.5)
    if lookback < 2:
        lookback = 2
    front_bad = lookback - 1
    if front_bad > n:
        front_bad = n
    for i in range(front_bad):
        output[i] = 0.0

    x = np.empty(lookback)
    y = np.empty(lookback)
    for icase in range(front_bad, n):
        start = icase - lookback + 1
        output[icase] = 50.0 * spearman(lookback, close2[start:icase + 1],
                                        close1[start:icase + 1], x, y)

    if delta:
        length = int(p2 + 0.5)
        if length < 1:
            length = 1
        front_bad += length
        if front_bad > n:
            front_bad = n
        for icase in range(n - 1, front_bad - 1, -1):
            output[icase] -= output[icase - length]
        for i in range(1, length + 1):
            output[front_bad - i] = 0.0
    return front_bad


@njit(cache=True, error_model="numpy")
def _deviation(p1, p2, close1, close2, output):
    n = close1.shape[0]
    lookback = int(p1 + 0.5)
    length = int(p2 + 0.5)
    if lookback < 2:
        lookback = 2
    front_bad = lookback - 1
    if front_bad > n:
        front_bad = n
    for i in range(front_bad):
        output[i] = 0.0

    for icase in range(front_bad, n):
        xmean = 0.0
        ymean = 0.0
        for i in range(lookback):
            k = icase - i
            xmean += math.log(close2[k])
            ymean += math.log(close1[k])
        xmean /= lookback
        ymean /= lookback

        xss = 0.0
        xy = 0.0
        for i in range(lookback):
            k = icase - i
            xdiff = math.log(close2[k]) - xmean
            ydiff = math.log(close1[k]) - ymean
            xss += xdiff * xdiff
            xy += xdiff * ydiff
        if xss > 0.0:
            coef = xy / xss
        else:
            coef = 1.0

        s = 0.0
        diff = 0.0
        for i in range(lookback - 1, -1, -1):
            k = icase - i
            xdiff = math.log(close2[k]) - xmean
            ydiff = math.log(close1[k]) - ymean
            diff = ydiff - coef * xdiff
            s += diff * diff
        denom = math.sqrt(s / lookback)

        if denom > 0.0:
            output[icase] = diff / denom
            factor = 1.0 / math.exp(math.log(float(lookback)) / 6.0)
            output[icase] = 100.0 * normal_cdf(factor * output[icase]) - 50.0
        else:
            output[icase] = 0.0

    if length > 1:
        alpha = 2.0 / (length + 1.0)
        smoothed = output[front_bad]
        for icase in range(front_bad + 1, n):
            smoothed = alpha * output[icase] + (1.0 - alpha) * smoothed
            output[icase] = smoothed
    return front_bad


@njit(cache=True, error_model="numpy")
def _purify_one(use_log, cur, predicted, predictor, lookback, trend_length, accel_length,
                vol_length, npred, leg1, leg2, a, u, w, v, b, work, state, coefs):
    """Purify::compute() for the bar `cur` (the window runs backwards from it)."""
    cols = npred + 1
    p = 0
    for icase in range(lookback):
        pos = cur - icase
        if trend_length:
            s = 0.0
            start = pos - trend_length + 1
            for i in range(trend_length):
                s += leg1[i] * math.log(predictor[start + i])
            a[p] = s
            p += 1
        if accel_length:
            s = 0.0
            start = pos - accel_length + 1
            for i in range(accel_length):
                s += leg2[i] * math.log(predictor[start + i])
            a[p] = s
            p += 1
        if vol_length:
            s = 0.0
            start = pos - vol_length + 1
            for i in range(vol_length - 1):
                s += abs(math.log(predictor[start + i] / predictor[start + i + 1]))
            a[p] = s / (vol_length - 1)
            p += 1
        a[p] = 1.0
        p += 1
        if use_log:
            b[icase] = math.log(predicted[pos])
        else:
            b[icase] = predicted[pos]

    svdcmp(a, lookback, cols, u, w, v, work, state)
    backsub(1.e-7, lookback, cols, u, w, v, b, work, coefs)

    p = 0
    mse = 0.0
    for icase in range(lookback):
        s = coefs[npred]
        for i in range(npred):
            s += coefs[i] * a[p]
            p += 1
        p += 1
        diff = b[icase] - s
        mse += diff * diff
    mse = math.sqrt(mse / lookback)

    s = coefs[npred]
    for i in range(npred):
        s += coefs[i] * a[i]
    diff = b[0] - s
    return diff / (mse + 1.e-6)


@njit(cache=True, error_model="numpy")
def _purify(use_log, p1, p2, p3, p4, close1, close2, output):
    n = close1.shape[0]
    lookback = int(p1 + 0.5)
    trend_length = int(p2 + 0.5)
    accel_length = int(p3 + 0.5)
    vol_length = int(p4 + 0.5)
    max_length = trend_length
    if accel_length > max_length:
        max_length = accel_length
    if vol_length > max_length:
        max_length = vol_length
    if lookback < 2:
        lookback = 2
    front_bad = lookback + max_length - 1
    if front_bad > n:
        front_bad = n

    npred = (1 if trend_length else 0) + (1 if accel_length else 0) + (1 if vol_length else 0)
    cols = npred + 1
    if cols > lookback:              # The C++ SVD constructor fails: no valid values
        front_bad = n
    for i in range(front_bad):
        output[i] = 0.0
    if cols > lookback:
        return front_bad

    # As in the C++, the Legendre coefficients are computed for `lookback`
    # points and their first trend_length / accel_length values are used.
    leg1, leg2, _ = legendre_3(lookback)
    a = np.empty(lookback * cols)
    u = np.empty(lookback * cols)
    w = np.empty(cols)
    v = np.empty(cols * cols)
    b = np.empty(lookback)
    work = np.empty(cols)
    state = np.empty(1)
    coefs = np.empty(4)
    for icase in range(front_bad, n):
        r = _purify_one(use_log, icase, close1, close2, lookback, trend_length, accel_length,
                        vol_length, npred, leg1, leg2, a, u, w, v, b, work, state, coefs)
        output[icase] = 100.0 * normal_cdf(0.5 * r) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def _diff(use_trend, p1, p2, high1, low1, close1, high2, low2, close2, output):
    n = close1.shape[0]
    lookback = int(p1 + 0.5)
    atr_length = int(p2 + 0.5)
    work2 = np.empty(n)
    work3 = np.empty(n)
    lt1 = log_true_range(high1, low1, close1)
    lt2 = log_true_range(high2, low2, close2)
    if use_trend:
        front_bad = (lookback - 1) if (lookback - 1) > atr_length else atr_length
        trend(n, lookback, atr_length, high1, low1, close1, lt1, work2)
        trend(n, lookback, atr_length, high2, low2, close2, lt2, work3)
    else:
        front_bad = lookback if lookback > atr_length else atr_length
        cmma(n, lookback, atr_length, high1, low1, close1, lt1, work2)
        cmma(n, lookback, atr_length, high2, low2, close2, lt2, work3)
    for icase in range(front_bad):
        output[icase] = 0.0
    for icase in range(front_bad, n):
        output[icase] = work2[icase] - work3[icase]
    return front_bad


class VarResult:
    __slots__ = ("values", "n_done", "first_date", "last_date", "ret_val")

    def __init__(self, values, n_done, first_date, last_date, ret_val=0):
        self.values = values
        self.n_done = n_done
        self.first_date = first_date
        self.last_date = last_date
        self.ret_val = ret_val


def comp_var(var_num, p1, p2, p3, p4, high1, low1, close1, high2, low2, close2):
    """Compute one variable for date-aligned markets 1 and 2 (1-D arrays).

    Returns VarResult(values, n_done, first_date, last_date) like the C++.
    """
    h1, l1, c1, h2, l2, c2 = (np.ascontiguousarray(x, dtype=np.float64)
                              for x in (high1, low1, close1, high2, low2, close2))
    n = c1.shape[0]
    output = np.zeros(n)
    if var_num in (VAR_CORRELATION, VAR_DELTA_CORRELATION):
        front_bad = _correlation(var_num == VAR_DELTA_CORRELATION, p1, p2, c1, c2, output)
    elif var_num == VAR_DEVIATION:
        front_bad = _deviation(p1, p2, c1, c2, output)
    elif var_num in (VAR_PURIFY, VAR_LOG_PURIFY):
        front_bad = _purify(var_num == VAR_LOG_PURIFY, p1, p2, p3, p4, c1, c2, output)
    elif var_num in (VAR_TREND_DIFF, VAR_CMMA_DIFF):
        front_bad = _diff(var_num == VAR_TREND_DIFF, p1, p2, h1, l1, c1, h2, l2, c2, output)
    else:
        raise ValueError(f"Unknown variable code {var_num}")
    return VarResult(output, n - front_bad, front_bad, n - 1)
