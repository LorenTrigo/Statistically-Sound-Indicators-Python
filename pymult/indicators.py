"""Multiple-market indicators, ported from COMP_VAR.CPP and TREND_CMMA.CPP of Mult.

Prices are 2-D arrays of shape (n_markets, n_cases), date-aligned.

Speed-ups that keep the results bit-identical to the C++:
  * MAHAL, ABS RATIO/SHIFT and (DELTA) COHERENCE compute the one-bar log
    returns log(close[t]/close[t-1]) once instead of once per use: it is the
    same expression on the same doubles, so the values are the same bits;
  * the covariance sums keep, for every matrix element, the C++ order of
    accumulation over the lookback window (only the loop nesting differs);
  * with a cache dict (api.compute passes one), work shared by several
    variables is done once: see comp_var.
"""

import math

import numpy as np
from numba import njit

from pysingle._numerics import F_CDF, normal_cdf, qsortd
from . import _janus as J
from ._linalg import evec_rs, invert

# Variable codes (CONST.H of Mult)
VAR_TREND_RANK = 10
VAR_CMMA_RANK = 12
VAR_TREND_MEDIAN = 14
VAR_CMMA_MEDIAN = 16
VAR_TREND_RANGE = 18
VAR_CMMA_RANGE = 20
VAR_TREND_IQR = 22
VAR_CMMA_IQR = 24
VAR_TREND_CLUMP = 26
VAR_CMMA_CLUMP = 28
VAR_MAHAL = 50
VAR_ABS_RATIO = 52
VAR_ABS_SHIFT = 54
VAR_COHERENCE = 56
VAR_DELTA_COHERENCE = 58
VAR_JANUS_INDEX_MARKET = 80
VAR_JANUS_INDEX_DOM = 82
VAR_JANUS_RAW_RS = 84
VAR_JANUS_FRACTILE_RS = 86
VAR_JANUS_DELTA_FRACTILE_RS = 88
VAR_JANUS_RSS = 90
VAR_JANUS_DELTA_RSS = 92
VAR_JANUS_DOM = 94
VAR_JANUS_DOE = 96
VAR_JANUS_RAW_RM = 98
VAR_JANUS_FRACTILE_RM = 100
VAR_JANUS_DELTA_FRACTILE_RM = 102
VAR_JANUS_RS_LEADER_EQUITY = 104
VAR_JANUS_RS_LAGGARD_EQUITY = 106
VAR_JANUS_RS_PS = 108
VAR_JANUS_RS_LEADER_ADVANTAGE = 110
VAR_JANUS_RS_LAGGARD_ADVANTAGE = 112
VAR_JANUS_RM_LEADER_EQUITY = 114
VAR_JANUS_RM_LAGGARD_EQUITY = 116
VAR_JANUS_RM_PS = 118
VAR_JANUS_RM_LEADER_ADVANTAGE = 120
VAR_JANUS_RM_LAGGARD_ADVANTAGE = 122
VAR_JANUS_CMA_OOS = 130
VAR_JANUS_LEADER_CMA_OOS = 132
VAR_JANUS_OOS_AVG = 150

TREND_VARS = (VAR_TREND_RANK, VAR_TREND_MEDIAN, VAR_TREND_RANGE, VAR_TREND_IQR,
              VAR_TREND_CLUMP)
CMMA_VARS = (VAR_CMMA_RANK, VAR_CMMA_MEDIAN, VAR_CMMA_RANGE, VAR_CMMA_IQR,
             VAR_CMMA_CLUMP)
EIGEN_VARS = (VAR_ABS_RATIO, VAR_ABS_SHIFT, VAR_COHERENCE, VAR_DELTA_COHERENCE)
JANUS_VARS = tuple(range(VAR_JANUS_INDEX_MARKET, VAR_JANUS_RM_LAGGARD_ADVANTAGE + 1, 2)) + (
    VAR_JANUS_CMA_OOS, VAR_JANUS_LEADER_CMA_OOS, VAR_JANUS_OOS_AVG)


# ----------------------------------------------------------------------------
#  TREND_CMMA.CPP
# ----------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def log_true_range(high, low, close):
    """lt[i] = log of the true-range ratio of bar i, exactly as atr(use_log=1)
    computes it inside its loop (lt[0] is unused)."""
    n = close.shape[0]
    lt = np.zeros(n)
    for i in range(1, n):
        term = high[i] / low[i]
        if high[i] / close[i - 1] > term:
            term = high[i] / close[i - 1]
        if close[i - 1] / low[i] > term:
            term = close[i - 1] / low[i]
        lt[i] = math.log(term)
    return lt


@njit(cache=True, error_model="numpy")
def log_atr(icase, length, lt, high, low):
    """atr(1, icase, length, ...) from precomputed terms: same sum, same order."""
    if length == 0:
        return math.log(high[icase] / low[icase])
    s = 0.0
    for i in range(icase - length + 1, icase + 1):
        s += lt[i]
    return s / length


@njit(cache=True, error_model="numpy")
def trend(n, lookback, atr_length, high, low, close, lt, output):
    front_bad = (lookback - 1) if (lookback - 1) > atr_length else atr_length
    for icase in range(front_bad):
        output[icase] = 0.0

    work = np.empty(lookback)
    s = 0.0
    for i in range(lookback):
        work[i] = 2.0 * i / (lookback - 1.0) - 1.0
        s += work[i] * work[i]
    s = math.sqrt(s)
    for i in range(lookback):
        work[i] /= s

    for icase in range(front_bad, n):
        dot_prod = 0.0
        mean = 0.0
        j = 0
        for k in range(icase - lookback + 1, icase + 1):
            price = math.log(close[k])
            mean += price
            dot_prod += price * work[j]
            j += 1
        mean /= lookback

        k = lookback - 1
        if lookback == 2:
            k = 2
        denom = log_atr(icase, atr_length, lt, high, low) * k
        output[icase] = dot_prod * 2.0 / (denom + 1.e-60)

        yss = 0.0
        rsq = 0.0
        j = 0
        for k in range(icase - lookback + 1, icase + 1):
            price = math.log(close[k])
            diff = price - mean
            yss += diff * diff
            pred = dot_prod * work[j]
            j += 1
            diff = diff - pred
            rsq += diff * diff
        rsq = 1.0 - rsq / (yss + 1.e-60)
        if rsq < 0.0:
            rsq = 0.0
        output[icase] *= rsq
        output[icase] = 100.0 * normal_cdf(output[icase]) - 50.0


@njit(cache=True, error_model="numpy")
def cmma(n, lookback, atr_length, high, low, close, lt, output):
    front_bad = lookback if lookback > atr_length else atr_length
    for icase in range(front_bad):
        output[icase] = 0.0

    for icase in range(front_bad, n):
        s = 0.0
        for k in range(icase - lookback, icase):
            s += math.log(close[k])
        s /= lookback
        denom = log_atr(icase, atr_length, lt, high, low)
        if denom > 0.0:
            denom *= math.sqrt(lookback + 1.0)
            output[icase] = (math.log(close[icase]) - s) / denom
            output[icase] = 100.0 * normal_cdf(1.0 * output[icase]) - 50.0
        else:
            output[icase] = 0.0


# ----------------------------------------------------------------------------
#  Cross-sectional statistics (COMP_VAR.CPP).  These sort x in place.
# ----------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def first_pctile(n, x):
    count = 0
    first = x[0]
    for i in range(1, n):
        if x[i] <= first:
            count += 1
    return 100.0 * count / (n - 1.0)


@njit(cache=True, error_model="numpy")
def median(n, x):
    qsortd(0, n - 1, x)
    if n % 2:
        return x[n // 2]
    return 0.5 * (x[n // 2 - 1] + x[n // 2])


@njit(cache=True, error_model="numpy")
def value_range(n, x):
    xmin = x[0]
    xmax = x[0]
    for i in range(1, n):
        if x[i] < xmin:
            xmin = x[i]
        if x[i] > xmax:
            xmax = x[i]
    return xmax - xmin


@njit(cache=True, error_model="numpy")
def iqr(n, x):
    qsortd(0, n - 1, x)
    return x[3 * n // 4] - x[n // 4]


@njit(cache=True, error_model="numpy")
def clump(n, x):
    qsortd(0, n - 1, x)
    k = int(0.4 * (n + 1)) - 1
    if k < 0:
        k = 0
    m = n - k - 1
    if x[k] > 0.0:
        return x[k]
    elif x[m] < 0.0:
        return x[m]
    return 0.0


@njit(cache=True, error_model="numpy")
def _market_matrix(use_trend, lookback, atr_length, high, low, close):
    """big_work of the C++: big[icase, imarket] = TREND or CMMA of each market."""
    n_markets = close.shape[0]
    n = close.shape[1]
    big = np.empty((n, n_markets))
    work = np.empty(n)
    for imarket in range(n_markets):
        lt = log_true_range(high[imarket], low[imarket], close[imarket])
        if use_trend:
            trend(n, lookback, atr_length, high[imarket], low[imarket], close[imarket], lt, work)
        else:
            cmma(n, lookback, atr_length, high[imarket], low[imarket], close[imarket], lt, work)
        for icase in range(n):
            big[icase, imarket] = work[icase]
    return big


@njit(cache=True, error_model="numpy")
def _cross_stat(var_num, front_bad, big, output):
    """The cross-sectional statistic of each row of big (rows are sorted in place)."""
    n = big.shape[0]
    n_markets = big.shape[1]
    for icase in range(front_bad):
        output[icase] = 0.0
    for icase in range(front_bad, n):
        x = big[icase]
        if var_num == VAR_TREND_RANK or var_num == VAR_CMMA_RANK:
            output[icase] = first_pctile(n_markets, x) - 50.0
        elif var_num == VAR_TREND_MEDIAN or var_num == VAR_CMMA_MEDIAN:
            output[icase] = median(n_markets, x)
        elif var_num == VAR_TREND_RANGE or var_num == VAR_CMMA_RANGE:
            output[icase] = value_range(n_markets, x)
        elif var_num == VAR_TREND_IQR or var_num == VAR_CMMA_IQR:
            output[icase] = iqr(n_markets, x)
        else:
            output[icase] = clump(n_markets, x)


def _cross_section(var_num, lookback, atr_length, high, low, close, output, cache):
    use_trend = var_num in TREND_VARS
    if use_trend:
        front_bad = max(lookback - 1, atr_length)
    else:
        front_bad = max(lookback, atr_length)
    key = ("TREND" if use_trend else "CMMA", lookback, atr_length)
    big = cache.get(key)
    if big is None:
        big = _market_matrix(use_trend, lookback, atr_length, high, low, close)
        cache[key] = big
    _cross_stat(var_num, front_bad, big.copy(), output)
    return front_bad


# ----------------------------------------------------------------------------
#  MAHAL
# ----------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def _log_returns(close):
    """R[m, t] = log(close[m, t] / close[m, t-1]); R[m, 0] is unused."""
    n_markets = close.shape[0]
    n = close.shape[1]
    R = np.zeros((n_markets, n))
    for m in range(n_markets):
        for t in range(1, n):
            R[m, t] = math.log(close[m, t] / close[m, t - 1])
    return R


@njit(cache=True, error_model="numpy")
def _mahal(lookback, n_to_smooth, close, output):
    n_markets = close.shape[0]
    n = close.shape[1]
    front_bad = lookback
    R = _log_returns(close)
    nk = lookback - 1
    work1 = np.empty(n_markets)
    D = np.empty((nk, n_markets))          # D[k-1, m] = diff for window bar k
    cov = np.empty(n_markets * n_markets)
    inv = np.empty(n_markets * n_markets)
    rwork = np.empty(n_markets * n_markets + 2 * n_markets)
    iwork = np.empty(n_markets, dtype=np.int64)
    det = np.empty(1)
    cur = np.empty(n_markets)

    for icase in range(front_bad):
        output[icase] = 0.0

    for icase in range(front_bad, n):
        for m in range(n_markets):
            work1[m] = math.log(close[m, icase - 1] / close[m, icase - lookback]) / (lookback - 1)
        for k in range(1, lookback):
            for m in range(n_markets):
                D[k - 1, m] = R[m, icase - k] - work1[m]

        for i in range(n_markets):
            row = i * n_markets
            for j in range(i + 1):
                cov[row + j] = 0.0
            for k in range(nk):
                di = D[k, i]
                for j in range(i + 1):
                    cov[row + j] += di * D[k, j]
            for j in range(i + 1):
                cov[row + j] /= lookback - 1
        for i in range(n_markets):
            for j in range(i):
                cov[j * n_markets + i] = cov[i * n_markets + j]

        if invert(n_markets, cov, inv, det, rwork, iwork):
            output[icase] = 0.0
            continue

        for m in range(n_markets):
            cur[m] = R[m, icase] - work1[m]
        s = 0.0
        for i in range(n_markets):
            diff_i = cur[i]
            for j in range(i + 1):
                value = diff_i * cur[j] * inv[i * n_markets + j]
                if i == j:
                    s += value
                else:
                    s += 2.0 * value

        k = lookback - 1 - n_markets
        s *= (lookback - 1.0) * float(k)
        s /= n_markets * (lookback - 2.0) * lookback
        s = F_CDF(n_markets, k, s)
        if s > 0.99999:
            s = 0.99999
        if s < 0.5:
            s = 0.5
        output[icase] = math.log(s / (1.0 - s))

    if n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        for icase in range(front_bad + 1, n):
            output[icase] = alpha * output[icase] + (1.0 - alpha) * output[icase - 1]
    return front_bad


# ----------------------------------------------------------------------------
#  ABS RATIO, ABS SHIFT, COHERENCE, DELTA COHERENCE
# ----------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def _eigenvalues(lookback, is_coh, close):
    """E[icase] = eigenvalues (descending) of the covariance (is_coh False) or
    correlation (is_coh True) matrix of the window ending at icase.
    Rows before lookback-1 are unused.  ABS RATIO and ABS SHIFT share these,
    as do COHERENCE and DELTA COHERENCE."""
    n_markets = close.shape[0]
    n = close.shape[1]
    front_bad = lookback - 1
    R = _log_returns(close)
    nk = lookback - 1
    work1 = np.empty(n_markets)
    D = np.empty((nk, n_markets))          # D[k, m] = diff for window bar icase-k
    cov = np.empty(n_markets * n_markets)
    vect = np.empty(n_markets * n_markets)
    workv = np.empty(n_markets * n_markets + n_markets)
    E = np.zeros((n, n_markets))

    for icase in range(front_bad, n):
        for m in range(n_markets):
            work1[m] = (math.log(close[m, icase] / close[m, icase - lookback + 1]) /
                        (lookback - 1))
        for k in range(nk):
            for m in range(n_markets):
                D[k, m] = R[m, icase - k] - work1[m]

        for i in range(n_markets):
            row = i * n_markets
            for j in range(i):
                cov[row + j] = 0.0
            cov[row + i] = 1.e-60
            for k in range(nk):
                di = D[k, i]
                for j in range(i + 1):
                    cov[row + j] += di * D[k, j]
            for j in range(i + 1):
                cov[row + j] /= lookback - 1

        if is_coh:
            for i in range(1, n_markets):
                for j in range(i):
                    cov[i * n_markets + j] /= math.sqrt(cov[i * n_markets + i] *
                                                        cov[j * n_markets + j])
            for i in range(n_markets):
                cov[i * n_markets + i] = 1.0

        evec_rs(cov, n_markets, 0, vect, E[icase], workv)
    return E


@njit(cache=True, error_model="numpy")
def _eigen_family(var_num, lookback, param2, param3, param4, E, output):
    n = E.shape[0]
    n_markets = E.shape[1]
    front_bad = lookback - 1
    is_coh = var_num == VAR_COHERENCE or var_num == VAR_DELTA_COHERENCE

    for icase in range(front_bad):
        output[icase] = 0.0

    alpha = 2.0 / (lookback / 2.0 + 1.0)
    smoothed_numer = 0.0
    smoothed_denom = 0.0
    for icase in range(front_bad, n):
        evals = E[icase]
        if not is_coh:
            k = int(param2 * n_markets + 0.5)
            if k < 1:
                k = 1
            value = 0.0
            for i in range(k):
                value += evals[i]
            s = value
            for i in range(k, n_markets):
                s += evals[i]
            if icase == front_bad:
                smoothed_numer = value
                smoothed_denom = s
            else:
                smoothed_numer = alpha * value + (1.0 - alpha) * smoothed_numer
                smoothed_denom = alpha * s + (1.0 - alpha) * smoothed_denom
            output[icase] = 100.0 * smoothed_numer / (smoothed_denom + 1.e-30)
        else:
            factor = 0.5 * (n_markets - 1)
            value = 0.0
            s = 0.0
            for i in range(n_markets):
                s += evals[i]
                value += (factor - i) * evals[i] / factor
            output[icase] = 200.0 * (value / s - 0.5)

    if var_num == VAR_ABS_SHIFT:
        long_lookback = int(param3 + 0.5)
        short_lookback = int(param4 + 0.5)
        if long_lookback < short_lookback + 1:
            long_lookback = short_lookback + 1
        icase = n - 1
        while icase >= front_bad + long_lookback - 1:
            short_sum = 0.0
            sumsq = 0.0
            k = 0
            while k < short_lookback:
                value = output[icase - k]
                short_sum += value
                sumsq += value * value
                k += 1
            long_sum = short_sum
            while k < long_lookback:
                value = output[icase - k]
                long_sum += value
                sumsq += value * value
                k += 1
            short_sum /= short_lookback
            long_sum /= long_lookback
            sumsq /= long_lookback
            variance = sumsq - long_sum * long_sum
            if variance <= 0.0:
                output[icase] = 0.0
            else:
                output[icase] = (short_sum - long_sum) / math.sqrt(variance)
            icase -= 1
        front_bad += long_lookback - 1
        while icase >= 0:
            output[icase] = 0.0
            icase -= 1

    elif var_num == VAR_DELTA_COHERENCE:
        long_lookback = int(param2 + 0.5)
        icase = n - 1
        while icase >= front_bad + long_lookback:
            output[icase] -= output[icase - long_lookback]
            icase -= 1
        front_bad += long_lookback
        while icase >= 0:
            output[icase] = 0.0
            icase -= 1

    return front_bad


# ----------------------------------------------------------------------------
#  JANUS
# ----------------------------------------------------------------------------

_JANUS_GETTERS = {
    VAR_JANUS_INDEX_MARKET: J.get_market_index,
    VAR_JANUS_INDEX_DOM: J.get_dom_index,
    VAR_JANUS_RS_LEADER_EQUITY: J.get_rs_leader_equity,
    VAR_JANUS_RS_LAGGARD_EQUITY: J.get_rs_laggard_equity,
    VAR_JANUS_RS_LEADER_ADVANTAGE: J.get_rs_leader_advantage,
    VAR_JANUS_RS_LAGGARD_ADVANTAGE: J.get_rs_laggard_advantage,
    VAR_JANUS_RS_PS: J.get_rs_ps,
    VAR_JANUS_RM_LEADER_EQUITY: J.get_rm_leader_equity,
    VAR_JANUS_RM_LAGGARD_EQUITY: J.get_rm_laggard_equity,
    VAR_JANUS_RM_LEADER_ADVANTAGE: J.get_rm_leader_advantage,
    VAR_JANUS_RM_LAGGARD_ADVANTAGE: J.get_rm_laggard_advantage,
    VAR_JANUS_RM_PS: J.get_rm_ps,
    VAR_JANUS_OOS_AVG: J.get_oos_avg,
    VAR_JANUS_CMA_OOS: J.get_CMA_OOS,
    VAR_JANUS_LEADER_CMA_OOS: J.get_leader_CMA_OOS,
}

_JANUS_GETTERS_K = {
    VAR_JANUS_RAW_RS: J.get_rs,
    VAR_JANUS_FRACTILE_RS: J.get_rs_fractile,
    VAR_JANUS_DOM: J.get_dom,
    VAR_JANUS_DOE: J.get_doe,
    VAR_JANUS_RAW_RM: J.get_rm,
    VAR_JANUS_FRACTILE_RM: J.get_rm_fractile,
}


@njit(cache=True, error_model="numpy")
def _delta(output, n, front_bad, k):
    icase = n - 1
    while icase >= front_bad + k:
        output[icase] -= output[icase - k]
        icase -= 1
    while icase >= 0:
        output[icase] = 0.0
        icase -= 1


@njit(cache=True, error_model="numpy")
def _smooth(output, n, front_bad, n_to_smooth):
    if n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        for icase in range(front_bad + 1, n):
            output[icase] = alpha * output[icase] + (1.0 - alpha) * output[icase - 1]


def _janus_var(var_num, p1, p2, p3, close, output, cache):
    n = close.shape[1]
    lookback = int(p1 + 0.5)
    front_bad = lookback

    key = ("JANUS", lookback)
    j = cache.get(key)
    if j is None:
        j = J.compute_janus(close, lookback)
        cache[key] = j

    if var_num in _JANUS_GETTERS:
        _JANUS_GETTERS[var_num](j, output)
    elif var_num in _JANUS_GETTERS_K:
        _JANUS_GETTERS_K[var_num](j, output, int(p2 + 0.5))
    elif var_num in (VAR_JANUS_DELTA_FRACTILE_RS, VAR_JANUS_DELTA_FRACTILE_RM):
        getter = J.get_rs_fractile if var_num == VAR_JANUS_DELTA_FRACTILE_RS else J.get_rm_fractile
        getter(j, output, int(p2 + 0.5))
        k = int(p3 + 0.5)
        _delta(output, n, front_bad, k)
        front_bad += k
    elif var_num in (VAR_JANUS_RSS, VAR_JANUS_DELTA_RSS):
        (J.get_rss if var_num == VAR_JANUS_RSS else J.get_rss_change)(j, output)
        _smooth(output, n, front_bad, int(p2 + 0.5))

    output[:front_bad] = 0.0
    return front_bad


# ----------------------------------------------------------------------------
#  Dispatcher
# ----------------------------------------------------------------------------

class VarResult:
    __slots__ = ("values", "n_done", "first_date", "last_date", "ret_val")

    def __init__(self, values, n_done, first_date, last_date, ret_val=0):
        self.values = values
        self.n_done = n_done
        self.first_date = first_date
        self.last_date = last_date
        self.ret_val = ret_val


def comp_var(var_num, p1, p2, p3, p4, high, low, close, cache=None):
    """Compute one variable.  high/low/close: (n_markets, n_cases) arrays.

    cache: optional dict reused across calls with the SAME prices, so that
    variables sharing work (TREND/CMMA of every market for one lookback and
    ATR length, covariance eigenvalues for one lookback, all JANUS arrays for
    one lookback) compute it once.  Cached or not, the values are identical.
    Returns VarResult(values, n_done, first_date, last_date) like the C++.
    """
    if cache is None:
        cache = {}
    high = np.ascontiguousarray(high, dtype=np.float64)
    low = np.ascontiguousarray(low, dtype=np.float64)
    close = np.ascontiguousarray(close, dtype=np.float64)
    n = close.shape[1]
    output = np.zeros(n)

    if var_num in TREND_VARS or var_num in CMMA_VARS:
        front_bad = _cross_section(var_num, int(p1 + 0.5), int(p2 + 0.5),
                                   high, low, close, output, cache)
    elif var_num == VAR_MAHAL:
        front_bad = _mahal(int(p1 + 0.5), int(p2 + 0.5), close, output)
    elif var_num in EIGEN_VARS:
        lookback = int(p1 + 0.5)
        is_coh = var_num in (VAR_COHERENCE, VAR_DELTA_COHERENCE)
        key = ("EIGEN", lookback, is_coh)
        E = cache.get(key)
        if E is None:
            E = _eigenvalues(lookback, is_coh, close)
            cache[key] = E
        front_bad = _eigen_family(var_num, lookback, p2, p3, p4, E, output)
    elif var_num in JANUS_VARS:
        front_bad = _janus_var(var_num, p1, p2, p3, close, output, cache)
    else:
        raise ValueError(f"Unknown variable code {var_num}")

    return VarResult(output, n - front_bad, front_bad, n - 1)
