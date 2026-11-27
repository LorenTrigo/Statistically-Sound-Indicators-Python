"""Gary Anderson's JANUS indicator family, ported from JANUS.CPP.

compute_janus() runs, in the C++ order, everything comp_var() runs for any
JANUS variable:  prepare, compute_rs(0), compute_rs(1), compute_rss,
compute_dom_doe, compute_rm(0), compute_rm(1), compute_rs_ps, compute_rm_ps,
compute_CMA.  It returns a Janus object holding every intermediate array, and
the get_* functions extract one output series from it, like the C++ getters.

The results depend only on the prices and the lookback, so api.compute() runs
compute_janus once per lookback and reuses it for every JANUS variable.

Arrays the C++ leaves uninitialized (e.g. CMA_OOS on bars that are not in an
up trend) are zero here; MSVC's fresh heap memory is zero too, which is what
the reference output shows.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from pysingle._numerics import qsortd, qsortdsi

SPREAD_TAIL = 0.1
MIN_CMA = 20
MAX_CMA = 60

Janus = namedtuple("Janus", [
    "lookback", "nbars", "n_markets",
    "mkt_index_returns", "dom_index_returns", "rs", "rs_fractile", "rss", "rss_change",
    "dom", "doe", "dom_index", "doe_index", "rm", "rm_fractile",
    "rs_leader", "rs_laggard", "oos_avg", "rm_leader", "rm_laggard",
    "CMA_OOS", "CMA_leader_OOS"])


@njit(cache=True, error_model="numpy")
def _median_sorted(sorted_, n):
    if n % 2:
        return sorted_[n // 2]
    return 0.5 * (sorted_[n // 2 - 1] + sorted_[n // 2])


@njit(cache=True, error_model="numpy")
def _compute_rs(lag, lookback, n_returns, n_markets, returns, mkt_index_returns,
                index, sorted_, iwork, rs_out, rs_fractile, store_fractile):
    for ibar in range(lookback - 1, n_returns):
        for i in range(lookback):
            index[i] = mkt_index_returns[ibar - i]
        for i in range(lag, lookback):
            sorted_[i - lag] = index[i]
        qsortd(0, lookback - lag - 1, sorted_)
        median = _median_sorted(sorted_, lookback - lag)

        index_offensive = 1.e-30
        index_defensive = -1.e-30
        for i in range(lag, lookback):
            if index[i] >= median:
                index_offensive += index[i] - median
            else:
                index_defensive += index[i] - median

        for imarket in range(n_markets):
            rbase = imarket * n_returns
            market_offensive = 0.0
            market_defensive = 0.0
            for i in range(lag, lookback):
                if index[i] >= median:
                    market_offensive += returns[rbase + ibar - i] - median
                else:
                    market_defensive += returns[rbase + ibar - i] - median
            this_rs = 70.710678 * (market_offensive / index_offensive -
                                   market_defensive / index_defensive)
            if this_rs > 200.0:
                this_rs = 200.0
            if this_rs < -200.0:
                this_rs = -200.0
            rs_out[ibar * n_markets + imarket] = this_rs
            sorted_[imarket] = this_rs
            iwork[imarket] = imarket

        qsortdsi(0, n_markets - 1, sorted_, iwork)
        if store_fractile:
            for imarket in range(n_markets):
                rs_fractile[ibar * n_markets + iwork[imarket]] = imarket / (n_markets - 1.0)


@njit(cache=True, error_model="numpy")
def _compute_rm(lag, lookback, n_returns, n_markets, returns, dom, dom_index_returns,
                index, sorted_, iwork, rm_out, rm_fractile, store_fractile):
    for ibar in range(n_returns):
        if ibar < lookback:
            for imarket in range(n_markets):
                sorted_[imarket] = returns[imarket * n_returns + ibar]
        else:
            for imarket in range(n_markets):
                sorted_[imarket] = (dom[ibar * n_markets + imarket] -
                                    dom[(ibar - 1) * n_markets + imarket])
        qsortd(0, n_markets - 1, sorted_)
        dom_index_returns[ibar] = _median_sorted(sorted_, n_markets)

    for ibar in range(lookback - 1, n_returns):
        for i in range(lookback):
            index[i] = dom_index_returns[ibar - i]
        for i in range(lag, lookback):
            sorted_[i - lag] = index[i]
        qsortd(0, lookback - lag - 1, sorted_)
        median = _median_sorted(sorted_, lookback - lag)

        index_offensive = 1.e-30
        index_defensive = -1.e-30
        for i in range(lag, lookback):
            if index[i] >= median:
                index_offensive += index[i] - median
            else:
                index_defensive += index[i] - median

        for imarket in range(n_markets):
            market_offensive = 0.0
            market_defensive = 0.0
            for i in range(lag, lookback):
                if ibar - i < lookback:
                    ret = returns[imarket * n_returns + ibar - i]
                else:
                    ret = (dom[(ibar - i) * n_markets + imarket] -
                           dom[(ibar - i - 1) * n_markets + imarket])
                if index[i] >= median:
                    market_offensive += ret - median
                else:
                    market_defensive += ret - median
            this_rs = 70.710678 * (market_offensive / index_offensive -
                                   market_defensive / index_defensive)
            if this_rs > 300.0:
                this_rs = 300.0
            if this_rs < -300.0:
                this_rs = -300.0
            rm_out[ibar * n_markets + imarket] = this_rs
            sorted_[imarket] = this_rs
            iwork[imarket] = imarket

        qsortdsi(0, n_markets - 1, sorted_, iwork)
        if store_fractile:
            for imarket in range(n_markets):
                rm_fractile[ibar * n_markets + iwork[imarket]] = imarket / (n_markets - 1.0)


@njit(cache=True, error_model="numpy")
def _tail_k(n_markets):
    k = int(SPREAD_TAIL * (n_markets + 1)) - 1
    if k < 0:
        k = 0
    return k


@njit(cache=True, error_model="numpy")
def _ps(lookback, n_returns, n_markets, lookahead, returns, lagged, sorted_, iwork,
        leader, laggard):
    """compute_rs_ps / compute_rm_ps without the oos_avg part."""
    for ibar in range(lookback - 1, n_returns):
        for imarket in range(n_markets):
            sorted_[imarket] = lagged[ibar * n_markets + imarket]
            iwork[imarket] = imarket
        qsortdsi(0, n_markets - 1, sorted_, iwork)
        k = _tail_k(n_markets)
        n = k + 1
        leader[ibar] = 0.0
        laggard[ibar] = 0.0
        while k >= 0:
            isub = iwork[k]
            for i in range(lookahead):
                laggard[ibar] += returns[isub * n_returns + ibar - i]
            isub = iwork[n_markets - 1 - k]
            for i in range(lookahead):
                leader[ibar] += returns[isub * n_returns + ibar - i]
            k -= 1
        leader[ibar] /= n * lookahead
        laggard[ibar] /= n * lookahead


@njit(cache=True, error_model="numpy")
def _janus_kernel(close, lookback):
    """close: (n_markets, nbars) C-contiguous.  Returns the tuple of arrays."""
    n_markets = close.shape[0]
    nbars = close.shape[1]
    n_returns = nbars - 1

    k = lookback if lookback > n_markets else n_markets
    index = np.zeros(lookback)
    sorted_ = np.zeros(k)
    iwork = np.zeros(n_markets, dtype=np.int64)
    returns = np.zeros(n_returns * n_markets)
    mkt_index_returns = np.zeros(n_returns)
    dom_index_returns = np.zeros(n_returns)
    ncma = MAX_CMA - MIN_CMA + 1
    CMA_alpha = np.zeros(ncma)
    CMA_smoothed = np.zeros(ncma)
    CMA_equity = np.zeros(ncma)
    rs = np.zeros(n_returns * n_markets)
    rs_fractile = np.zeros(n_returns * n_markets)
    rs_lagged = np.zeros(n_returns * n_markets)
    rs_leader = np.zeros(n_returns)
    rs_laggard = np.zeros(n_returns)
    oos_avg = np.zeros(n_returns)
    rm_leader = np.zeros(n_returns)
    rm_laggard = np.zeros(n_returns)
    rss = np.zeros(n_returns)
    rss_change = np.zeros(n_returns)
    dom = np.zeros(n_returns * n_markets)
    doe = np.zeros(n_returns * n_markets)
    dom_index = np.zeros(n_returns)
    doe_index = np.zeros(n_returns)
    dom_sum = np.zeros(n_markets)
    doe_sum = np.zeros(n_markets)
    rm = np.zeros(n_returns * n_markets)
    rm_fractile = np.zeros(n_returns * n_markets)
    rm_lagged = np.zeros(n_returns * n_markets)
    CMA_OOS = np.zeros(n_returns)
    CMA_leader_OOS = np.zeros(n_returns)

    # prepare()
    r = 0
    for imarket in range(n_markets):
        for ibar in range(1, nbars):
            returns[r] = np.log(close[imarket, ibar] / close[imarket, ibar - 1])
            r += 1
    for ibar in range(n_returns):
        for imarket in range(n_markets):
            sorted_[imarket] = returns[imarket * n_returns + ibar]
        qsortd(0, n_markets - 1, sorted_)
        mkt_index_returns[ibar] = _median_sorted(sorted_, n_markets)

    # compute_rs(0), compute_rs(1)
    _compute_rs(0, lookback, n_returns, n_markets, returns, mkt_index_returns,
                index, sorted_, iwork, rs, rs_fractile, True)
    _compute_rs(1, lookback, n_returns, n_markets, returns, mkt_index_returns,
                index, sorted_, iwork, rs_lagged, rs_fractile, False)
    rs_lookahead = 1

    # compute_rss()
    for ibar in range(lookback - 1, n_returns):
        for imarket in range(n_markets):
            sorted_[imarket] = rs[ibar * n_markets + imarket]
        qsortd(0, n_markets - 1, sorted_)
        kk = _tail_k(n_markets)
        width = 0.0
        n = kk + 1
        while kk >= 0:
            width += sorted_[n_markets - 1 - kk] - sorted_[kk]
            kk -= 1
        width /= n
        rss[ibar] = width
        if ibar == lookback - 1:
            rss_change[ibar] = 0.0
        else:
            rss_change[ibar] = rss[ibar] - rss[ibar - 1]

    # compute_dom_doe()
    dom_index_sum = 0.0
    doe_index_sum = 0.0
    for ibar in range(lookback - 1, n_returns):
        if rss_change[ibar] > 0.0:
            dom_index_sum += mkt_index_returns[ibar]
            for imarket in range(n_markets):
                dom_sum[imarket] += returns[imarket * n_returns + ibar]
                dom[ibar * n_markets + imarket] = dom_sum[imarket]
                doe[ibar * n_markets + imarket] = doe_sum[imarket]
        elif rss_change[ibar] < 0.0:
            doe_index_sum += mkt_index_returns[ibar]
            for imarket in range(n_markets):
                doe_sum[imarket] += returns[imarket * n_returns + ibar]
                dom[ibar * n_markets + imarket] = dom_sum[imarket]
                doe[ibar * n_markets + imarket] = doe_sum[imarket]
        else:
            for imarket in range(n_markets):
                dom[ibar * n_markets + imarket] = dom_sum[imarket]
                doe[ibar * n_markets + imarket] = doe_sum[imarket]
        dom_index[ibar] = dom_index_sum
        doe_index[ibar] = doe_index_sum

    # compute_rm(0), compute_rm(1)
    _compute_rm(0, lookback, n_returns, n_markets, returns, dom, dom_index_returns,
                index, sorted_, iwork, rm, rm_fractile, True)
    _compute_rm(1, lookback, n_returns, n_markets, returns, dom, dom_index_returns,
                index, sorted_, iwork, rm_lagged, rm_fractile, False)
    rm_lookahead = 1

    # compute_rs_ps() (with oos_avg) and compute_rm_ps()
    _ps(lookback, n_returns, n_markets, rs_lookahead, returns, rs_lagged, sorted_, iwork,
        rs_leader, rs_laggard)
    for ibar in range(lookback - 1, n_returns):
        oos_avg[ibar] = 0.0
        for i in range(n_markets):
            oos_avg[ibar] += returns[i * n_returns + ibar]
        oos_avg[ibar] /= n_markets
    _ps(lookback, n_returns, n_markets, rm_lookahead, returns, rm_lagged, sorted_, iwork,
        rm_leader, rm_laggard)

    # compute_CMA()
    for i in range(MIN_CMA, MAX_CMA + 1):
        CMA_alpha[i - MIN_CMA] = 2.0 / (i + 1.0)
        CMA_smoothed[i - MIN_CMA] = 0.0
        CMA_equity[i - MIN_CMA] = 0.0
    ibest = MIN_CMA
    for ibar in range(lookback + 2, n_returns):
        best_equity = -1.e60
        for i in range(MIN_CMA, MAX_CMA + 1):
            j = i - MIN_CMA
            if dom_index[ibar - 2] > CMA_smoothed[j]:
                CMA_equity[j] += oos_avg[ibar - 1]
            if CMA_equity[j] > best_equity:
                best_equity = CMA_equity[j]
                ibest = i
            CMA_smoothed[j] = (CMA_alpha[j] * dom_index[ibar - 2] +
                               (1.0 - CMA_alpha[j]) * CMA_smoothed[j])
        if dom_index[ibar - 1] > CMA_smoothed[ibest - MIN_CMA]:
            CMA_OOS[ibar] = oos_avg[ibar]
            for imarket in range(n_markets):
                sorted_[imarket] = rm[(ibar - 1) * n_markets + imarket]
                iwork[imarket] = imarket
            qsortdsi(0, n_markets - 1, sorted_, iwork)
            kk = _tail_k(n_markets)
            n = kk + 1
            CMA_leader_OOS[ibar] = 0.0
            while kk >= 0:
                isub = iwork[n_markets - 1 - kk]
                CMA_leader_OOS[ibar] += returns[isub * n_returns + ibar]
                kk -= 1
            CMA_leader_OOS[ibar] /= n

    return (mkt_index_returns, dom_index_returns, rs, rs_fractile, rss, rss_change,
            dom, doe, dom_index, doe_index, rm, rm_fractile,
            rs_leader, rs_laggard, oos_avg, rm_leader, rm_laggard, CMA_OOS, CMA_leader_OOS)


def compute_janus(close, lookback):
    """close: (n_markets, nbars) array of date-aligned closes."""
    close = np.ascontiguousarray(close, dtype=np.float64)
    arrays = _janus_kernel(close, int(lookback))
    return Janus(int(lookback), close.shape[1], close.shape[0], *arrays)


# ----------------------------------------------------------------------------
#  Getters.  Element i-1 of a return-indexed array goes to bar i (we differenced).
#  ord_num 1 is the first market of the list; 0 means the index (DOM/DOE only).
# ----------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def _cumulate(dest, lookback, nbars, a, b, mode):
    """mode 0: sum a;  1: sum (a - b)."""
    s = 0.0
    for i in range(lookback, nbars):
        if mode == 0:
            s += a[i - 1]
        else:
            s += a[i - 1] - b[i - 1]
        dest[i] = s


@njit(cache=True, error_model="numpy")
def _copy_market(dest, lookback, nbars, n_markets, a, ord_num):
    for i in range(lookback, nbars):
        dest[i] = a[(i - 1) * n_markets + ord_num - 1]


@njit(cache=True, error_model="numpy")
def _copy_series(dest, lookback, nbars, a):
    for i in range(lookback, nbars):
        dest[i] = a[i - 1]


def _sum(j, dest, a, b=None):
    if b is None:
        _cumulate(dest, j.lookback, j.nbars, a, a, 0)
    else:
        _cumulate(dest, j.lookback, j.nbars, a, b, 1)


def _market(j, dest, a, ord_num):
    _copy_market(dest, j.lookback, j.nbars, j.n_markets, a, ord_num)


def get_market_index(j, dest):          _sum(j, dest, j.mkt_index_returns)
def get_dom_index(j, dest):             _sum(j, dest, j.dom_index_returns)
def get_rs(j, dest, k):                 _market(j, dest, j.rs, k)
def get_rs_fractile(j, dest, k):        _market(j, dest, j.rs_fractile, k)
def get_rss(j, dest):                   _copy_series(dest, j.lookback, j.nbars, j.rss)
def get_rss_change(j, dest):            _copy_series(dest, j.lookback, j.nbars, j.rss_change)
def get_rm(j, dest, k):                 _market(j, dest, j.rm, k)
def get_rm_fractile(j, dest, k):        _market(j, dest, j.rm_fractile, k)
def get_oos_avg(j, dest):               _sum(j, dest, j.oos_avg)
def get_rs_leader_equity(j, dest):      _sum(j, dest, j.rs_leader)
def get_rs_laggard_equity(j, dest):     _sum(j, dest, j.rs_laggard)
def get_rs_ps(j, dest):                 _sum(j, dest, j.rs_leader, j.rs_laggard)
def get_rs_leader_advantage(j, dest):   _sum(j, dest, j.rs_leader, j.oos_avg)
def get_rs_laggard_advantage(j, dest):  _sum(j, dest, j.rs_laggard, j.oos_avg)
def get_rm_leader_equity(j, dest):      _sum(j, dest, j.rm_leader)
def get_rm_laggard_equity(j, dest):     _sum(j, dest, j.rm_laggard)
def get_rm_ps(j, dest):                 _sum(j, dest, j.rm_leader, j.rm_laggard)
def get_rm_leader_advantage(j, dest):   _sum(j, dest, j.rm_leader, j.oos_avg)
def get_rm_laggard_advantage(j, dest):  _sum(j, dest, j.rm_laggard, j.oos_avg)
def get_CMA_OOS(j, dest):               _sum(j, dest, j.CMA_OOS)
def get_leader_CMA_OOS(j, dest):        _sum(j, dest, j.CMA_leader_OOS)


def get_dom(j, dest, k):
    if k == 0:
        _copy_series(dest, j.lookback, j.nbars, j.dom_index)
    else:
        _market(j, dest, j.dom, k)


def get_doe(j, dest, k):
    if k == 0:
        _copy_series(dest, j.lookback, j.nbars, j.doe_index)
    else:
        _market(j, dest, j.doe, k)
