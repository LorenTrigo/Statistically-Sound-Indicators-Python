"""The three computations of ROC.CPP, ported exactly: the ROC table
(print_ROC), the optimal thresholds (opt_thresh) and the Monte Carlo
permutation test (opt_MCPT).

Each sum keeps the C++ order.  qsortds is Masters' unstable quicksort, so the
order of tied signals (and therefore every running sum) follows the C++.
"""

import numpy as np
from numba import njit

from pysingle._numerics import qsortds
from ._rand import unifrand_fast

# The bins at the top of ROC.CPP (the `#if 1` branch) and the finer `#else` set
BINS = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
FINE_BINS = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.2, 0.3,
                      0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96,
                      0.97, 0.98, 0.99])


@njit(cache=True, error_model="numpy")
def roc_table(signal_vals, returns, bins, out):
    """print_ROC without the printing.  For each bin, out[ibin] gets
    (shown, k, threshold, win_above, lose_above, win_below, lose_below);
    shown is 0 for the bins the C++ skips."""
    n = signal_vals.shape[0]
    nbins = bins.shape[0]
    work_signal = signal_vals.copy()
    work_return = returns.copy()
    if n > 0:
        qsortds(0, n - 1, work_signal, work_return)

    for ibin in range(nbins):
        out[ibin, 0] = 0.0
        k = int(bins[ibin] * (n + 1)) - 1
        if k < 0:
            k = 0
        while k > 0 and work_signal[k - 1] == work_signal[k]:
            k -= 1
        # The C++ tests nbins-1 here, not n-1; kept because it changes the table
        if k == 0 or k == nbins - 1:
            continue
        win_above = 0.0
        win_below = 0.0
        lose_above = 0.0
        lose_below = 0.0
        for i in range(k):
            if work_return[i] > 0.0:
                lose_below += work_return[i]
            else:
                win_below -= work_return[i]
        for i in range(k, n):
            if work_return[i] > 0.0:
                win_above += work_return[i]
            else:
                lose_above -= work_return[i]
        out[ibin, 0] = 1.0
        out[ibin, 1] = k
        out[ibin, 2] = work_signal[k]
        out[ibin, 3] = win_above
        out[ibin, 4] = lose_above
        out[ibin, 5] = win_below
        out[ibin, 6] = lose_below


@njit(cache=True, error_model="numpy")
def opt_thresh(n, min_kept, flip_sign, signal_vals, returns, work_signal, work_return):
    """Returns (pf_all, high_thresh, pf_high, low_thresh, pf_low)."""
    if min_kept < 1:
        min_kept = 1

    for i in range(n):
        work_signal[i] = -signal_vals[i] if flip_sign else signal_vals[i]
        work_return[i] = returns[i]

    qsortds(0, n - 1, work_signal, work_return)

    win_above = 0.0
    win_below = 0.0
    lose_above = 0.0
    lose_below = 0.0
    for i in range(n):
        if work_return[i] > 0.0:
            win_above += work_return[i]
        else:
            lose_above -= work_return[i]

    pf_all = win_above / (lose_above + 1.e-30)
    best_high_pf = pf_all
    best_high_index = 0

    best_low_pf = -1.0
    best_low_index = n - 1

    for i in range(n - 1):
        if work_return[i] > 0.0:
            win_above -= work_return[i]
        else:
            lose_above += work_return[i]

        if work_return[i] > 0.0:
            lose_below += work_return[i]
        else:
            win_below -= work_return[i]

        if work_signal[i + 1] == work_signal[i]:
            continue

        if n - i - 1 >= min_kept:
            if win_above / (lose_above + 1.e-30) > best_high_pf:
                best_high_pf = win_above / (lose_above + 1.e-30)
                best_high_index = i + 1

        if i + 1 >= min_kept:
            if win_below / (lose_below + 1.e-30) > best_low_pf:
                best_low_pf = win_below / (lose_below + 1.e-30)
                best_low_index = i + 1

    return (pf_all, work_signal[best_high_index], best_high_pf,
            work_signal[best_low_index], best_low_pf)


@njit(cache=True, error_model="numpy")
def opt_mcpt(n, min_kept, flip_sign, nreps, signal_vals, returns, rand_state):
    """opt_MCPT.  Returns (pf_all, high_thresh, pf_high, low_thresh, pf_low,
    pval_long, pval_short, pval_best); rand_state is advanced."""
    work_signal = np.empty(n)
    work_return = np.empty(n)
    work_permute = returns[:n].copy()

    pf_all = high_thresh = pf_high = low_thresh = pf_low = 0.0
    original_best_pf = 0.0
    long_count = short_count = best_count = 0

    for irep in range(nreps):
        if irep:
            i = n
            while i > 1:
                j = int(unifrand_fast(rand_state) * i)
                if j >= i:
                    j = i - 1
                i -= 1
                dtemp = work_permute[i]
                work_permute[i] = work_permute[j]
                work_permute[j] = dtemp

        pf_all, long_thresh, pf_long, short_thresh, pf_short = opt_thresh(
            n, min_kept, flip_sign, signal_vals, work_permute, work_signal, work_return)

        best_pf = pf_long if pf_long > pf_short else pf_short

        if irep == 0:
            high_thresh = long_thresh
            pf_high = pf_long
            low_thresh = short_thresh
            pf_low = pf_short
            original_best_pf = best_pf
            long_count = short_count = best_count = 1
        else:
            if pf_long >= pf_high:
                long_count += 1
            if pf_short >= pf_low:
                short_count += 1
            if best_pf >= original_best_pf:
                best_count += 1

    return (pf_all, high_thresh, pf_high, low_thresh, pf_low,
            long_count / nreps, short_count / nreps, best_count / nreps)
