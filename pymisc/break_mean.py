"""BREAK_MEAN.CPP: stationarity test for a break in the mean, ported exactly.

The test asks whether the most recent part of a series has a different mean
(in the rank sense) from the earlier part.  For every boundary from min_recent
to max_recent most recent cases, the cases are split into "recent" and "older",
and a Mann-Whitney U test compares them.  The criterion is the largest |z| over
all boundaries, and Nrecent is the boundary where it occurred.

The largest of many z values is biased upward, so an optional Monte Carlo
permutation test (MCPT) gives p-values that allow for it.  There are two
versions, chosen by mult_vs_dep:

  mult_vs_dep=True   "multiple comparisons": in each permutation the rows of
                     the data are shuffled and the test is repeated for
                     `comparisons` placements of the window, allowing for the
                     user having looked at that many dates.
  mult_vs_dep=False  "serial correlation": the series is cut into corr_lag+1
                     interleaved subseries (every (lag+1)-th case), so that
                     neighbouring cases, which are correlated, are never in the
                     same test.  Each subseries is shuffled on its own, with
                     fast_unif seeded by the replication number.

compute_break_mean and compute_break_mean_corr are the C++ routines of the
same name.  break_mean is Masters' VarScreen driver without the threads (the
threads only spread the predictors over CPUs and do not change any result);
its report is the text VarScreen's audit() would write.

Deliberate differences from the C++:
  - inputs for which the C++ reads outside its arrays or leaves results
    uninitialized raise ValueError instead (see _check);
  - an ibreak the C++ would leave uninitialized (every criterion NaN) is -1.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit

from pyroc._rand import fast_unif, new_state, unifrand_fast
from pysingle._numerics import qsortdsi, u_test


@njit(cache=True, error_model="numpy", nogil=True)
def _compute_break_mean(ncases, x, min_recent, max_recent, comparisons, shuffled,
                        shuffle_index, iwork, dwork):
    """compute_break_mean() for one column x.  Returns (max_crit, ibreak)."""
    xwork = dwork[ncases:]
    if not shuffled:
        for i in range(ncases):
            xwork[i] = x[i]
    else:
        for i in range(ncases):
            xwork[i] = x[shuffle_index[i]]

    ntot = ncases - comparisons + 1
    max_crit = -1.e40
    ibreak = -1

    for irecent in range(min_recent, max_recent + 1):
        n1 = ntot - irecent
        n2 = irecent
        for icomp in range(comparisons - 1, -1, -1):
            istart1 = icomp
            istart2 = istart1 + n1
            _, crit = u_test(n1, xwork[istart1:], n2, xwork[istart2:], iwork, dwork)
            if math.fabs(crit) > max_crit:
                max_crit = math.fabs(crit)
                if not shuffled:
                    ibreak = irecent
            if not shuffled:  # Original data: only the most recent set
                break
    return max_crit, ibreak


@njit(cache=True, error_model="numpy", nogil=True)
def _compute_break_mean_corr(ncases, x, min_recent, max_recent, corr_lag, irep, iwork, dwork):
    """compute_break_mean_corr() for one column x.  Returns (max_crit, ibreak)."""
    corr_lag += 1   # Make it inclusive
    max_crit = -1.e40
    ibreak = -1
    xwork = dwork[ncases:]

    for offset in range(corr_lag):
        n = 0
        i = offset
        while i < ncases:
            xwork[n] = x[ncases - 1 - i]   # xwork[0] is the most recent case
            n += 1
            i += corr_lag

        if irep:
            iseed = irep
            _, iseed = fast_unif(iseed)   # Warm up the generator
            _, iseed = fast_unif(iseed)
            i = n
            while i > 1:
                u, iseed = fast_unif(iseed)
                j = int(u * i)
                if j >= i:
                    j = i - 1
                i -= 1
                dtemp = xwork[i]
                xwork[i] = xwork[j]
                xwork[j] = dtemp

        for nrecent in range(min_recent, max_recent + 1):
            if nrecent < offset + 1:
                continue
            n1 = (nrecent - offset - 1) // corr_lag + 1
            n2 = n - n1
            if n2 < 1:
                continue
            _, crit = u_test(n1, xwork, n2, xwork[n1:], iwork, dwork)
            if math.fabs(crit) > max_crit:
                max_crit = math.fabs(crit)
                if irep == 0:
                    ibreak = nrecent
    return max_crit, ibreak


@njit(cache=True, error_model="numpy")
def _shuffle_rows(shuffle_index, rand_state):
    """The row shuffle of break_mean() (unifrand_fast, Fisher-Yates)."""
    i = len(shuffle_index)
    while i > 1:
        j = int(unifrand_fast(rand_state) * i)
        if j >= i:
            j = i - 1
        i -= 1
        k = shuffle_index[i]
        shuffle_index[i] = shuffle_index[j]
        shuffle_index[j] = k


def _column(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("the series must be one-dimensional")
    return x


def _check(ncases, min_recent, max_recent, comparisons_corr, mult_vs_dep):
    if min_recent < 1 or max_recent < min_recent:
        raise ValueError("need 1 <= min_recent <= max_recent")
    if mult_vs_dep:
        if comparisons_corr < 1:
            raise ValueError("comparisons must be at least 1")
        if ncases - comparisons_corr + 1 - max_recent < 1:
            raise ValueError(
                f"too few cases: {ncases} cases leave no older cases for max_recent={max_recent} "
                f"with {comparisons_corr} comparisons (need cases >= max_recent + comparisons)")
    else:
        if comparisons_corr < 0:
            raise ValueError("the correlation lag must be at least 0")
        if max_recent >= ncases:
            raise ValueError("max_recent must be less than the number of cases")


def compute_break_mean(x, min_recent, max_recent, comparisons, shuffle_index=None):
    """The multiple-comparisons criterion for series x (chronological order).

    With shuffle_index None (the original data), only the most recent window
    is tested and (max |z|, nrecent at the break) is returned.  With a
    permutation of range(len(x)), x is shuffled by it, all `comparisons`
    window placements are tested, and nrecent is -1 (the C++ leaves it alone).
    """
    x = _column(x)
    n = len(x)
    _check(n, min_recent, max_recent, comparisons, True)
    shuffled = shuffle_index is not None
    idx = (np.ascontiguousarray(shuffle_index, dtype=np.int64) if shuffled
           else np.zeros(1, dtype=np.int64))
    crit, ibreak = _compute_break_mean(n, x, min_recent, max_recent, comparisons, shuffled, idx,
                                       np.empty(n, dtype=np.int64), np.empty(2 * n))
    return crit, int(ibreak)


def compute_break_mean_corr(x, min_recent, max_recent, corr_lag, irep=0):
    """The serial-correlation criterion for series x (chronological order).

    irep 0 is the original data and returns (max |z|, nrecent at the break);
    irep > 0 shuffles each subseries with fast_unif seeded by irep and returns
    nrecent -1.
    """
    x = _column(x)
    n = len(x)
    _check(n, min_recent, max_recent, corr_lag, False)
    crit, ibreak = _compute_break_mean_corr(n, x, min_recent, max_recent, corr_lag, int(irep),
                                            np.empty(n, dtype=np.int64), np.empty(2 * n))
    return crit, int(ibreak)


@dataclass
class BreakMeanResult:
    names: list          # predictor names, in the input order
    crit: np.ndarray     # Z(U): the largest |z| for each predictor
    nrecent: np.ndarray  # cases on the recent side of the break
    p_solo: np.ndarray   # MCPT p-value of each predictor alone (None without MCPT)
    p_unbiased: np.ndarray  # p-value allowing for all predictors (None without MCPT or with one)
    report: str          # the text VarScreen's audit() writes
    order: list          # predictor positions in the report's order (largest Z(U) first)

    @property
    def table(self):
        """The results as a DataFrame, in the report's order (largest Z(U) first)."""
        import pandas as pd
        df = pd.DataFrame({"Z(U)": self.crit, "Nrecent": self.nrecent}, index=self.names)
        if self.p_solo is not None:
            df["Solo pval"] = self.p_solo
        if self.p_unbiased is not None:
            df["Unbiased pval"] = self.p_unbiased
        return df.iloc[self.order]


def break_mean(data, min_recent, max_recent, comparisons_corr, mult_vs_dep=True, mcpt_reps=1,
               names=None, seed=1, threads=None):
    """Masters' break_mean(): test every column of data for a break in the mean.

    data              2-D array (cases x predictors, chronological order), a
                      DataFrame, or a 1-D series
    min_recent,
    max_recent        the range of boundaries tried, in most recent cases
    comparisons_corr  the number of multiple comparisons (mult_vs_dep=True)
                      or the maximum serial-correlation lag (mult_vs_dep=False)
    mcpt_reps         replications of the permutation test, the original
                      included; 1 or less means no test
    names             predictor names (default: DataFrame columns, or VAR1, VAR2, ...)
    seed              seed of unifrand_fast for the row shuffles; VarScreen
                      never seeds it, which is seed 1
    threads           predictors computed in parallel (default: the number of
                      CPUs); as in the C++, this changes only the speed
    """
    if hasattr(data, "columns"):
        if names is None:
            names = [str(c) for c in data.columns]
        data = data.to_numpy(dtype=np.float64)
    database = np.asarray(data, dtype=np.float64)
    if database.ndim == 1:
        database = database[:, None]
    ncases, npred = database.shape
    if names is None:
        names = [f"VAR{i + 1}" for i in range(npred)]
    names = list(names)
    if len(names) != npred:
        raise ValueError("names must have one entry per column")
    if npred < 1:   # the C++ uses an uninitialized best_crit
        raise ValueError("need at least one predictor")
    mult_vs_dep = 1 if mult_vs_dep else 0
    min_recent, max_recent, comparisons_corr = int(min_recent), int(max_recent), int(comparisons_corr)
    _check(ncases, min_recent, max_recent, comparisons_corr, mult_vs_dep)
    columns = [np.ascontiguousarray(database[:, i]) for i in range(npred)]

    lines = ["", "",
             "******************************************************************",
             "*                                                                *",
             "* Computing stationarity test for break in means                 *",
             "* %5d predictor candidates                                     *" % npred,
             "* %5d Minimum recent history cases                             *" % min_recent,
             "* %5d Maximum recent history cases                             *" % max_recent]
    if mult_vs_dep:
        lines.append("* %5d Multiple comparisons                                     *" % comparisons_corr)
    else:
        lines.append("* %5d Maximum serial correlation lag                           *" % comparisons_corr)
    if mcpt_reps > 1:
        lines.append("* %5d replications of complete Monte-Carlo Permutation Test    *" % mcpt_reps)
    else:
        lines.append("*       No Monte-Carlo Permutation Test                          *")
    lines += ["*                                                                *",
              "******************************************************************"]

    crit = np.empty(npred)
    original_crits = np.empty(npred)
    sorted_crits = np.empty(npred)
    index = np.empty(npred, dtype=np.int64)
    mcpt_solo = np.zeros(npred, dtype=np.int64)
    mcpt_bestof = np.zeros(npred, dtype=np.int64)
    breaks = np.full(npred, -1, dtype=np.int64)
    shuffle_index = np.arange(ncases, dtype=np.int64)
    rand_state = new_state(seed)

    if mcpt_reps < 1:
        mcpt_reps = 1
    threads = max(1, min(npred, threads or os.cpu_count() or 1))
    # One pair of work vectors per predictor, so the predictors can run in parallel
    iwork = [np.empty(ncases, dtype=np.int64) for _ in range(npred)]
    dwork = [np.empty(2 * ncases) for _ in range(npred)]

    def one(ivar, irep):
        if mult_vs_dep:
            return _compute_break_mean(ncases, columns[ivar], min_recent, max_recent,
                                       comparisons_corr, irep > 0, shuffle_index,
                                       iwork[ivar], dwork[ivar])
        return _compute_break_mean_corr(ncases, columns[ivar], min_recent, max_recent,
                                        comparisons_corr, irep, iwork[ivar], dwork[ivar])

    pool = ThreadPoolExecutor(threads) if threads > 1 else None
    try:
        for irep in range(mcpt_reps):
            if irep and mult_vs_dep:
                _shuffle_rows(shuffle_index, rand_state)

            if pool is None:
                results = [one(ivar, irep) for ivar in range(npred)]
            else:
                results = list(pool.map(one, range(npred), [irep] * npred))
            for ivar, (c, ib) in enumerate(results):
                crit[ivar] = c
                if irep == 0:
                    breaks[ivar] = ib

            best_crit = 0.0
            for ivar in range(npred):
                if ivar == 0 or crit[ivar] > best_crit:
                    best_crit = crit[ivar]
                if irep == 0:
                    sorted_crits[ivar] = original_crits[ivar] = crit[ivar]
                    index[ivar] = ivar
                    mcpt_bestof[ivar] = mcpt_solo[ivar] = 1
                elif crit[ivar] >= original_crits[ivar]:
                    mcpt_solo[ivar] += 1

            if irep == 0:
                qsortdsi(0, npred - 1, sorted_crits, index)
            else:
                for ivar in range(npred):
                    if best_crit >= original_crits[ivar]:
                        mcpt_bestof[ivar] += 1
    finally:
        if pool is not None:
            pool.shutdown()

    lines += ["", "", "------------------------------> Mean break test <------------------------------",
              "",
              "Z(U) refers to the maximum break across the user's specified range.",
              "Nrecent is the number of most recent cases this side of the break."]
    if mcpt_reps > 1:
        lines.append("Solo pval takes into account all tries across the specified range.")
        if npred > 1:
            lines.append("Unbiased pval takes into account all variables tested.")
    lines.append("")
    head = "       Variable        Z(U)      Nrecent"
    if mcpt_reps > 1:
        head += "      Solo pval"
        if npred > 1:
            head += "  Unbiased pval"
    lines += [head, ""]

    order = [int(index[i]) for i in range(npred - 1, -1, -1)]
    for k in order:
        msg = "%15s %12.4f %9d" % (names[k], original_crits[k], breaks[k])
        if mcpt_reps > 1:
            msg += "   %12.4f" % (mcpt_solo[k] / mcpt_reps)
            if npred > 1:
                msg += " %12.4f" % (mcpt_bestof[k] / mcpt_reps)
        lines.append(msg)

    res = BreakMeanResult(
        names=names, crit=original_crits, nrecent=breaks,
        p_solo=mcpt_solo / mcpt_reps if mcpt_reps > 1 else None,
        p_unbiased=mcpt_bestof / mcpt_reps if mcpt_reps > 1 and npred > 1 else None,
        report="\n".join(lines) + "\n", order=order)
    return res
