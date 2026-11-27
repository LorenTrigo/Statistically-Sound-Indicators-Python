"""Exact Python ports of the routines in C_PROGRAMS/MISC.

    from pymisc import partition, break_mean
    npart, bounds, bins = partition(values, 10)        # PART.CPP
    res = break_mean(df, 20, 100, 10, mcpt_reps=100)    # BREAK_MEAN.CPP
    print(res.report)
"""

from .break_mean import (BreakMeanResult, break_mean, compute_break_mean,
                         compute_break_mean_corr)
from .part import partition

__all__ = ["partition", "break_mean", "compute_break_mean", "compute_break_mean_corr",
           "BreakMeanResult"]
