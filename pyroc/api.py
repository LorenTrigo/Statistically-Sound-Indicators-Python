"""Library interface.

    import pyroc
    r = pyroc.analyze("DATA_SINGLE/OEX_FutRet.csv", "SIGNAL.TXT")
    r.table          # the profit-factor table of ROC.LOG, as a DataFrame
    r.pf_all, r.high_thresh, r.pf_high, r.low_thresh, r.pf_low
    r.pval_long, r.pval_short, r.pval_best
    r.log_text       # exactly what ROC.EXE writes to ROC.LOG
    r.write_log("ROC.LOG")

The signal may be a signal file, or a date-indexed pandas Series such as one
column of pysingle/pymult/pypaired's res.outvars:

    res = pysingle.compute("DATA_SINGLE/OEX_FutRet.csv", Path("DATA_SINGLE/SINGLE_DEMO.TXT"))
    r = pyroc.analyze("DATA_SINGLE/OEX_FutRet.csv", res.outvars["CMMA_10_252"])
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pysingle.market import Market, MarketDataError, read_market
from ._rand import new_state
from .core import BINS, opt_mcpt, opt_thresh, roc_table
from .signal import Signal, pair, to_signal

TABLE_COLUMNS = ["threshold", "frac_ge", "long_pf_above", "short_pf_above",
                 "frac_less", "short_pf_below", "long_pf_below"]
_INF_FIELD = "       Inf  "


def _as_market(obj):
    if isinstance(obj, Market):
        return obj
    if isinstance(obj, pd.DataFrame):
        return Market.from_frame(obj)
    if isinstance(obj, (str, Path)):
        return read_market(str(obj))
    raise TypeError("a market must be a Market, a DataFrame, or a file path")


def _ratio(num, den):
    return num / den if den > 0.0 else np.inf


def _table(n, rows, bins):
    """The table as print_ROC writes it, and as a DataFrame."""
    lines = ["\n\nProfit factor above and below various thresholds",
             "\n\nThreshold  Frac Gtr/Eq  Long PF    Short PF      Frac Less  Short PF     Long PF"]
    data, index = [], []
    for ibin in range(len(bins)):
        if rows[ibin, 0] == 0.0:
            continue
        k = int(rows[ibin, 1])
        thresh, win_above, lose_above, win_below, lose_below = rows[ibin, 2:7]
        msg = "%8.3f %10.3f" % (thresh, (n - k) / n)
        msg += "%12.4f" % (win_above / lose_above) if lose_above > 0.0 else _INF_FIELD
        msg += "%12.4f" % (lose_above / win_above) if win_above > 0.0 else _INF_FIELD
        msg += "%13.3f" % (k / n)
        msg += "%12.4f" % (win_below / lose_below) if lose_below > 0.0 else _INF_FIELD
        msg += "%12.4f" % (lose_below / win_below) if win_below > 0.0 else _INF_FIELD
        lines.append("\n" + msg)
        data.append((thresh, (n - k) / n, _ratio(win_above, lose_above),
                     _ratio(lose_above, win_above), k / n,
                     _ratio(win_below, lose_below), _ratio(lose_below, win_below)))
        index.append(float(bins[ibin]))
    df = pd.DataFrame(data, columns=TABLE_COLUMNS, index=pd.Index(index, name="bin"))
    return "".join(lines), df


def _pf_text(pf):
    return "infinite" if pf > 1.e20 else "%.3f" % pf


@dataclass
class Result:
    market_range: tuple          # (n bars, first date, last date)
    signal_range: tuple          # (n signals, first date, last date)
    signal_vals: np.ndarray      # the paired signals ...
    returns: np.ndarray          # ... and their next-bar log returns
    table: pd.DataFrame
    pf_all: float
    high_thresh: float
    pf_high: float
    low_thresh: float
    pf_low: float
    pval_long: float
    pval_short: float
    pval_best: float
    log_text: str = field(repr=False)

    @property
    def n_cases(self):
        return self.signal_vals.shape[0]

    def write_log(self, path="ROC.LOG"):
        """Write ROC.LOG exactly as the C++ does (text mode, no trailing newline)."""
        with open(path, "w") as f:
            f.write(self.log_text)


def analyze(market, signal, nreps=1000, min_kept=None, flip_sign=True, bins=None, seed=1):
    """Run the whole ROC program: pair each signal with the next bar's log
    return, then build the table, find the optimal thresholds and run the
    Monte Carlo permutation test.

    The defaults are what ROC.EXE does: 1000 replications, at least
    n_cases // 100 cases on each side, the signal's sign flipped before the
    threshold search (so the thresholds are for -signal), the 13 bins at the
    top of ROC.CPP (core.FINE_BINS is the other set), and the generator's
    built-in seed of 1.
    """
    mkt = _as_market(market)
    sig = to_signal(signal)
    if len(mkt) < 2:
        raise MarketDataError("The market needs at least two bars")
    signal_vals, returns = pair(sig, mkt.date, mkt.close)
    n = signal_vals.shape[0]
    if n == 0:
        raise MarketDataError("No signal/return pairs found")
    bins = BINS if bins is None else np.ascontiguousarray(bins, dtype=np.float64)
    if min_kept is None:
        min_kept = n // 100

    rows = np.zeros((bins.shape[0], 7))
    roc_table(signal_vals, returns, bins, rows)
    table_text, table = _table(n, rows, bins)

    pf_all, high_thresh, pf_high, low_thresh, pf_low = opt_thresh(
        n, min_kept, bool(flip_sign), signal_vals, returns, np.empty(n), np.empty(n))
    (_, _, _, _, _, pval_long, pval_short, pval_best) = opt_mcpt(
        n, min_kept, bool(flip_sign), nreps, signal_vals, returns, new_state(seed))

    mrange = (len(mkt), int(mkt.date[0]), int(mkt.date[-1]))
    srange = (len(sig), int(sig.date[0]), int(sig.date[-1]))
    log = ["\nMarket price history read; %d cases from %d to %d" % mrange,
           "\nSignal file read; %d cases from %d to %d" % srange,
           "\n%d signal/return pairs found" % n,
           table_text,
           "\n\nGrand profit factor = " + ("infinite" if pf_all > 1.e20 else "%.3f" % pf_all),
           "\nUpper (long) threshold = %.4f  profit factor = %s" % (high_thresh, _pf_text(pf_high)),
           "\nLower (short) threshold = %.4f  profit factor = %s" % (low_thresh, _pf_text(pf_low)),
           "\n\nP-values:  Long=%.3f  Short=%.3f  Best=%.3f" % (pval_long, pval_short, pval_best)]

    return Result(mrange, srange, signal_vals, returns, table, pf_all, high_thresh, pf_high,
                  low_thresh, pf_low, pval_long, pval_short, pval_best, "".join(log))
