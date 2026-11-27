"""Python port of Timothy Masters' ROC program: how well an indicator predicts
the next bar's return (profit-factor table, optimal long/short thresholds and
a Monte Carlo permutation test).

analyze() and the CLI reproduce ROC.EXE's ROC.LOG byte for byte.
"""

from pysingle.market import Market, MarketDataError
from .api import TABLE_COLUMNS, Result, analyze
from .core import BINS, FINE_BINS, opt_mcpt, opt_thresh, roc_table
from .signal import Signal, SignalError, pair, parse_signal_text, read_signal, to_signal, write_signal

__all__ = ["analyze", "Result", "TABLE_COLUMNS", "BINS", "FINE_BINS", "Signal", "SignalError",
           "read_signal", "write_signal", "to_signal", "parse_signal_text", "pair",
           "opt_thresh", "opt_mcpt", "roc_table", "Market", "MarketDataError"]
