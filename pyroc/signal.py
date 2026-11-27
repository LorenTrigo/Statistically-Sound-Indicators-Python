"""Signal files (YYYYMMDD value, one per line) and the signal/return pairing
of ROC.CPP."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pysingle.market import MarketDataError, _dates_to_int
from pysingle.script import c_atof, c_atoi, fgets_lines


class SignalError(MarketDataError):
    """Raised for an unreadable or invalid signal file."""


@dataclass
class Signal:
    date: np.ndarray     # int64 YYYYMMDD, in file order
    value: np.ndarray

    def __len__(self):
        return self.date.shape[0]


def parse_signal_text(text, name="signal"):
    """Parse a signal file exactly like the reader in ROC.CPP."""
    dates, vals = [], []
    delims = " \t,"
    for line in fgets_lines(text):
        if len(line) < 2:
            break
        if len(line) < 8 or not all("0" <= ch <= "9" for ch in line[:8]):
            # The C++ message names the market file and its line count instead
            raise SignalError(f"Invalid date reading line {len(dates) + 1} of file {name}")
        dates.append(c_atoi(line))
        pos = 9
        while pos < len(line) and line[pos] in delims:
            pos += 1
        vals.append(c_atof(line[pos:]))
    if not dates:
        raise SignalError(f"No signals read from file {name}")
    return Signal(np.array(dates, dtype=np.int64), np.array(vals, dtype=np.float64))


def read_signal(path):
    try:
        with open(path, "r") as f:
            text = f.read()
    except OSError:
        raise SignalError(f"Cannot open signal file {path}") from None
    return parse_signal_text(text, str(path))


def to_signal(obj):
    """A Signal from a Signal, a file path, a pandas Series indexed by date
    (e.g. pysingle's res.outvars["CMMA_10_252"]), or a two-column DataFrame
    (Date, value)."""
    if isinstance(obj, Signal):
        return obj
    if isinstance(obj, (str, Path)):
        return read_signal(obj)
    if isinstance(obj, pd.Series):
        return Signal(_dates_to_int(obj.index.to_series()),
                      obj.to_numpy(np.float64).copy())
    if isinstance(obj, pd.DataFrame) and obj.shape[1] == 2:
        return Signal(_dates_to_int(obj.iloc[:, 0]), obj.iloc[:, 1].to_numpy(np.float64).copy())
    raise TypeError("a signal must be a Signal, a file path, a date-indexed Series, "
                    "or a (Date, value) DataFrame")


def write_signal(path, signal, fmt="%.5f"):
    """Write a signal file ROC.exe can read: 'YYYYMMDD value' per line."""
    s = to_signal(signal)
    with open(path, "w") as f:
        for d, v in zip(s.date, s.value):
            f.write(("%8d " + fmt + "\n") % (d, v))


def pair(signal, mkt_date, close):
    """The matching loop of ROC.CPP: for each signal whose date is a market
    date, the next-bar log return log(close[j+1] / close[j]).

    Returns (signal_vals, returns).  As in the C++, signals must be in date
    order, and the last market bar (which has no next bar) is never used.
    """
    sd, sv = signal.date, signal.value
    nprices = mkt_date.shape[0]
    vals, rets = [], []
    j = 0
    for i in range(sd.shape[0]):
        if sd[i] < mkt_date[j]:
            continue
        while j < nprices - 2 and mkt_date[j] < sd[i]:
            j += 1
        if mkt_date[j] == sd[i]:
            vals.append(sv[i])
            rets.append(math.log(close[j + 1] / close[j]))   # C library log, like the C++
        if j >= nprices - 2:
            break
    return np.array(vals, dtype=np.float64), np.array(rets, dtype=np.float64)
