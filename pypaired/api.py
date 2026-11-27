"""Library interface.

    import pypaired
    res = pypaired.compute("DATA_PAIRED/AAPL.txt", "DATA_PAIRED/OEX.txt",
                           Path("DATA_PAIRED/PAIRED_DEMO.TXT"))
    res.outvars      # DataFrame identical to OUTVARS.TXT
    res.values       # every merged date (warm-up rows hold the C++ fill value 0)
    res.summary      # the statistics table PAIRED prints
    res.pair         # the date-aligned markets: pair.date, pair.market1, pair.market2

market1 is the market the indicators describe (e.g. a stock); market2 is the
reference (e.g. the OEX index).  Each may be a file path, a DataFrame with
Date/Open/High/Low/Close[/Volume] columns, or a pysingle Market.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pysingle.api import SUMMARY_COLUMNS, _as_script_text, write_outvars
from pysingle.market import Market, MarketDataError, read_market
from pysingle.summary import summarize
from .indicators import comp_var
from .script import parse_script


@dataclass
class Pair:
    date: np.ndarray       # int64 YYYYMMDD, the common dates
    market1: Market
    market2: Market

    def __len__(self):
        return self.date.shape[0]


def _to_market(obj):
    if isinstance(obj, Market):
        return obj
    if isinstance(obj, pd.DataFrame):
        return Market.from_frame(obj)
    if isinstance(obj, (str, Path)):
        return read_market(str(obj))
    raise TypeError("a market must be a Market, a DataFrame, or a file path")


def merge_pair(m1, m2):
    """Keep the dates both markets have (the merge loop of PAIRED.CPP)."""
    d1, d2 = m1.date, m2.date
    n1, n2 = len(m1), len(m2)
    i1 = i2 = 0
    k1, k2 = [], []
    while i1 < n1 and i2 < n2:
        max_date = max(d1[i1], d2[i2])
        while i1 < n1 and d1[i1] < max_date:
            i1 += 1
        if i1 >= n1:
            break
        while i2 < n2 and d2[i2] < max_date:
            i2 += 1
        if i2 >= n2:
            break
        if d1[i1] == d2[i2]:
            k1.append(i1)
            k2.append(i2)
            i1 += 1
            i2 += 1
    if not k1:
        raise MarketDataError("Aborting because there are no common dates")
    s1, s2 = np.asarray(k1), np.asarray(k2)

    def take(m, s):
        return Market(m.date[s].copy(), m.open[s].copy(), m.high[s].copy(), m.low[s].copy(),
                      m.close[s].copy(), m.volume[s].copy())

    return Pair(d1[s1].astype(np.int64), take(m1, s1), take(m2, s2))


def load_pair(market1, market2):
    return merge_pair(_to_market(market1), _to_market(market2))


@dataclass
class Result:
    pair: Pair
    specs: list
    values: pd.DataFrame
    first_valid: dict
    front_bad: int
    summary: pd.DataFrame

    @property
    def outvars(self):
        """The rows PAIRED writes to OUTVARS.TXT."""
        return self.values.iloc[self.front_bad:]

    def write_outvars(self, path="OUTVARS.TXT"):
        """Write OUTVARS.TXT in exactly the C++ layout (no trailing newline)."""
        write_outvars(path, self.pair.date[self.front_bad:], [s.name for s in self.specs],
                      self.values.to_numpy()[self.front_bad:])


def compute(market1, market2=None, script=None, on_variable=None):
    """Compute every variable in `script` for market1 relative to market2.

    Call as compute(market1, market2, script), or compute(pair, script=script)
    with a Pair from load_pair()/merge_pair().
    script: script text (str), a list of lines, or a pathlib.Path.
    on_variable: optional callback(index, spec, VarResult, stats).
    """
    if isinstance(market1, Pair):
        pair = market1
        if script is None:
            script = market2
    else:
        pair = load_pair(market1, market2)
    if script is None:
        raise TypeError("compute() needs a script")
    specs = parse_script(_as_script_text(script), len(pair))

    m1, m2 = pair.market1, pair.market2
    n = len(pair)
    columns, first_valid, rows = {}, {}, []
    front_bad = 0
    for i, spec in enumerate(specs):
        r = comp_var(spec.var_num, *spec.params, m1.high, m1.low, m1.close,
                     m2.high, m2.low, m2.close)
        front_bad = max(front_bad, n - r.n_done)
        stats = summarize(r.values[r.first_date:r.last_date + 1])
        if on_variable is not None:
            on_variable(i, spec, r, stats)
        columns[spec.name] = r.values
        first_valid[spec.name] = r.first_date
        first = int(pair.date[r.first_date]) if r.n_done > 0 else None
        last = int(pair.date[r.last_date]) if r.n_done > 0 else None
        rows.append((r.n_done, first, last) + tuple(stats))

    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(pair.date).astype(str), format="%Y%m%d"),
                             name="Date")
    values = pd.DataFrame(columns, index=index)
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS, index=[s.name for s in specs])
    summary.index.name = "Variable"
    return Result(pair, specs, values, first_valid, front_bad, summary)
