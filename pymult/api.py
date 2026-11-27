"""Library interface.

    import pymult
    res = pymult.compute("DATA_MULTI/MarketListNames.txt", Path("MULT_DEMO2.TXT"))
    res.outvars      # DataFrame identical to OUTVARS.TXT (rows valid for every variable)
    res.values       # every merged row (warm-up rows hold the C++ fill value 0)
    res.summary      # the statistics table MULT prints
    res.merged       # the date-aligned markets (names, date, open/high/low/close/volume)

markets may also be a {name: DataFrame | Market | file path} mapping, or an
already merged pymult.Merged.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pysingle.api import SUMMARY_COLUMNS, _as_script_text, write_outvars
from pysingle.market import Market, read_market
from pysingle.summary import summarize
from .indicators import comp_var
from .markets import MAX_NAME_LENGTH, Merged, merge, read_market_list
from .script import parse_script


@dataclass
class Result:
    merged: Merged
    specs: list
    values: pd.DataFrame
    first_valid: dict
    front_bad: int
    summary: pd.DataFrame

    @property
    def outvars(self):
        """The rows MULT writes to OUTVARS.TXT."""
        return self.values.iloc[self.front_bad:]

    def write_outvars(self, path="OUTVARS.TXT"):
        """Write OUTVARS.TXT in exactly the C++ layout (no trailing newline)."""
        write_outvars(path, self.merged.date[self.front_bad:],
                      [s.name for s in self.specs],
                      self.values.to_numpy()[self.front_bad:])


def _to_market(obj):
    if isinstance(obj, Market):
        return obj
    if isinstance(obj, pd.DataFrame):
        return Market.from_frame(obj)
    if isinstance(obj, (str, Path)):
        return read_market(str(obj))
    raise TypeError("each market must be a Market, a DataFrame, or a file path")


def load_markets(markets):
    """Return a Merged from a list-file path, a {name: market} mapping, or a Merged."""
    if isinstance(markets, Merged):
        return markets
    if isinstance(markets, (str, Path)):
        return merge(*read_market_list(str(markets)))
    if isinstance(markets, dict):
        names = [str(k) for k in markets]
        for name in names:
            if len(name) > MAX_NAME_LENGTH - 1:
                raise ValueError(f"Market name ({name}) is too long")
        return merge(names, [_to_market(v) for v in markets.values()])
    raise TypeError("markets must be a market-list file path, a dict of markets, or a Merged")


def compute(markets, script, on_variable=None):
    """Compute every variable in `script` for the date-aligned `markets`.

    script: script text (str), a list of script lines, or a pathlib.Path.
    on_variable: optional callback(index, spec, VarResult, stats) called after
        each variable (the CLI prints the statistics line with it).
    The whole script is parsed (and checked) before anything is computed.
    """
    mg = load_markets(markets)
    specs = parse_script(_as_script_text(script), mg.n_cases, mg.n_markets)

    n = mg.n_cases
    cache = {}
    columns, first_valid, rows = {}, {}, []
    front_bad = 0
    for i, spec in enumerate(specs):
        p1, p2, p3, p4 = spec.params
        r = comp_var(spec.var_num, p1, p2, p3, p4, mg.high, mg.low, mg.close,
                     cache=cache)
        front_bad = max(front_bad, n - r.n_done)
        stats = summarize(r.values[r.first_date:r.last_date + 1])
        if on_variable is not None:
            on_variable(i, spec, r, stats)
        columns[spec.name] = r.values
        first_valid[spec.name] = r.first_date
        first = int(mg.date[r.first_date]) if r.n_done > 0 else None
        last = int(mg.date[r.last_date]) if r.n_done > 0 else None
        rows.append((r.n_done, first, last) + tuple(stats))

    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(mg.date).astype(str), format="%Y%m%d"),
                             name="Date")
    values = pd.DataFrame(columns, index=index)
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS, index=[s.name for s in specs])
    summary.index.name = "Variable"
    return Result(mg, specs, values, first_valid, front_bad, summary)


__all__ = ["Result", "compute", "load_markets", "write_outvars"]
