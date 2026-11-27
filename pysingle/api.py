"""Library interface.

    import pysingle
    res = pysingle.compute(df, "RSI_20: RSI 20\\nADX_14: ADX 14\\n")
    res.outvars      # DataFrame identical to OUTVARS.TXT (common valid rows)
    res.values       # DataFrame with every row (warm-up rows hold the C++ fill values)
    res.summary      # The statistics table SINGLE prints
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .indicators import ERROR_FTI, comp_var
from .market import Market, read_market
from .script import parse_script
from .summary import summarize

SUMMARY_COLUMNS = ["n_cases", "first_date", "last_date", "mean", "min", "max",
                   "iqr", "range_over_iqr", "rel_entropy"]


@dataclass
class Result:
    market: Market
    specs: list
    values: pd.DataFrame          # all rows, one column per variable
    first_valid: dict             # variable name -> index of its first valid row
    front_bad: int                # first row valid for every variable (OUTVARS start)
    summary: pd.DataFrame
    warnings: list = field(default_factory=list)

    @property
    def outvars(self):
        """The rows SINGLE writes to OUTVARS.TXT."""
        return self.values.iloc[self.front_bad:]

    def write_outvars(self, path="OUTVARS.TXT"):
        """Write OUTVARS.TXT in exactly the C++ layout (no trailing newline)."""
        write_outvars(path, self.market.date[self.front_bad:],
                      [s.name for s in self.specs],
                      self.values.to_numpy()[self.front_bad:])


def _as_market(market):
    if isinstance(market, Market):
        return market
    if isinstance(market, pd.DataFrame):
        return Market.from_frame(market)
    if isinstance(market, (str, Path)):
        return read_market(str(market))
    raise TypeError("market must be a Market, a DataFrame, or a file path")


def _as_script_text(script):
    if isinstance(script, (list, tuple)):
        return "".join(line if line.endswith("\n") else line + "\n" for line in script)
    if isinstance(script, Path):
        return script.read_text()
    return script


def compute(market, script, on_variable=None):
    """Compute every variable in `script` for `market`.

    market: Market, DataFrame (Date/Open/High/Low/Close[/Volume]) or file path.
    script: script text (str), a list of script lines, or a pathlib.Path.
    on_variable: optional callback(index, spec, VarResult, stats) called after
        each variable, used by the CLI to print progress like the C++.
    """
    mkt = _as_market(market)
    specs = parse_script(_as_script_text(script), len(mkt))

    n = len(mkt)
    columns = {}
    first_valid = {}
    rows = []
    warnings = []
    front_bad = 0
    for i, spec in enumerate(specs):
        p1, p2, p3, p4 = spec.params
        r = comp_var(spec.var_num, p1, p2, p3, p4,
                     mkt.open, mkt.high, mkt.low, mkt.close, mkt.volume)
        if r.ret_val == ERROR_FTI:
            warnings.append(f"{spec.name}: Bad FTI parameters.")
        front_bad = max(front_bad, n - r.n_done)
        stats = summarize(r.values[r.first_date:r.last_date + 1])
        if on_variable is not None:
            on_variable(i, spec, r, stats)
        columns[spec.name] = r.values
        first_valid[spec.name] = r.first_date
        first = int(mkt.date[r.first_date]) if r.n_done > 0 else None
        last = int(mkt.date[r.last_date]) if r.n_done > 0 else None
        rows.append((r.n_done, first, last) + tuple(stats))

    index = pd.to_datetime(pd.Series(mkt.date).astype(str), format="%Y%m%d")
    index.name = "Date"
    values = pd.DataFrame(columns, index=pd.DatetimeIndex(index))
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS, index=[s.name for s in specs])
    summary.index.name = "Variable"
    return Result(mkt, specs, values, first_valid, front_bad, summary, warnings)


def write_outvars(path, dates, names, matrix):
    """OUTVARS.TXT: 'Date name ...' header, then '%8d' + ' %10.5lf' per value."""
    parts = ["Date"]
    parts.extend(" " + name for name in names)
    for d, row in zip(dates, matrix):
        parts.append("\n%8d" % d)
        parts.append("".join(" %10.5f" % v for v in row))
    # Text mode, like the C++ "wt": CRLF line ends on Windows, LF elsewhere
    with open(path, "w") as f:
        f.write("".join(parts))
