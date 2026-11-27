"""Market history input.

Three sources are supported:
  * Masters' text format  YYYYMMDD Open High Low Close [Volume]  (read exactly as
    SINGLE.CPP does: the date must fill columns 1-8, prices start at column 10,
    fields are separated by blanks, tabs or commas, and the first empty line ends
    the file);
  * a CSV with a header row containing Date, Open, High, Low, Close and
    optionally Volume (other columns, such as FutRet, are ignored);
  * a pandas DataFrame with those columns (see Market.from_frame).
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .script import c_atof, c_atoi, fgets_lines


class MarketDataError(Exception):
    """Raised for unreadable or invalid market data; messages match the C++."""


@dataclass
class Market:
    date: np.ndarray    # int64 YYYYMMDD
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self):
        return self.close.shape[0]

    @classmethod
    def from_arrays(cls, date, open_, high, low, close, volume=None):
        close = np.ascontiguousarray(close, dtype=np.float64)
        if volume is None:
            volume = np.zeros_like(close)
        m = cls(np.ascontiguousarray(date, dtype=np.int64),
                np.ascontiguousarray(open_, dtype=np.float64),
                np.ascontiguousarray(high, dtype=np.float64),
                np.ascontiguousarray(low, dtype=np.float64),
                close,
                np.ascontiguousarray(volume, dtype=np.float64))
        m._validate("row")
        return m

    @classmethod
    def from_frame(cls, df):
        """Build from a DataFrame with Date/Open/High/Low/Close[/Volume] columns
        (any capitalization).  Date may be a column or the index, and may be
        datetime-like, a YYYY-MM-DD string, or an integer YYYYMMDD."""
        cols = {c.lower(): c for c in df.columns}
        if "date" in cols:
            dates = df[cols["date"]]
        else:
            dates = pd.Series(df.index)
        missing = [k for k in ("open", "high", "low", "close") if k not in cols]
        if missing:
            raise MarketDataError(f"Market data is missing column(s): {', '.join(missing)}")
        vol = df[cols["volume"]].to_numpy(np.float64) if "volume" in cols else None
        return cls.from_arrays(_dates_to_int(dates),
                               df[cols["open"]].to_numpy(np.float64),
                               df[cols["high"]].to_numpy(np.float64),
                               df[cols["low"]].to_numpy(np.float64),
                               df[cols["close"]].to_numpy(np.float64),
                               vol)

    def _validate(self, what):
        n = len(self)
        if n == 0:
            raise MarketDataError("Market history is empty")
        bad = ((self.low > self.open) | (self.low > self.close) |
               (self.high < self.open) | (self.high < self.close))
        if bad.any():
            i = int(np.argmax(bad))
            raise MarketDataError(f"Invalid open/high/low/close in {what} {i + 1}")


def _dates_to_int(dates):
    s = pd.Series(dates).reset_index(drop=True)
    if pd.api.types.is_integer_dtype(s):
        return s.to_numpy(np.int64)
    dt = pd.to_datetime(s.astype(str) if not pd.api.types.is_datetime64_any_dtype(s) else s)
    return (dt.dt.year * 10000 + dt.dt.month * 100 + dt.dt.day).to_numpy(np.int64)


# Fast path for the usual well-formed line: 8-digit date, a delimiter, then four
# or five plain decimal numbers separated by delimiters and nothing else.  For
# such a line float(token) is exactly what C atof() returns, so the result is
# the same as the character-by-character reader below, which handles all other
# lines.
_NUM = r"([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
_SEP = r"[ \t,]+"
_FAST_LINE = re.compile(r"([0-9]{8})[ \t,]" + r"[ \t,]*" + _NUM + (_SEP + _NUM) * 3 +
                        r"(?:" + _SEP + _NUM + r")?[ \t,]*\n?")


def parse_masters_text(text, name="market"):
    """Parse Masters' text format exactly like the reader in SINGLE.CPP."""
    date, op, hi, lo, cl, vo = [], [], [], [], [], []
    delims = " \t,"
    fast = _FAST_LINE.fullmatch
    for line in fgets_lines(text):
        if len(line) < 2:
            break
        nline = len(date) + 1
        m = fast(line)
        if m is not None:
            o, h, l, c = (float(m.group(k)) for k in range(2, 6))
            v = float(m.group(6)) if m.group(6) is not None else 0.0
            if l > o or l > c or h < o or h < c:
                raise MarketDataError(
                    f"Invalid open/high/low/close reading line {nline} of file {name}")
            date.append(int(m.group(1)))
            op.append(o)
            hi.append(h)
            lo.append(l)
            cl.append(c)
            vo.append(v)
            continue
        if len(line) < 8 or not all("0" <= ch <= "9" for ch in line[:8]):
            raise MarketDataError(f"Invalid date reading line {nline} of file {name}")
        date.append(c_atoi(line))

        pos = 9
        vals = []
        for field in range(5):
            while pos < len(line) and line[pos] in delims:
                pos += 1
            vals.append(c_atof(line[pos:]))
            if field < 4:
                while pos < len(line) and line[pos] not in delims:
                    pos += 1
        o, h, l, c, v = vals
        if l > o or l > c or h < o or h < c:
            raise MarketDataError(
                f"Invalid open/high/low/close reading line {nline} of file {name}")
        op.append(o)
        hi.append(h)
        lo.append(l)
        cl.append(c)
        vo.append(v)

    if not date:
        raise MarketDataError(f"No market data read from file {name}")
    return Market(np.array(date, dtype=np.int64), np.array(op), np.array(hi),
                  np.array(lo), np.array(cl), np.array(vo))


def _looks_like_masters(first_line):
    return len(first_line) >= 8 and first_line[:8].isdigit()


def read_market(path):
    """Read a market file, choosing the format from its first line."""
    try:
        with open(path, "r") as f:
            text = f.read()
    except OSError:
        raise MarketDataError(f"Cannot open market history file {path}") from None

    first = text.split("\n", 1)[0]
    if _looks_like_masters(first):
        return parse_masters_text(text, path)

    # CSV with a header.  round_trip parsing gives exactly the doubles that
    # Python float() and C strtod() produce, like the C++ reader would.
    try:
        df = pd.read_csv(path, float_precision="round_trip")
    except Exception as exc:  # pandas raises several types
        raise MarketDataError(f"Cannot parse market CSV file {path}: {exc}") from None
    return Market.from_frame(df)
