"""Market list reading and date alignment, ported from MULT.CPP.

The list file has one market file name per line.  As in the C++:
  * the file name is the leading run of letters, digits and  _ \\ : .
    (so names with '-', '/' or blanks are cut short);
  * the first empty line, or the end of the file, ends the list;
  * the file must have an extension, and the market name (the part between
    the last path separator and the extension) may have at most 14 characters;
  * relative paths are relative to the current directory (as with C fopen).
    On systems where '\\' is not a separator it is converted to '/'.

Every market file is read with pysingle.market.read_market (Masters' text
format exactly as the C++ reads it, or a CSV).  merge() then keeps only the
dates present in every market, with the C++ algorithm.
"""

import os
from dataclasses import dataclass

import numpy as np

from pysingle.market import Market, MarketDataError, read_market
from pysingle.script import fgets_lines

MAX_NAME_LENGTH = 15
MAX_MARKETS = 1024


def _legal(ch):
    return ("0" <= ch <= "9") or ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ch in "_\\:."


def parse_market_list(text, list_name="market list"):
    """Return [(file_name, market_name), ...] from the list-file text."""
    entries = []
    for line in fgets_lines(text):
        if len(line) < 2:
            break
        k = 0
        while k < len(line) and _legal(line[k]):
            k += 1
        file_name = line[:k]

        # Market name: the part before the last '.', after the last '.', '\' or ':'
        pos = k - 1
        while pos > 0 and file_name[pos] != ".":
            pos -= 1
        if k == 0 or file_name[pos] != ".":
            raise MarketDataError(f"ERROR... Market file name ({file_name}) is not legal")
        stem = file_name[:pos]
        # The C++ backs up from the removed '.' to the previous '.', '\' or ':'
        start = max(stem.rfind("."), stem.rfind("\\"), stem.rfind(":")) + 1
        name = stem[start:]
        if len(name) > MAX_NAME_LENGTH - 1:
            raise MarketDataError(f"ERROR... Market name ({name}) is too long")
        entries.append((file_name, name))
    if not entries:
        raise MarketDataError(f"ERROR... Cannot read market list file {list_name}")
    return entries


def _os_path(file_name):
    if os.sep != "\\":
        return file_name.replace("\\", "/")
    return file_name


def read_market_list(path, before=None, after=None):
    """Read the list file and every market in it.

    before(file_name) and after(file_name, market) are called around the
    reading of each market (the CLI prints progress).  Returns (names, markets).
    """
    try:
        with open(path, "r") as f:
            text = f.read()
    except OSError:
        raise MarketDataError(f"Cannot open file list {path}... aborting") from None

    names, markets = [], []
    for file_name, name in parse_market_list(text, path):
        if len(markets) >= MAX_MARKETS:
            raise MarketDataError(f"More than {MAX_MARKETS} markets in {path}")
        if before is not None:
            before(file_name)
        try:
            mkt = read_market(_os_path(file_name))
        except MarketDataError as exc:
            raise MarketDataError(f"{exc}\nFile error reading market {name}... aborting") from None
        if after is not None:
            after(file_name, mkt)
        names.append(name)
        markets.append(mkt)
    return names, markets


@dataclass
class Merged:
    names: list
    date: np.ndarray        # int64 YYYYMMDD, (n_cases,)
    open: np.ndarray        # (n_markets, n_cases)
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    @property
    def n_markets(self):
        return self.close.shape[0]

    @property
    def n_cases(self):
        return self.close.shape[1]


def merge(names, markets):
    """Keep only the dates every market has (the compression loop of MULT.CPP)."""
    n_markets = len(markets)
    if n_markets == 0:
        raise MarketDataError("No markets to merge")
    index = [0] * n_markets
    nmk = [len(m) for m in markets]
    dates = [m.date for m in markets]
    keep = [[] for _ in range(n_markets)]

    while True:
        # The C++ reads one slot past the end of an exhausted market here, but
        # then stops in the advance loop below; stopping now is equivalent.
        if any(index[i] >= nmk[i] for i in range(n_markets)):
            break
        max_date = max(int(dates[i][index[i]]) for i in range(n_markets))

        all_same = True
        stop = False
        for i in range(n_markets):
            date = None
            while index[i] < nmk[i]:
                date = int(dates[i][index[i]])
                if date >= max_date:
                    break
                index[i] += 1
            if date != max_date:
                all_same = False
            if index[i] >= nmk[i]:
                stop = True
                break
        if stop:
            break

        if all_same:
            for i in range(n_markets):
                keep[i].append(index[i])
                index[i] += 1

    n_cases = len(keep[0])
    if n_cases == 0:
        raise MarketDataError("Aborting because there are no common dates")
    sel = [np.asarray(k, dtype=np.int64) for k in keep]

    def stack(attr):
        return np.ascontiguousarray(
            np.vstack([getattr(m, attr)[s] for m, s in zip(markets, sel)]), dtype=np.float64)

    return Merged(list(names), markets[0].date[sel[0]].astype(np.int64),
                  stack("open"), stack("high"), stack("low"), stack("close"), stack("volume"))


def merge_frames(markets):
    """Merge a {name: Market} mapping."""
    return merge(list(markets.keys()), list(markets.values()))


__all__ = ["Market", "MarketDataError", "Merged", "merge", "merge_frames",
           "parse_market_list", "read_market_list"]
