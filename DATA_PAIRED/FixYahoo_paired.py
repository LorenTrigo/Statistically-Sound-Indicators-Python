# -*- coding: utf-8 -*-
"""
Download the two markets that PAIRED needs from Yahoo Finance and write them
in Masters' format (YYYYMMDD Open High Low Close Volume, one bar per line):

    STOCK.txt       market 1, the market the indicators describe
    BENCHMARK.txt   market 2, the reference market

Both files go to the folder this script is in.  Then run, for example:

    python -m pypaired DATA_PAIRED\\AAPL.txt DATA_PAIRED\\OEX.txt DATA_PAIRED\\PAIRED_DEMO.TXT
"""
import datetime
import time
from pathlib import Path

import yfinance as yf

STOCK = "AAPL"        # market 1
BENCHMARK = "^OEX"    # market 2 (Yahoo index symbols start with '^')

START = datetime.datetime(2013, 1, 9)
END = datetime.datetime(2023, 4, 9)
#END = datetime.datetime.now()

AUTO_ADJUST = False   # unadjusted (split-adjusted only) prices, as in DATA_MULTI
OUT_DIR = Path(__file__).resolve().parent


def download(symbol):
    """Download one market and write <name>.txt; return the file path."""
    print(f"Fetching {symbol}...")
    data = yf.download(symbol, start=START, end=END, auto_adjust=AUTO_ADJUST,
                       multi_level_index=False, progress=False)
    if data.empty:
        raise SystemExit(f"No data for {symbol}")

    df = data[["Open", "High", "Low", "Close", "Volume"]].ffill().bfill()
    # PAIRED rejects bars whose high/low do not bracket the open and close
    ohlc = df[["Open", "High", "Low", "Close"]]
    df["High"] = ohlc.max(axis=1)
    df["Low"] = ohlc.min(axis=1)
    df.index = df.index.strftime("%Y%m%d")

    # PAIRED does not accept '^' in a file name: ^OEX -> OEX.txt
    path = OUT_DIR / (symbol.replace("^", "") + ".txt")
    df.to_csv(path, header=False, sep=" ")
    print(f"Saved {path.name}: {len(df)} bars from {df.index[0]} to {df.index[-1]}")
    return path


stock_file = download(STOCK)
time.sleep(1)  # Delay to avoid Yahoo's 429 (too many requests) errors
benchmark_file = download(BENCHMARK)

print(f"\nPAIRED input ready.  Run:\n  python -m pypaired {stock_file} {benchmark_file} "
      f"{OUT_DIR / 'PAIRED_DEMO.TXT'}")
