# -*- coding: utf-8 -*-
"""
Download one market from Yahoo Finance and write the CSV that SINGLE reads:

    OEX_FutRet.csv   Date,Open,High,Low,Close,Volume,FutRet

Date is YYYY-MM-DD.  FutRet is the next bar's log return,
log(Close[t+1]) - log(Close[t]); the last bar has no next bar, so it repeats
the previous value.  pysingle ignores FutRet; it is the target for evaluating
the indicators.

The file goes to the folder this script is in.  Then run, from the
TimothyMasters folder:

    python -m pysingle DATA_SINGLE\\OEX_FutRet.csv DATA_SINGLE\\SINGLE_DEMO.TXT -o OUTVARS.TXT
"""
import datetime
from pathlib import Path

import numpy as np
import yfinance as yf

SYMBOL = "^OEX"       # Yahoo index symbols start with '^'
OUT_NAME = "OEX_FutRet.csv"

START = datetime.datetime(1990, 1, 9)
END = datetime.datetime(2020, 1, 9)     # Yahoo's end date is exclusive
#END = datetime.datetime.now()

AUTO_ADJUST = False   # unadjusted (split-adjusted only) prices
OUT_DIR = Path(__file__).resolve().parent

print(f"Fetching {SYMBOL}...")
data = yf.download(SYMBOL, start=START, end=END, auto_adjust=AUTO_ADJUST,
                   multi_level_index=False, progress=False)
if data.empty:
    raise SystemExit(f"No data for {SYMBOL}")

df = data[["Open", "High", "Low", "Close", "Volume"]].ffill().bfill()
# SINGLE rejects bars whose high/low do not bracket the open and close
ohlc = df[["Open", "High", "Low", "Close"]]
df["High"] = ohlc.max(axis=1)
df["Low"] = ohlc.min(axis=1)

log_close = np.log(df["Close"])
df["FutRet"] = (log_close.shift(-1) - log_close).ffill()
df.index = df.index.strftime("%Y-%m-%d")
df.index.name = "Date"

path = OUT_DIR / OUT_NAME
df.to_csv(path)
print(f"Saved {path.name}: {len(df)} bars from {df.index[0]} to {df.index[-1]}")
