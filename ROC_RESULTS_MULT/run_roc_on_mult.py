"""Run ROC on every signal MULT computes with DATA_MULTI\\MULT_DEMO2.TXT.

From the TimothyMasters folder:
    python ROC_RESULTS_MULT\\run_roc_on_mult.py

Each signal is tested against the market it describes:
  J_FR_RS_<k>        market k of DATA_MULTI\\MarketListNames.txt (J_FR_RS_1 = the first market)
  all other signals  the OEX index (DATA_PAIRED\\OEX.txt): they describe the whole universe

Writes, in ROC_RESULTS_MULT:
  OUTVARS_MULT.TXT    the MULT output (the same file MULT.EXE writes)
  ROC_<signal>.LOG    what ROC.EXE writes for that signal and market
  SUMMARY.csv         one row per signal, sorted by the best-side p-value
"""
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so "import pymult" works when run by file path
os.chdir(ROOT)                  # the paths in MarketListNames.txt are relative to this folder
import pymult  # noqa: E402
import pyroc  # noqa: E402
from pysingle.market import read_market  # noqa: E402

LIST = Path("DATA_MULTI/MarketListNames.txt")
SCRIPT = Path("DATA_MULTI/MULT_DEMO2.TXT")
BENCHMARK = Path("DATA_PAIRED/OEX.txt")
OUT_DIR = Path(__file__).resolve().parent
NREPS = 1000

t0 = time.perf_counter()
mg = pymult.load_markets(LIST)
res = pymult.compute(mg, SCRIPT)
res.write_outvars(OUT_DIR / "OUTVARS_MULT.TXT")
print(f"MULT: {len(res.specs)} signals, {len(res.outvars)} dates "
      f"({time.perf_counter() - t0:.0f} s)")

# Use the signals as OUTVARS_MULT.TXT holds them (5 decimals), the values ROC.EXE
# would get from that file; full precision can break ties differently.
ov = pd.read_csv(OUT_DIR / "OUTVARS_MULT.TXT", sep=r"\s+", float_precision="round_trip")
ov.index = pd.to_datetime(ov.pop("Date").astype(str), format="%Y%m%d")

# One pyroc Market per stock, from the files MULT read, plus the benchmark
files = [ROOT / line.strip() for line in LIST.read_text().splitlines() if line.strip()]
markets = {}


def market_for(name):
    m = re.fullmatch(r"J_FR_RS_(\d+)", name)
    path = files[int(m.group(1)) - 1] if m else ROOT / BENCHMARK
    if path not in markets:
        markets[path] = read_market(str(path))   # the same reader ROC.EXE uses
    return path, markets[path]


rows = []
for name in ov.columns:
    path, mkt = market_for(name)
    r = pyroc.analyze(mkt, ov[name], nreps=NREPS)
    r.write_log(OUT_DIR / f"ROC_{name}.LOG")
    rows.append({"signal": name, "market": path.stem, "n_cases": r.n_cases, "pf_all": r.pf_all,
                 "long_thresh": r.high_thresh, "pf_long": r.pf_high,
                 "short_thresh": r.low_thresh, "pf_short": r.pf_low,
                 "p_long": r.pval_long, "p_short": r.pval_short, "p_best": r.pval_best})
    print(f"{name:16s} vs {path.stem:6s} p_long={r.pval_long:.3f}  p_short={r.pval_short:.3f}  "
          f"p_best={r.pval_best:.3f}")

summary = pd.DataFrame(rows).sort_values(["p_best", "signal"])
summary.to_csv(OUT_DIR / "SUMMARY.csv", index=False, float_format="%.6g")
print(f"\n{len(rows)} signals in {time.perf_counter() - t0:.0f} s; results in {OUT_DIR}")
