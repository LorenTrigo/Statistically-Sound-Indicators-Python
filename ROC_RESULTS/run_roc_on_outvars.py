"""Run ROC on every signal (column) of OUTVARS.TXT against the OEX market.

From the TimothyMasters folder:
    python ROC_RESULTS\\run_roc_on_outvars.py

Writes ROC_RESULTS\\ROC_<signal>.LOG (what ROC.EXE writes for that signal)
and ROC_RESULTS\\SUMMARY.csv (one row per signal, sorted by best p-value).
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so "import pyroc" works when run by file path
import pyroc  # noqa: E402

MARKET = ROOT / "DATA_SINGLE" / "OEX_FutRet.csv"
OUTVARS = ROOT / "OUTVARS.TXT"
OUT_DIR = Path(__file__).resolve().parent

ov = pd.read_csv(OUTVARS, sep=r"\s+", float_precision="round_trip")
ov.index = pd.to_datetime(ov.pop("Date").astype(str), format="%Y%m%d")
market = pyroc.Market.from_frame(pd.read_csv(MARKET, float_precision="round_trip"))

rows = []
t0 = time.perf_counter()
for name in ov.columns:
    r = pyroc.analyze(market, ov[name])
    r.write_log(OUT_DIR / f"ROC_{name}.LOG")
    rows.append({"signal": name, "n_cases": r.n_cases, "pf_all": r.pf_all,
                 "long_thresh": r.high_thresh, "pf_long": r.pf_high,
                 "short_thresh": r.low_thresh, "pf_short": r.pf_low,
                 "p_long": r.pval_long, "p_short": r.pval_short, "p_best": r.pval_best})
    print(f"{name:15s} p_long={r.pval_long:.3f}  p_short={r.pval_short:.3f}  "
          f"p_best={r.pval_best:.3f}")

summary = pd.DataFrame(rows).sort_values(["p_best", "signal"])
summary.to_csv(OUT_DIR / "SUMMARY.csv", index=False, float_format="%.6g")
print(f"\n{len(rows)} signals in {time.perf_counter() - t0:.0f} s; results in {OUT_DIR}")
