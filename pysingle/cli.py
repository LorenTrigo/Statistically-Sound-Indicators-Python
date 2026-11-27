"""Command line:  python -m pysingle MarketFile ScriptFile [-o OUTVARS.TXT]

Prints the same progress messages and statistics table as SINGLE.EXE and writes
the same OUTVARS.TXT.  Unlike the C++ it does not wait for a key press at the
end, and it exits with status 1 (not 0) after an error.
"""

import argparse
import sys
import time

from .api import compute
from .market import MarketDataError, read_market
from .script import ScriptError

HEADER = ("\n\nVarNum      Variable  N cases    First date   Last date          Mean"
          "       Minimum       Maximum    IQ Range     Rng/IQR  Rel Entropy")


def _write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m pysingle",
        description="Single-market indicators (Python port of Timothy Masters' SINGLE).")
    ap.add_argument("market", help="market file: YYYYMMDD Open High Low Close [Volume], "
                                   "or a CSV with Date,Open,High,Low,Close[,Volume] header")
    ap.add_argument("script", help="variable script file")
    ap.add_argument("-o", "--output", default="OUTVARS.TXT",
                    help="output file (default: OUTVARS.TXT in the current directory)")
    ap.add_argument("--time", action="store_true", help="report elapsed time")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    try:
        _write("\nReading market file...")
        market = read_market(args.market)
        _write("\nMarket price history read; %d cases from %d to %d"
               % (len(market), market.date[0], market.date[-1]))

        try:
            with open(args.script, "r") as f:
                script_text = f.read()
        except OSError:
            raise ScriptError(f"Cannot open variable script file {args.script}") from None

        _write(HEADER)

        def report(i, spec, r, stats):
            if r.ret_val:
                _write("\n\nERROR... Bad FTI parameters.")
            mean, vmin, vmax, iqr, ratio, ent = stats
            first = market.date[r.first_date] if r.first_date < len(market) else 0
            last = market.date[r.last_date]
            _write("\n%4d %15s %7d      %8d     %8d     %9.3f     %9.3f     %9.3f  %9.3f    %8.3f     %.3f"
                   % (i + 1, spec.name, r.n_done, first, last, mean, vmin, vmax, iqr, ratio, ent))

        result = compute(market, script_text, on_variable=report)

        _write("\nFinished processing variable script file.  Writing output file...")
        try:
            result.write_outvars(args.output)
        except OSError:
            _write(f"\n\nCannot open variable output file {args.output}\n")
            return 1
        _write("\nSuccess\n")
    except (MarketDataError, ScriptError) as exc:
        _write(f"\n{exc}\n")
        return 1

    if args.time:
        _write("Elapsed %.2f s\n" % (time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
