"""Command line:  python -m pypaired Market1File Market2File ScriptFile [-o OUTVARS.TXT]

Market1 is the market the indicators describe (e.g. a stock), Market2 the
reference (e.g. the OEX index).  Prints the same messages and statistics
table as PAIRED.EXE and writes the same OUTVARS.TXT.  Differences from the
C++: the whole script is checked before anything is computed, there is no
key-press wait, and errors exit with status 1.
"""

import argparse
import sys
import time

from pysingle.cli import HEADER
from pysingle.market import MarketDataError, read_market
from .api import compute, merge_pair
from .script import ScriptError


def _write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def _read(path):
    _write("\nReading market file...")
    try:
        m = read_market(path)
    except MarketDataError as exc:
        raise MarketDataError(f"{exc}\nFile error reading {path}... aborting") from None
    _write("\nMarket price history read; %d cases from %d to %d"
           % (len(m), m.date[0], m.date[-1]))
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m pypaired",
        description="Paired-market indicators (Python port of Timothy Masters' PAIRED).")
    ap.add_argument("market1", help="market the indicators describe (e.g. a stock)")
    ap.add_argument("market2", help="reference market (e.g. the OEX index)")
    ap.add_argument("script", help="variable script file")
    ap.add_argument("-o", "--output", default="OUTVARS.TXT",
                    help="output file (default: OUTVARS.TXT in the current directory)")
    ap.add_argument("--time", action="store_true", help="report elapsed time")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    try:
        m1 = _read(args.market1)
        m2 = _read(args.market2)
        pair = merge_pair(m1, m2)
        _write("\nFinal dataset has %d dates ranging from %d through %d"
               % (len(pair), pair.date[0], pair.date[-1]))

        try:
            with open(args.script, "r") as f:
                script_text = f.read()
        except OSError:
            raise ScriptError(f"Cannot open variable script file {args.script}") from None

        def report(i, spec, r, stats):
            mean, vmin, vmax, iqr, ratio, ent = stats
            _write("\n%4d %15s %7d      %8d     %8d     %9.3f     %9.3f     %9.3f  %9.3f    %8.3f     %.3f"
                   % (i + 1, spec.name, r.n_done, pair.date[r.first_date],
                      pair.date[r.last_date], mean, vmin, vmax, iqr, ratio, ent))

        _write(HEADER)
        result = compute(pair, script=script_text, on_variable=report)

        _write("\nFinished processing variable script file.  Writing output file...")
        try:
            result.write_outvars(args.output)
        except OSError:
            _write(f"\n\nCannot open variable output file {args.output}\n")
            return 1
        _write("\nSuccess\n")
    except ScriptError as exc:
        _write(f"\n\n{exc}\n")
        return 1
    except MarketDataError as exc:
        _write(f"\n{exc}\n")
        return 1

    if args.time:
        _write("Elapsed %.2f s\n" % (time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
