"""Command line:  python -m pymult MarketList ScriptFile [-o OUTVARS.TXT]

Prints the same progress messages and statistics table as MULT.EXE and writes
the same OUTVARS.TXT.  Differences from the C++: the whole script is checked
before anything is computed (so a too-short lookback aborts at once instead of
after the variables above it), there is no key-press wait, and errors exit
with status 1.
"""

import argparse
import sys
import time

from pysingle.cli import HEADER
from pysingle.market import MarketDataError
from .api import compute
from .markets import merge, read_market_list
from .script import ScriptError


def _write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m pymult",
        description="Multiple-market indicators (Python port of Timothy Masters' MULT).")
    ap.add_argument("market_list", help="file listing one market file per line "
                                        "(paths relative to the current directory)")
    ap.add_argument("script", help="variable script file")
    ap.add_argument("-o", "--output", default="OUTVARS.TXT",
                    help="output file (default: OUTVARS.TXT in the current directory)")
    ap.add_argument("--time", action="store_true", help="report elapsed time")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    try:
        names, markets = read_market_list(
            args.market_list,
            before=lambda fn: _write(f"\nReading market file {fn}"),
            after=lambda fn, m: _write("\nMarket price history read; %d cases from %d to %d"
                                       % (len(m), m.date[0], m.date[-1])))
        merged = merge(names, markets)
        _write("\n\nMerged database has %d records from date %d to %d"
               % (merged.n_cases, merged.date[0], merged.date[-1]))

        try:
            with open(args.script, "r") as f:
                script_text = f.read()
        except OSError:
            raise ScriptError(f"\nCannot open variable script file {args.script}") from None

        def report(i, spec, r, stats):
            mean, vmin, vmax, iqr, ratio, ent = stats
            _write("\n%4d %15s %7d      %8d     %8d     %9.3f     %9.3f     %9.3f  %9.3f    %8.3f     %.3f"
                   % (i + 1, spec.name, r.n_done, merged.date[r.first_date],
                      merged.date[r.last_date], mean, vmin, vmax, iqr, ratio, ent))

        _write(HEADER)
        result = compute(merged, script_text, on_variable=report)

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
