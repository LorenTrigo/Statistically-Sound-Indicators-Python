"""Command line:  python -m pyroc MarketFile SignalFile [-o ROC.LOG]

Prints the same messages as ROC.EXE and writes the same ROC.LOG (the table,
the optimal thresholds and the MCPT p-values).  Differences from the C++:
the market file may also be a CSV (as for pysingle), a bad signal line is
reported with the signal file's name and line number (the C++ names the
market file), there is no key-press wait, and errors exit with status 1.
"""

import argparse
import sys
import time

from pysingle.market import MarketDataError, read_market
from .api import analyze
from .signal import read_signal


def _write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m pyroc",
        description="ROC table, optimal thresholds and MCPT for an indicator "
                    "(Python port of Timothy Masters' ROC).")
    ap.add_argument("market", help="market file (YYYYMMDD Open High Low Close, or a CSV)")
    ap.add_argument("signal", help="signal file (YYYYMMDD value per line)")
    ap.add_argument("-o", "--log", default="ROC.LOG",
                    help="log file (default: ROC.LOG in the current directory)")
    ap.add_argument("--time", action="store_true", help="report elapsed time")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    log = []      # what the C++ has written to ROC.LOG when it stops early
    try:
        try:
            log_file = open(args.log, "w")
        except OSError:
            _write(f"\nERROR... Cannot open log file {args.log}")
            return 1
        with log_file:
            _write("\nReading market file...")
            try:
                mkt = read_market(args.market)
            except MarketDataError as exc:
                log_file.write(f"\n{exc}" if not str(exc).startswith("Cannot open") else f"\n\n{exc}")
                raise
            msg = "\nMarket price history read; %d cases from %d to %d" % (
                len(mkt), mkt.date[0], mkt.date[-1])
            _write(msg)
            log_file.write(msg)

            _write("\nReading signal file...")
            sig = read_signal(args.signal)
            msg = "\nSignal file read; %d cases from %d to %d" % (
                len(sig), sig.date[0], sig.date[-1])
            _write(msg)

            res = analyze(mkt, sig)
            _write("\n%d signal/return pairs found" % res.n_cases)
            log_file.write(res.log_text[res.log_text.index("\nSignal file read"):])
    except MarketDataError as exc:
        text = str(exc)
        _write(("\n\n" if text.startswith("Cannot open") else "\n") + text + "\n")
        return 1

    _write("\n")
    if args.time:
        _write("Elapsed %.2f s\n" % (time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
