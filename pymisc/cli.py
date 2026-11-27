"""python -m pymisc: the break-in-mean test on every column of an indicator file.

    python -m pymisc OUTVARS.TXT --min 20 --max 100 --comparisons 10 --reps 100
    python -m pymisc OUTVARS.TXT --min 20 --max 100 --lag 5 --reps 100 -o BREAK_MEAN.LOG

The file is an OUTVARS.TXT (space separated) or a CSV, with a header line; a
Date column, if there is one, is left out.  The rows must be in date order.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .break_mean import break_mean


def read_table(path):
    text = Path(path).read_text().splitlines()
    sep = "," if text and "," in text[0] else r"\s+"
    df = pd.read_csv(path, sep=sep, float_precision="round_trip")
    return df.drop(columns=[c for c in df.columns if c.strip().lower() == "date"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pymisc",
                                 description="Masters' stationarity test for a break in the mean "
                                             "(BREAK_MEAN.CPP), on every column of a file.")
    ap.add_argument("file", help="OUTVARS.TXT or a CSV, with a header line, in date order")
    ap.add_argument("--min", type=int, required=True, dest="min_recent",
                    help="fewest most-recent cases on the recent side of the break")
    ap.add_argument("--max", type=int, required=True, dest="max_recent",
                    help="most most-recent cases on the recent side of the break")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--comparisons", type=int,
                      help="multiple-comparisons version: number of window placements")
    mode.add_argument("--lag", type=int,
                      help="serial-correlation version: maximum serial-correlation lag")
    ap.add_argument("--reps", type=int, default=1,
                    help="Monte Carlo permutation replications (default 1: no test)")
    ap.add_argument("--vars", nargs="+", help="only these columns (default: all)")
    ap.add_argument("-o", "--output", help="also write the report to this file")
    args = ap.parse_args(argv)

    try:
        df = read_table(args.file)
        if args.vars:
            missing = [v for v in args.vars if v not in df.columns]
            if missing:
                raise ValueError("no such column: " + ", ".join(missing))
            df = df[args.vars]
        mult = args.comparisons is not None
        res = break_mean(df, args.min_recent, args.max_recent,
                         args.comparisons if mult else args.lag, mult, args.reps)
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(res.report, end="")
    if args.output:
        Path(args.output).write_text(res.report)
    return 0
