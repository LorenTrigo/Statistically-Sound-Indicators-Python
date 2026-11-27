"""Convert a Date,Open,High,Low,Close,Volume[,...] CSV to Masters' text format.

Prices are written with repr() (shortest round-trip), so C's atof() reads back
exactly the same doubles that Python's float() produces from the CSV.
"""
import csv
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, newline="") as f, open(dst, "w") as out:
    for row in csv.DictReader(f):
        date = row["Date"].replace("-", "")
        vals = [repr(float(row[k])) for k in ("Open", "High", "Low", "Close", "Volume")]
        out.write(date + " " + " ".join(vals) + "\n")
