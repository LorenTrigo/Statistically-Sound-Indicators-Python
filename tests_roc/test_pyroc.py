"""Tests for the Python port of ROC.

Run from the project root:
    python -m unittest -v tests_roc.test_pyroc
    python -m unittest tests_roc.test_pyroc.TestAgainstCpp.test_cmma   (one test)

The reference files in tests_roc/data were produced by the original C++
ROC.exe (built from C_PROGRAMS/ROC/*.CPP with MSVC, see reference_roc/build.bat), on
OEX.TXT (reference/OEX.TXT, the OEX market of DATA_SINGLE in Masters' format):
  ref_cmma_*     CMMA_10_252 from SINGLE_DEMO (a continuous indicator)
  ref_aroon_*    AROON_UP_100 (whole numbers 0-100, so many ties)
  ref_edge_*     random values; starts before and ends after the market, with
                 gaps, non-trading dates and space/tab/comma separators
  ref_tiny_*     6 up days: every profit factor is infinite
  ref_baddate_*  a non-date line; the C++ stops after reading the market
"""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import pyroc
from pyroc import cli
from pyroc._rand import new_state, rand_knuth
from pyroc.signal import Signal, SignalError, pair, parse_signal_text
from pysingle.market import read_market

DATA = Path(__file__).resolve().parent / "data"
OEX, CSV = DATA / "OEX.TXT", DATA / "OEX_FutRet.csv"


def _text(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode()


def _cpp_lines(tag):
    return [ln for ln in _text(DATA / f"ref_{tag}_stdout.txt").split("\n")
            if ln and "Press any key" not in ln]


def _run(market, signal):
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "ROC.LOG")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main([str(market), str(signal), "-o", log])
        return rc, [ln for ln in buf.getvalue().split("\n") if ln], _text(log)


class TestAgainstCpp(unittest.TestCase):
    """The CLI must reproduce ROC.exe's ROC.LOG byte for byte and its console
    output line for line."""

    def _check(self, tag):
        rc, printed, log = _run(OEX, DATA / f"SIG_{tag.upper()}.TXT")
        self.assertEqual(rc, 0, "\n".join(printed[-3:]))
        self.assertEqual(log, _text(DATA / f"ref_{tag}_ROC.LOG"))
        self.assertEqual(printed, _cpp_lines(tag))

    def test_cmma(self):
        self._check("cmma")

    def test_aroon_ties(self):
        self._check("aroon")

    def test_edge_dates_and_separators(self):
        self._check("edge")

    def test_tiny_infinite_profit_factors(self):
        self._check("tiny")

    def test_bad_signal_date(self):
        rc, printed, log = _run(OEX, DATA / "SIG_BADDATE.TXT")
        self.assertEqual(rc, 1)
        self.assertEqual(log, _text(DATA / "ref_baddate_ROC.LOG"))
        cpp = _cpp_lines("baddate")
        self.assertEqual(printed[:-1], cpp[:-1])
        # Deliberate difference: the C++ names the market file and its line count
        self.assertIn("Invalid date reading line 7560 of file", cpp[-1])
        self.assertTrue(printed[-1].startswith("Invalid date reading line 3 of file"))
        self.assertTrue(printed[-1].endswith("SIG_BADDATE.TXT"))


class TestLibrary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.res = pyroc.analyze(str(OEX), DATA / "SIG_CMMA.TXT")

    def test_log_and_values(self):
        r = self.res
        self.assertEqual(r.log_text, _text(DATA / "ref_cmma_ROC.LOG"))
        self.assertEqual(r.n_cases, 7287)
        self.assertEqual((r.pval_long, r.pval_short, r.pval_best), (0.130, 0.185, 0.179))
        self.assertEqual(list(r.table.columns), pyroc.TABLE_COLUMNS)
        self.assertEqual(len(r.table), 13)

    def test_csv_market_and_series_signal(self):
        # The C++ reads only the text format; the CSV holds the same prices
        sig = pyroc.read_signal(DATA / "SIG_CMMA.TXT")
        series = pd.Series(sig.value, index=pd.to_datetime(sig.date.astype(str)))
        r = pyroc.analyze(str(CSV), series)
        self.assertEqual(r.log_text, self.res.log_text)

    def test_write_signal_round_trip(self):
        sig = pyroc.read_signal(DATA / "SIG_CMMA.TXT")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "S.TXT")
            pyroc.write_signal(p, sig)
            self.assertEqual(_text(p), _text(DATA / "SIG_CMMA.TXT"))

    def test_options(self):
        r = pyroc.analyze(str(OEX), DATA / "SIG_CMMA.TXT", nreps=50, flip_sign=False,
                          bins=pyroc.FINE_BINS)
        self.assertEqual(len(r.table), 27)
        # Brute force: the best profit factor of 'signal >= t' over every
        # threshold with at least n // 100 cases above it
        x, y = r.signal_vals, r.returns
        best_pf, best_t = None, None
        for t in np.unique(x):
            sel = y[x >= t]
            if t != x.min() and len(sel) < len(x) // 100:
                continue
            pf = sel[sel > 0].sum() / (-sel[sel <= 0].sum() + 1e-30)
            if best_pf is None or pf > best_pf:
                best_pf, best_t = pf, t
        self.assertAlmostEqual(r.pf_high, best_pf, places=9)
        self.assertEqual(r.high_thresh, best_t)


class TestPieces(unittest.TestCase):

    def test_knuth_generator(self):
        # Knuth's subtractive generator with seed 1, as in RAND32.CPP
        state = new_state(1)
        first = [rand_knuth(state) for _ in range(3)]
        self.assertTrue(all(0 <= x < 10 ** 9 for x in first))
        again = new_state(1)
        self.assertEqual(first, [rand_knuth(again) for _ in range(3)])

    def test_signal_parser(self):
        s = parse_signal_text("19900109 1.5\n19900110\t-2\n19900111,,3e-1\n\n19900112 9\n")
        np.testing.assert_array_equal(s.date, [19900109, 19900110, 19900111])
        np.testing.assert_array_equal(s.value, [1.5, -2.0, 0.3])
        with self.assertRaisesRegex(SignalError, "Invalid date reading line 2"):
            parse_signal_text("19900109 1\n1990-01-10 2\n")

    def test_pairing(self):
        m = read_market(str(OEX))
        d = m.date
        sig = Signal(np.array([1, d[0], 19900113, d[5], d[-2], d[-1]]),   # 19900113 is a Saturday
                     np.array([9.0, 1.0, 9.0, 2.0, 3.0, 4.0]))
        vals, rets = pair(sig, d, m.close)
        np.testing.assert_array_equal(vals, [1.0, 2.0, 3.0])     # the last bar has no next bar
        self.assertEqual(rets[0], np.log(m.close[1] / m.close[0]))

    def test_no_pairs(self):
        with self.assertRaisesRegex(pyroc.MarketDataError, "No signal/return pairs"):
            pyroc.analyze(str(OEX), Signal(np.array([20300101]), np.array([1.0])))


if __name__ == "__main__":
    unittest.main()
