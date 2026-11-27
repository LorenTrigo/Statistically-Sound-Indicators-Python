"""Tests for the Python port of PAIRED.

Run from the project root:
    python -m unittest -v tests_paired.test_pypaired
    python -m unittest tests_paired.test_pypaired.TestAgainstCpp.test_demo   (one test)

The reference files in tests_paired/data were produced by the original C++
PAIRED.exe (built from C_PROGRAMS/Paired/*.CPP with MSVC, see reference_paired/build.bat).
The input files are copies, so re-downloading DATA_PAIRED does not break the tests:
  ref_demo_*    AAPL.txt vs OEX.txt with PAIRED_DEMO.TXT (the user's script)
  ref_extra_*   AAPL.txt vs OEX.txt with EXTRA_SCRIPT.TXT (every keyword, edge parameters)
  ref_mrna_*    MRNA.txt (starts 2018) vs OEX.txt with PAIRED_DEMO.TXT (date merge)
"""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import pypaired
from pypaired import cli, indicators as I
from pypaired._svd import backsub, svdcmp
from pypaired.api import merge_pair
from pypaired.script import ScriptError, parse_script
from pysingle.market import Market, MarketDataError, read_market

DATA = Path(__file__).resolve().parent / "data"
AAPL, OEX, MRNA = DATA / "AAPL.txt", DATA / "OEX.txt", DATA / "MRNA.txt"
DEMO, EXTRA = DATA / "PAIRED_DEMO.TXT", DATA / "EXTRA_SCRIPT.TXT"


def _text(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode()


def _cpp_lines(stdout_path):
    return [ln for ln in _text(stdout_path).split("\n")
            if ln and "Press any key" not in ln]


def _first_difference(got, want):
    g, w = got.split("\n"), want.split("\n")
    header = w[0].split()
    for i, (a, b) in enumerate(zip(g, w)):
        if a != b:
            for j, (x, y) in enumerate(zip(a.split(), b.split())):
                if x != y:
                    col = header[j] if j < len(header) else j
                    return f"OUTVARS differs at line {i + 1}, column {col}: {x} vs C++ {y}"
            return f"OUTVARS line {i + 1} differs"
    return f"OUTVARS has {len(g)} lines, C++ has {len(w)}"


class TestAgainstCpp(unittest.TestCase):
    """The CLI must reproduce PAIRED.exe's OUTVARS.TXT byte for byte and its
    console output line for line."""

    def _check(self, m1, m2, script, tag):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "OUTVARS.TXT")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([str(m1), str(m2), str(script), "-o", out])
            printed = [ln for ln in buf.getvalue().split("\n") if ln]
            self.assertEqual(rc, 0, "\n".join(printed[-5:]))
            got = _text(out)
        want = _text(DATA / f"ref_{tag}_OUTVARS.TXT")
        if got != want:
            self.fail(_first_difference(got, want))
        self.assertEqual(printed, _cpp_lines(DATA / f"ref_{tag}_stdout.txt"))

    def test_demo(self):
        self._check(AAPL, OEX, DEMO, "demo")

    def test_extra(self):
        self._check(AAPL, OEX, EXTRA, "extra")

    def test_merge_with_shorter_market(self):
        self._check(MRNA, OEX, DEMO, "mrna")


class TestLibrary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.res = pypaired.compute(str(AAPL), str(OEX), DEMO)

    def test_outvars_matches_reference(self):
        ref = pd.read_csv(DATA / "ref_demo_OUTVARS.TXT", sep=r"\s+")
        got = self.res.outvars
        self.assertEqual(list(got.columns), list(ref.columns[1:]))
        np.testing.assert_array_equal(got.index.strftime("%Y%m%d").astype(int), ref["Date"])
        np.testing.assert_allclose(got.to_numpy(), ref.iloc[:, 1:].to_numpy(), rtol=0,
                                   atol=5.0001e-6)

    def test_dataframe_and_pair_inputs_agree(self):
        def frame(m):
            return pd.DataFrame({"Date": m.date, "Open": m.open, "High": m.high, "Low": m.low,
                                 "Close": m.close, "Volume": m.volume})
        df = pypaired.compute(frame(read_market(str(AAPL))), frame(read_market(str(OEX))), DEMO)
        pd.testing.assert_frame_equal(df.values, self.res.values, check_exact=True)
        pair = pypaired.load_pair(str(AAPL), str(OEX))
        again = pypaired.compute(pair, script="C: CORRELATION 63\n")
        np.testing.assert_array_equal(again.values["C"], self.res.values["CORR_63"])

    def test_front_bad(self):
        self.assertEqual(self.res.front_bad, max(self.res.first_valid.values()))
        self.assertEqual(self.res.first_valid["CORR_63"], 62)
        self.assertEqual(self.res.first_valid["PUR_126"], 126 + 30 - 1)


class TestScriptParser(unittest.TestCase):

    def test_keywords_bounds_and_order(self):
        s = parse_script("A: CORRELATION 1\nB: DELTA CORRELATION 10 0\nC: LOG PURIFY 2 5 0 0\n"
                         "D: PURIFY 50 0 0 9999\nE: TREND DIFF 20 252\n", 1000)
        self.assertEqual([x.var_num for x in s],
                         [I.VAR_CORRELATION, I.VAR_DELTA_CORRELATION, I.VAR_LOG_PURIFY,
                          I.VAR_PURIFY, I.VAR_TREND_DIFF])
        self.assertEqual(s[0].params[0], 2.0)
        self.assertEqual(s[1].params[1], 1.0)
        self.assertEqual(s[2].params[0], 3.0)        # PURIFY lookback is at least 3
        self.assertEqual(s[3].params[3], 500.0)

    def test_purify_needs_a_predictor(self):
        with self.assertRaisesRegex(ScriptError, "PURIFY cannot have all lookbacks zero"):
            parse_script("A: LOG PURIFY 126 0 0 0\n", 1000)

    def test_invalid_keyword(self):
        with self.assertRaisesRegex(ScriptError, r"Invalid variable \(CORREL 20\)"):
            parse_script("A: CORREL 20\n", 1000)


class TestMerge(unittest.TestCase):

    @staticmethod
    def mkt(dates, base):
        c = np.asarray([base + i for i in range(len(dates))], dtype=float)
        return Market.from_arrays(dates, c, c + 1, c - 1, c, np.zeros_like(c))

    def test_common_dates(self):
        p = merge_pair(self.mkt([1, 2, 4, 5, 7, 9], 10), self.mkt([2, 3, 4, 7, 8, 9, 10], 100))
        np.testing.assert_array_equal(p.date, [2, 4, 7, 9])
        np.testing.assert_array_equal(p.market1.close, [11, 12, 14, 15])
        np.testing.assert_array_equal(p.market2.close, [100, 102, 103, 105])

    def test_no_common_dates(self):
        with self.assertRaisesRegex(MarketDataError, "no common dates"):
            merge_pair(self.mkt([1, 2], 10), self.mkt([3, 4], 10))


class TestNumerics(unittest.TestCase):

    def test_spearman_with_ties(self):
        rng = np.random.default_rng(5)
        a = rng.integers(0, 6, 40).astype(float)
        b = a + rng.integers(0, 4, 40)

        def ranks(v):
            return pd.Series(v).rank(method="average").to_numpy()
        expect = np.corrcoef(ranks(a), ranks(b))[0, 1]
        got = I.spearman(40, a, b, np.empty(40), np.empty(40))
        self.assertAlmostEqual(got, expect, places=10)

    def test_svd_least_squares(self):
        rng = np.random.default_rng(7)
        rows, cols = 30, 4
        a = rng.normal(size=(rows, cols))
        b = rng.normal(size=rows)
        u, w, v, work, coefs = (np.empty(rows * cols), np.empty(cols), np.empty(cols * cols),
                                np.empty(cols), np.empty(cols))
        flat = a.ravel().copy()
        svdcmp(flat, rows, cols, u, w, v, work, np.empty(1))
        np.testing.assert_array_equal(flat, a.ravel())                  # 'a' is kept
        np.testing.assert_allclose(np.sort(w), np.sort(np.linalg.svd(a, compute_uv=False)),
                                   rtol=1e-12)
        backsub(1.e-7, rows, cols, u, w, v, b, work, coefs)
        np.testing.assert_allclose(coefs, np.linalg.lstsq(a, b, rcond=None)[0], rtol=1e-10)

    def test_purify_with_too_short_lookback_has_no_values(self):
        m = read_market(str(AAPL))
        r = I.comp_var(I.VAR_LOG_PURIFY, 3.0, 5.0, 5.0, 5.0, m.high, m.low, m.close,
                       m.high, m.low, m.close)
        self.assertEqual(r.n_done, 0)         # 4 columns > 3 rows: the C++ SVD refuses
        self.assertTrue((r.values == 0).all())


if __name__ == "__main__":
    unittest.main()
