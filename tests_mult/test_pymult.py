"""Tests for the Python port of MULT.

Run from the project root (the folder holding pymult/, pysingle/ and tests_mult/):
    python -m unittest -v tests_mult.test_pymult
    python -m unittest tests_mult.test_pymult.TestAgainstCpp.test_demo2_outvars   (one test)

The reference files in tests_mult/data were produced by the original C++
MULT.exe (built from C_PROGRAMS/Mult/*.CPP with MSVC, see reference_mult/build.bat) with
DATA_MULTI/MarketListNames.txt (100 markets):
  ref_demo2_*        DATA_MULTI/MULT_DEMO2.TXT              (C++: 64 s)
  ref_demo100_*      tests_mult/data/MULT_DEMO_100.TXT      (C++: 357 s)
                     = DATA_MULTI/MULT_DEMO.TXT with DELTA COHERENCE 60 -> 100
  ref_demo_abort_*   tests_mult/data/MULT_DEMO_60.TXT (the user's original
                     MULT_DEMO.TXT), which the C++ rejects because a 60-bar
                     lookback is shorter than 100 markets.
The end-to-end tests need DATA_MULTI and take about a minute together.
"""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import pymult
from pymult import cli, indicators as I
from pymult._linalg import evec_rs, invert
from pymult.markets import merge, parse_market_list
from pymult.script import LookbackError, ScriptError, parse_script
from pysingle.market import Market, MarketDataError, parse_masters_text

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
DATA_MULTI = ROOT / "DATA_MULTI"
LIST = r"DATA_MULTI\MarketListNames.txt"      # paths inside are relative to ROOT
HAVE_DATA = (DATA_MULTI / "MarketListNames.txt").exists()


def _text(path):
    """File contents with CRLF normalized (the C++ wrote in Windows text mode)."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode()


def _cpp_lines(stdout_path):
    """The lines MULT printed, without the key-press prompts and blank lines."""
    out = []
    for ln in _text(stdout_path).split("\n"):
        ln = ln.replace("  Press any key...", "")
        if ln and ln != "Press any key...":
            out.append(ln)
    return out


def _run_cli(args):
    buf = io.StringIO()
    with contextlib.chdir(ROOT), contextlib.redirect_stdout(buf):
        rc = cli.main(args)
    return rc, [ln for ln in buf.getvalue().split("\n") if ln != ""]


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


@unittest.skipUnless(HAVE_DATA, "DATA_MULTI not found in the project root")
class TestAgainstCpp(unittest.TestCase):
    """End-to-end: the CLI must reproduce MULT.exe's OUTVARS.TXT byte for byte,
    and its console table line for line."""

    def _check(self, script, tag):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "OUTVARS.TXT")
            rc, printed = _run_cli([LIST, str(script), "-o", out])
            self.assertEqual(rc, 0, "\n".join(printed[-5:]))
            got = _text(out)
        want = _text(DATA / f"ref_{tag}_OUTVARS.TXT")
        if got != want:
            self.fail(_first_difference(got, want))
        self.assertEqual(printed, _cpp_lines(DATA / f"ref_{tag}_stdout.txt"))

    def test_demo2_outvars(self):
        self._check(DATA_MULTI / "MULT_DEMO2.TXT", "demo2")

    def test_demo100_outvars(self):
        self._check(DATA / "MULT_DEMO_100.TXT", "demo100")

    def test_short_lookback_aborts_like_cpp(self):
        """MULT_DEMO_60.TXT (DELTA COHERENCE 60, 100 markets): the C++ aborts."""
        cpp = _cpp_lines(DATA / "ref_demo_abort_stdout.txt")
        cpp_msg = cpp[cpp.index("DELTA COHERENCE requires lookback at least the number "
                                "of markets"):]
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "OUTVARS.TXT")
            rc, printed = _run_cli([LIST, str(DATA / "MULT_DEMO_60.TXT"), "-o", out])
            self.assertFalse(os.path.exists(out))
        self.assertEqual(rc, 1)
        self.assertEqual(printed[-len(cpp_msg):], cpp_msg)
        # The market-reading part of the console output matches too
        n = cpp.index("VarNum      Variable  N cases    First date   Last date          Mean"
                      "       Minimum       Maximum    IQ Range     Rng/IQR  Rel Entropy")
        self.assertEqual(printed[:n + 1], cpp[:n + 1])


@unittest.skipUnless(HAVE_DATA, "DATA_MULTI not found in the project root")
class TestLibrary(unittest.TestCase):
    NAMES = ["AAPL", "MSFT", "AMZN", "JPM", "XOM", "PG", "KO", "PFE", "INTC", "CSCO",
             "WMT", "T"]
    SCRIPT = ("TR: TREND RANK 20 50\nCM: CMMA MEDIAN 10 50\nAR: ABS RATIO 40 0.2\n"
              "CO: COHERENCE 30\nMA: MAHAL 40 3\nJR: JANUS FRACTILE RS 30 3\n"
              "JC: JANUS CMA OOS 30\nJD: JANUS DOM 30 0\n")

    @classmethod
    def setUpClass(cls):
        names = [n for n in cls.NAMES if (DATA_MULTI / f"{n}.txt").exists()]
        cls.paths = {n: str(DATA_MULTI / f"{n}.txt") for n in names}
        cls.res = pymult.compute(cls.paths, cls.SCRIPT)

    def test_list_file_and_dict_inputs_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            lst = Path(tmp) / "list.txt"
            lst.write_text("".join(p + "\n" for p in self.paths.values()))
            from_list = pymult.compute(str(lst), self.SCRIPT)
        pd.testing.assert_frame_equal(from_list.values, self.res.values, check_exact=True)
        self.assertEqual(from_list.merged.names, list(self.paths))

    def test_cache_does_not_change_results(self):
        mg = self.res.merged
        for spec in self.res.specs:
            r = I.comp_var(spec.var_num, *spec.params, mg.high, mg.low, mg.close)
            np.testing.assert_array_equal(r.values, self.res.values[spec.name].to_numpy())

    def test_front_bad_and_summary(self):
        s = self.res.summary
        self.assertEqual(s.loc["MA", "first_date"], int(self.res.merged.date[40]))
        self.assertEqual(self.res.first_valid["TR"], 50)
        self.assertEqual(self.res.front_bad, max(self.res.first_valid.values()))
        self.assertEqual(len(self.res.outvars), self.res.merged.n_cases - self.res.front_bad)


class TestScriptParser(unittest.TestCase):
    N, M = 1000, 20   # n_cases (upper bounds 500), n_markets

    def parse(self, text):
        return parse_script(text, self.N, self.M)

    def test_keywords_and_bounds(self):
        s = self.parse("A: TREND RANK 20 9999\nB: JANUS FRACTILE RS 50 999\n"
                       "C: JANUS DOM 50 -3\nD: ABS SHIFT 60 5 100 10\nE: COHERENCE 25\n"
                       "F: DELTA COHERENCE 30 5\n")
        self.assertEqual(s[0].var_num, I.VAR_TREND_RANK)
        self.assertEqual(s[0].params[:2], (20.0, 500.0))
        self.assertEqual(s[1].params[1], 20.0)        # market number clamped to n_markets
        self.assertEqual(s[2].params[1], 0.0)         # 0 = the index
        self.assertEqual(s[3].params, (60.0, 1.0, 100.0, 10.0))
        self.assertEqual(s[4].var_num, I.VAR_COHERENCE)
        self.assertEqual(s[5].var_num, I.VAR_DELTA_COHERENCE)

    def test_lookback_checks(self):
        with self.assertRaisesRegex(LookbackError,
                                    "MAHAL requires lookback at least 10 greater than"):
            self.parse("A: MAHAL 29 5\n")
        self.parse("A: MAHAL 30 5\n")
        with self.assertRaisesRegex(LookbackError, "^JANUS requires lookback at least"):
            self.parse("A: JANUS RS PS 19\n")
        self.parse("A: JANUS RS PS 20\n")
        with self.assertRaisesRegex(LookbackError, "^ABS SHIFT requires"):
            self.parse("A: ABS SHIFT 10 0.2 20 5\n")
        self.assertTrue(issubclass(LookbackError, ScriptError))

    def test_shared_line_rules(self):
        s = self.parse("; comment\ncoh: coherence 25 ; trailing\n\nX: COHERENCE 30\n")
        self.assertEqual([x.name for x in s], ["COH"])
        with self.assertRaisesRegex(ScriptError, r"Invalid variable \(TREND 20\)"):
            self.parse("A: TREND 20\n")


class TestMarketList(unittest.TestCase):

    def test_names(self):
        e = parse_market_list(".\\DATA\\AAPL.txt\nC:\\x\\MSFT.TXT  junk\nIBM.csv\n")
        self.assertEqual(e, [(".\\DATA\\AAPL.txt", "AAPL"), ("C:\\x\\MSFT.TXT", "MSFT"),
                             ("IBM.csv", "IBM")])
        # '-' is not a legal file-name character: the name is cut to "BRK", which
        # has no extension, so the C++ rejects it
        with self.assertRaisesRegex(MarketDataError, r"Market file name \(BRK\) is not legal"):
            parse_market_list("BRK-B.txt\n")

    def test_limits(self):
        parse_market_list("ABCDEFGHIJKLMN.txt\n")                     # 14 characters
        with self.assertRaisesRegex(MarketDataError, r"Market name \(ABCDEFGHIJKLMNO\) is too long"):
            parse_market_list("ABCDEFGHIJKLMNO.txt\n")
        with self.assertRaisesRegex(MarketDataError, "Cannot read market list file"):
            parse_market_list("\nAAPL.txt\n")
        self.assertEqual(len(parse_market_list("A.txt\n\nB.txt\n")), 1)


class TestMerge(unittest.TestCase):

    @staticmethod
    def mkt(dates, base):
        c = np.asarray([base + i for i in range(len(dates))], dtype=float)
        return Market.from_arrays(dates, c, c + 1, c - 1, c, np.zeros_like(c))

    def test_keeps_common_dates_only(self):
        a = self.mkt([1, 2, 3, 5, 6, 8], 10)
        b = self.mkt([2, 3, 4, 5, 8, 9], 100)
        c = self.mkt([0, 2, 3, 5, 7, 8], 1000)
        mg = merge(["A", "B", "C"], [a, b, c])
        np.testing.assert_array_equal(mg.date, [2, 3, 5, 8])
        np.testing.assert_array_equal(mg.close[0], [11, 12, 13, 15])
        np.testing.assert_array_equal(mg.close[1], [100, 101, 103, 104])
        np.testing.assert_array_equal(mg.close[2], [1001, 1002, 1003, 1005])

    def test_no_common_dates(self):
        with self.assertRaisesRegex(MarketDataError, "no common dates"):
            merge(["A", "B"], [self.mkt([1, 2], 10), self.mkt([3, 4], 10)])


class TestLinalg(unittest.TestCase):

    def test_invert_and_eigenvalues(self):
        rng = np.random.default_rng(3)
        n = 12
        x = rng.normal(size=(n, n))
        a = x @ x.T + n * np.eye(n)
        flat = a.ravel().copy()
        inv = np.empty(n * n)
        ok = invert(n, flat, inv, np.empty(1), np.empty(n * n + 2 * n),
                    np.empty(n, dtype=np.int64))
        self.assertEqual(ok, 0)
        np.testing.assert_allclose(inv.reshape(n, n) @ a, np.eye(n), atol=1e-12)

        evals = np.empty(n)
        evec_rs(flat, n, 0, np.empty(n * n), evals, np.empty(n))
        np.testing.assert_allclose(evals, np.sort(np.linalg.eigvalsh(a))[::-1], rtol=1e-12)
        self.assertTrue(np.all(np.diff(evals) <= 0))

    def test_singular(self):
        n = 3
        a = np.array([1.0, 2, 3, 2, 4, 6, 1, 1, 1])
        self.assertEqual(invert(n, a, np.empty(9), np.empty(1), np.empty(15),
                                np.empty(3, dtype=np.int64)), 1)


class TestFastLineParser(unittest.TestCase):
    """Odd lines go through the character-level reader and give C atof results."""

    def test_odd_lines(self):
        m = parse_masters_text("20200101 1,2\t0.5  1.5\n"            # fast, no volume
                               "20200102 1.5 2 1 2 300 extra\n"       # trailing text ignored
                               "20200103 1.5x 2 1 2 7\n"              # atof("1.5x") = 1.5
                               "20200104   1e0 2E0 .5 1.  +4\n")      # exponents, signs
        np.testing.assert_array_equal(m.open, [1.0, 1.5, 1.5, 1.0])
        np.testing.assert_array_equal(m.volume, [0.0, 300.0, 7.0, 4.0])
        np.testing.assert_array_equal(m.close, [1.5, 2.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
