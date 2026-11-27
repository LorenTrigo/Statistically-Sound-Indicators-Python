"""Tests for the Python port of SINGLE.

Run from the project root (the folder holding pysingle/ and tests/):
    python -m unittest -v tests.test_pysingle
    python -m unittest tests.test_pysingle.TestAgainstCpp.test_demo_outvars   (one test)
(pytest, if installed, also discovers these.)

The reference files in tests/data were produced by the original C++ SINGLE.exe
(built from C_PROGRAMS/Single/*.CPP with MSVC, see reference/build.bat) on
OEX_FutRet.csv (a copy is in tests/data) converted with reference/csv_to_masters.py.
"""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import pysingle
from pysingle import cli, indicators as I
from pysingle.market import MarketDataError, parse_masters_text
from pysingle.script import ScriptError, c_atof, parse_script

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
CSV = DATA / "OEX_FutRet.csv"          # copies of DATA_SINGLE's files, so moving
DEMO_SCRIPT = DATA / "SINGLE_DEMO.TXT"  # or re-downloading them does not break the tests
EXTRA_SCRIPT = DATA / "EXTRA_SCRIPT.TXT"


def _text(path):
    """File contents with CRLF normalized (the C++ wrote in Windows text mode)."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode()


def _cpp_table(stdout_path):
    """The lines SINGLE printed, without the final key-press prompt."""
    lines = _text(stdout_path).split("\n")
    return [ln for ln in lines if "Press any key" not in ln and ln != ""]


class TestAgainstCpp(unittest.TestCase):
    """End-to-end: the CLI on the CSV must reproduce the C++ output exactly."""

    def _run_cli(self, script):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "OUTVARS.TXT")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([str(CSV), str(script), "-o", out])
            self.assertEqual(rc, 0, buf.getvalue())
            return _text(out), [ln for ln in buf.getvalue().split("\n") if ln != ""]

    def _check(self, script, ref_outvars, ref_stdout):
        outvars, printed = self._run_cli(script)
        expected = _text(ref_outvars)
        if outvars != expected:
            self.fail(self._first_difference(outvars, expected))
        self.assertEqual(printed, _cpp_table(ref_stdout))

    @staticmethod
    def _first_difference(got, want):
        g, w = got.split("\n"), want.split("\n")
        header = w[0].split()
        for i, (a, b) in enumerate(zip(g, w)):
            if a != b:
                fa, fb = a.split(), b.split()
                for j, (x, y) in enumerate(zip(fa, fb)):
                    if x != y:
                        return (f"OUTVARS differs at line {i + 1}, column "
                                f"{header[j] if j < len(header) else j}: {x} vs C++ {y}")
                return f"OUTVARS line {i + 1} differs"
        return f"OUTVARS has {len(g)} lines, C++ has {len(w)}"

    def test_demo_outvars(self):
        self._check(DEMO_SCRIPT, DATA / "ref_demo_OUTVARS.TXT", DATA / "ref_demo_stdout.txt")

    def test_extra_outvars(self):
        self._check(EXTRA_SCRIPT, DATA / "ref_extra_OUTVARS.TXT", DATA / "ref_extra_stdout.txt")


class TestLibrary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.script = DEMO_SCRIPT.read_text()
        cls.res = pysingle.compute(str(CSV), cls.script)

    def test_outvars_frame_matches_reference(self):
        ref = pd.read_csv(DATA / "ref_demo_OUTVARS.TXT", sep=r"\s+")
        got = self.res.outvars
        self.assertEqual(list(got.columns), list(ref.columns[1:]))
        self.assertEqual(len(got), len(ref))
        np.testing.assert_array_equal(
            got.index.strftime("%Y%m%d").astype(int), ref["Date"].to_numpy())
        # The reference is printed to 5 decimals
        np.testing.assert_allclose(got.to_numpy(), ref.iloc[:, 1:].to_numpy(),
                                   rtol=0, atol=5.0001e-6)

    def test_dataframe_and_text_inputs_agree_with_csv(self):
        df = pd.read_csv(CSV, float_precision="round_trip", parse_dates=["Date"])
        from_df = pysingle.compute(df, self.script)
        pd.testing.assert_frame_equal(from_df.values, self.res.values, check_exact=True)

        lines = [f"{d.strftime('%Y%m%d')} {o!r} {h!r} {l!r} {c!r} {v!r}"
                 for d, o, h, l, c, v in zip(df.Date, df.Open, df.High, df.Low,
                                             df.Close, df.Volume.astype(float))]
        mkt = parse_masters_text("\n".join(lines) + "\n")
        from_txt = pysingle.compute(mkt, self.script)
        pd.testing.assert_frame_equal(from_txt.values, self.res.values, check_exact=True)

    def test_summary_and_front_bad(self):
        s = self.res.summary
        self.assertEqual(len(s), 38)
        self.assertEqual(s.loc["RSI_20", "n_cases"], 7539)
        self.assertEqual(s.loc["RSI_20", "first_date"], 19900206)
        # OUTVARS starts where the slowest variable (DT_RSI_2_20) becomes valid
        self.assertEqual(self.res.front_bad, len(self.res.market) - 7288)
        self.assertEqual(self.res.first_valid["DT_RSI_2_20"], self.res.front_bad)


class TestScriptParser(unittest.TestCase):
    N = 1000  # nprices: most upper bounds are nprices/2 = 500

    def parse(self, text):
        return parse_script(text, self.N)

    def test_basic_and_case_and_colon(self):
        specs = self.parse("rsi_20: rsi 20\nX  ADX 14\nY : PPO 1 2 3\n")
        self.assertEqual([s.name for s in specs], ["RSI_20", "X", "Y"])
        self.assertEqual(specs[0].var_num, I.VAR_RSI)
        self.assertEqual(specs[0].params[0], 20.0)
        self.assertEqual(specs[2].params[:3], (1.0, 2.0, 3.0))

    def test_clamping(self):
        s = self.parse("A: RSI 1\nB: RSI 99999\nC: STOCHASTIC 14 7\nD: REACTIVITY 5 99\n")
        self.assertEqual(s[0].params[0], 2.0)
        self.assertEqual(s[1].params[0], 500.0)
        self.assertEqual(s[2].params[1], 2.0)
        self.assertEqual(s[3].params[1], 32.0)

    def test_missing_and_garbage_params_use_lower_bound(self):
        s = self.parse("A: MA DIFFERENCE 10\nB: RSI abc\nC: RSI 20abc\n")
        self.assertEqual(s[0].params[:3], (10.0, 1.0, 0.0))
        self.assertEqual(s[1].params[0], 2.0)
        self.assertEqual(s[2].params[0], 20.0)

    def test_detrended_rsi_long_length_adjusted(self):
        s = self.parse("A: DETRENDED RSI 5 3 20\n")
        self.assertEqual(s[0].params[:3], (5.0, 6.0, 20.0))

    def test_comments(self):
        s = self.parse("; header comment\nA: RSI 20 ; trailing\n")
        self.assertEqual(len(s), 1)
        with self.assertRaisesRegex(ScriptError, r"Invalid variable \(\)"):
            self.parse("   ; indented comment is NOT skipped by the C++\nA: RSI 20\n")

    def test_empty_line_ends_script(self):
        s = self.parse("A: RSI 20\n\nB: RSI 30\n")
        self.assertEqual([x.name for x in s], ["A"])

    def test_errors(self):
        with self.assertRaisesRegex(ScriptError, "User name A duplicated in line 2"):
            self.parse("A: RSI 20\nA: RSI 30\n")
        with self.assertRaisesRegex(ScriptError, "User name longer than 15 characters in line 1"):
            self.parse("ABCDEFGHIJKLMNOP: RSI 20\n")
        self.parse("ABCDEFGHIJKLMNO: RSI 20\n")  # exactly 15 is fine
        with self.assertRaisesRegex(ScriptError, r"Invalid variable \(FOO 20\)"):
            self.parse("A: FOO 20\n")

    def test_keyword_prefix_order(self):
        # "STOCHASTIC" is tested before "STOCHRSI"; "RSI" matches any RSI-prefixed word
        s = self.parse("A: STOCHRSI 14 14 10\nB: RSIX 20\n")
        self.assertEqual(s[0].var_num, I.VAR_STOCHASTIC_RSI)
        self.assertEqual(s[1].var_num, I.VAR_RSI)

    def test_c_atof(self):
        self.assertEqual(c_atof("  12.5e1xyz"), 125.0)
        self.assertEqual(c_atof("-.5"), -0.5)
        self.assertEqual(c_atof("abc"), 0.0)
        self.assertEqual(c_atof("0x10"), 16.0)


class TestMarketText(unittest.TestCase):

    def test_parses_delimiters_and_missing_volume(self):
        m = parse_masters_text("20200101 1,2\t0.5  1.5\n20200102 1.5 2 1 2 300\n")
        np.testing.assert_array_equal(m.date, [20200101, 20200102])
        np.testing.assert_array_equal(m.volume, [0.0, 300.0])
        np.testing.assert_array_equal(m.close, [1.5, 2.0])

    def test_empty_line_ends_file(self):
        m = parse_masters_text("20200101 1 2 0.5 1.5\n\n20200102 1 2 0.5 1.5\n")
        self.assertEqual(len(m), 1)

    def test_errors(self):
        with self.assertRaisesRegex(MarketDataError, "Invalid date reading line 2"):
            parse_masters_text("20200101 1 2 0.5 1.5\n2020-01-02 1 2 0.5 1.5\n", "f")
        with self.assertRaisesRegex(MarketDataError, "Invalid open/high/low/close reading line 1"):
            parse_masters_text("20200101 1 2 1.2 1.1\n", "f")


class TestFtiParameterError(unittest.TestCase):

    def test_bad_fti_parameters(self):
        rng = np.random.default_rng(1)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
        df = pd.DataFrame({"Date": pd.bdate_range("2000-01-03", periods=400),
                           "Open": close, "High": close * 1.01, "Low": close * 0.99,
                           "Close": close, "Volume": 1000.0})
        # max_period (40) > 2 * half_length (12): the C++ reports an error
        res = pysingle.compute(df, "BAD: FTI LOWPASS 50 12 10 40\nOK: RSI 10\n")
        self.assertEqual(res.summary.loc["BAD", "n_cases"], 0)
        self.assertEqual(len(res.outvars), 0)
        self.assertTrue(res.warnings and "Bad FTI parameters" in res.warnings[0])


if __name__ == "__main__":
    unittest.main()
