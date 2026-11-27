"""Tests for pymisc, the ports of C_PROGRAMS/MISC/PART.CPP and BREAK_MEAN.CPP.

The ref_* files in tests_misc/data were written by reference_misc/build/harness.exe,
which #includes the unchanged MISC sources and links Masters' own U_test,
qsortdsi (C_PROGRAMS/Single) and fast_unif/unifrand_fast (C_PROGRAMS/ROC);
see reference_misc/build.bat and harness.cpp.

    python -m unittest -v tests_misc.test_pymisc
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymisc  # noqa: E402
from pymisc.break_mean import _shuffle_rows  # noqa: E402
from pyroc._rand import fast_unif, new_state  # noqa: E402
from pysingle._numerics import u_test  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


def read_data(name):
    return pd.read_csv(DATA / name, sep=r"\s+", float_precision="round_trip")


def ref_lines(name):
    return (DATA / name).read_text().splitlines()


class TestPartitionAgainstCpp(unittest.TestCase):
    def test_all_files_and_bin_counts(self):
        for f in ["NOTIES", "TIES", "HEAVY", "FEW", "NEAR"]:
            x = read_data(f"PART_{f}.TXT")["X"].to_numpy()
            for k in [1, 3, 10, 37, 100, 2000]:
                with self.subTest(file=f, npart=k):
                    lines = ref_lines(f"ref_part_{f}_{k}.txt")
                    npart = int(lines[0].split()[1])
                    bnds = [float(v) for v in lines[1:1 + npart]]
                    bins = [int(v) for v in lines[1 + npart:]]
                    got_n, got_b, got_bins = pymisc.partition(x, k)
                    self.assertEqual(got_n, npart)
                    self.assertEqual(got_b.tolist(), bnds)
                    self.assertEqual(got_bins.tolist(), bins)


class TestPartitionProperties(unittest.TestCase):
    def test_one_bin_per_distinct_value(self):
        x = np.array([3.0, 1.0, 2.0, 1.0, 3.0, 3.0, 2.0])
        n, b, bins = pymisc.partition(x, 10)
        self.assertEqual(n, 3)
        self.assertEqual(b.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(bins.tolist(), [2, 0, 1, 0, 2, 2, 1])

    def test_equal_sizes_without_ties(self):
        x = np.random.default_rng(1).normal(size=103)
        n, b, bins = pymisc.partition(x, 10)
        self.assertEqual(n, 10)
        sizes = np.bincount(bins)
        self.assertLessEqual(sizes.max() - sizes.min(), 1)
        for i in range(10):   # bins hold consecutive value ranges, bounded by bnds
            self.assertTrue(np.all(x[bins == i] <= b[i]))

    def test_ties_never_split(self):
        x = np.round(np.random.default_rng(2).normal(size=500), 1)
        n, b, bins = pymisc.partition(x, 7)
        for v in np.unique(x):
            self.assertEqual(len(set(bins[x == v])), 1)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            pymisc.partition([], 3)
        with self.assertRaises(ValueError):
            pymisc.partition([1.0, 2.0], 0)


class TestHelpers(unittest.TestCase):
    def test_fast_unif_park_miller(self):
        # The minimal standard generator: seed 1 gives 16807, and the
        # 10000th value from seed 1 is 1043618065 (Park and Miller, 1988).
        seed = 1
        u, seed = fast_unif(seed)
        self.assertEqual(seed, 16807)
        for _ in range(9999):
            u, seed = fast_unif(seed)
        self.assertEqual(seed, 1043618065)

    def test_u_test_simple(self):
        x1 = np.array([1.0, 2.0, 3.0])
        x2 = np.array([4.0, 5.0, 6.0])
        U, z = u_test(3, x1, 3, x2, np.empty(6, dtype=np.int64), np.empty(6))
        self.assertEqual(U, 9.0)    # every x2 exceeds every x1
        self.assertLess(z, 0)       # z = (n1*n2/2 - U) / sd
        self.assertAlmostEqual(z, -4.5 / np.sqrt(9 * 7 / 12.0))


class TestCriteriaAgainstCpp(unittest.TestCase):
    """compute_break_mean / compute_break_mean_corr, compared to 17 digits."""

    @classmethod
    def setUpClass(cls):
        cls.df = read_data("BREAK.TXT")

    def check(self, ref, rows):
        for line, (irep, crit, ibreak) in zip(ref_lines(ref), rows):
            r, c, b = line.split()
            self.assertEqual((int(r), float(c), int(b)), (irep, crit, ibreak), ref)

    def test_multiple_comparisons(self):
        for col in range(5):
            x = self.df.iloc[:, col].to_numpy()
            idx = np.arange(len(x), dtype=np.int64)
            state = new_state(1)
            rows = []
            for irep in range(21):
                if irep:
                    _shuffle_rows(idx, state)
                c, b = pymisc.compute_break_mean(x, 10, 80, 20, idx if irep else None)
                rows.append((irep, c, b))
            self.check(f"ref_crit_mult_{col}.txt", rows)

    def test_serial_correlation(self):
        for col in range(5):
            x = self.df.iloc[:, col].to_numpy()
            self.check(f"ref_crit_corr_{col}.txt",
                       [(i, *pymisc.compute_break_mean_corr(x, 10, 80, 3, i)) for i in range(21)])
            self.check(f"ref_crit_lag0_{col}.txt",
                       [(i, *pymisc.compute_break_mean_corr(x, 1, 5, 0, i)) for i in range(6)])


class TestReportAgainstCpp(unittest.TestCase):
    """The whole break_mean() report, byte for byte."""

    def check(self, ref, data, *args):
        res = pymisc.break_mean(read_data(data), *args)
        self.assertEqual(res.report.splitlines(), ref_lines(ref))
        return res

    def test_multiple_comparisons(self):
        res = self.check("ref_break_mult.txt", "BREAK.TXT", 10, 60, 10, True, 50)
        self.assertEqual(res.table.index[0], "SHIFT60")
        self.assertEqual(res.nrecent[res.names.index("SHIFT60")], 58)

    def test_serial_correlation(self):
        self.check("ref_break_corr.txt", "BREAK.TXT", 10, 60, 2, False, 50)

    def test_no_mcpt(self):
        res = self.check("ref_break_nomcpt.txt", "BREAK.TXT", 10, 80, 20, True, 1)
        self.assertIsNone(res.p_solo)

    def test_indicators(self):
        self.check("ref_break_outvars_mult.txt", "BREAK_OUTVARS.TXT", 20, 100, 10, True, 20)
        self.check("ref_break_outvars_corr.txt", "BREAK_OUTVARS.TXT", 20, 100, 3, False, 20)

    def test_single_predictor(self):
        res = self.check("ref_break_single.txt", "PART_TIES.TXT", 5, 50, 10, True, 100)
        self.assertIsNone(res.p_unbiased)

    def test_bad_input(self):
        x = np.arange(100.0)
        with self.assertRaises(ValueError):
            pymisc.break_mean(x, 0, 10, 5)
        with self.assertRaises(ValueError):
            pymisc.break_mean(x, 20, 10, 5)
        with self.assertRaises(ValueError):
            pymisc.break_mean(x, 10, 95, 10)   # no older cases left
        with self.assertRaises(ValueError):
            pymisc.break_mean(x, 10, 100, 2, mult_vs_dep=False)


if __name__ == "__main__":
    unittest.main()
