"""M-023 harness invariants (no network). Run: python3 -m pytest -q tests/test_m023.py"""
import json, os, sys, unittest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import wf_m023 as W  # noqa: E402


class TestHelpers(unittest.TestCase):
    def test_daily_ic_signs(self):
        rng = np.random.default_rng(0)
        di = np.repeat(np.arange(5), 50)
        x = rng.random(250)
        self.assertTrue(np.allclose(W.daily_ic(di, 5, x, x), 1.0))
        self.assertTrue(np.allclose(W.daily_ic(di, 5, x, -x), -1.0))

    def test_top_ranks_n_per_date_and_ties(self):
        di = np.repeat(np.arange(3), 30)
        score = np.zeros(90)                      # all tied: the pseudo-random key decides, deterministically
        sym = np.tile(np.arange(30), 3)
        tk = W.tie_key(sym, di)
        o1, r1 = W.top_ranks(score, di, tk)
        o2, r2 = W.top_ranks(score, di, tk)
        self.assertTrue(np.array_equal(o1, o2))
        self.assertEqual(int((r1 < 10).sum()), 30)
        score[5] = 1.0                            # a strictly higher score always ranks first on its date
        o, r = W.top_ranks(score, di, tk)
        self.assertEqual(int(o[(r == 0) & (di[o] == 0)][0]), 5)

    def test_boot_ci_contains_mean(self):
        x = np.random.default_rng(1).normal(0.001, 0.01, 500)
        est, lo, hi = W.Boot(500, 3).ci(x)
        self.assertLess(lo, est)
        self.assertLess(est, hi)


@unittest.skipUnless(os.path.exists(W.CACHE_JSON) and os.path.exists(W.CACHE_AUX), "harness cache not built")
class TestFolds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.aux, cls.meta = W.load_data()

    def test_no_acceptance_window_rows(self):
        self.assertLess(self.meta["udates"].max(), W.ACCEPT_START)

    def test_purge_and_ordering(self):
        di, ud = self.aux["di"], self.meta["udates"]
        self.assertTrue(np.all(np.diff(di) >= 0))
        for y in W.YEARS:
            fb = W.fold_bounds(self.aux, self.meta, y)
            first_test = int(np.searchsorted(ud, pd.Timestamp(fb["test_first"])))
            self.assertEqual(ud[first_test].year, y)
            self.assertLessEqual(int(di[fb["ntr"] - 1]), first_test - 2)          # 1-session purge before the test year
            self.assertLessEqual(int(di[fb["nfit"] - 1]) + 2, int(di[fb["va"]]))   # 1-session purge before validation
            self.assertEqual(fb["te_a"], fb["ntr"] + int((di[fb["ntr"]:fb["te_a"]]).size))
            self.assertTrue(np.all(ud[di[fb["te_a"]:fb["te_b"]]].year == y))


if __name__ == "__main__":
    unittest.main()
