"""M-023 shadow path: feature equivalence, the ET guard, settlement arithmetic, the no-network dry run.
Run: python3 -m pytest -q tests/test_shadow.py   (no network; ~40 s, reads local parquet files only)."""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import features_m023 as FM  # noqa: E402
import score_shadow as SS  # noqa: E402
import settle_shadow as ST  # noqa: E402

UTC = dt.timezone.utc


def _utc(y, m, d, hh, mm):
    return dt.datetime(y, m, d, hh, mm, tzinfo=UTC)


class TestETGuard(unittest.TestCase):
    def test_edt_and_est_slots(self):
        # 03:35 SGT = 19:35 UTC (EDT) -> 15:35 ET inside; the 04:35 SGT slot = 16:35 ET outside
        self.assertTrue(SS.in_window(_utc(2026, 10, 6, 19, 35)))
        self.assertFalse(SS.in_window(_utc(2026, 10, 6, 20, 35)))
        # after the 2026-11-01 DST change: 04:35 SGT = 20:35 UTC = 15:35 EST inside; 03:35 SGT = 14:35 EST outside
        self.assertTrue(SS.in_window(_utc(2026, 11, 3, 20, 35)))
        self.assertFalse(SS.in_window(_utc(2026, 11, 3, 19, 35)))

    def test_bounds_inclusive(self):
        self.assertTrue(SS.in_window(_utc(2026, 10, 6, 19, 20)))      # 15:20 EDT
        self.assertTrue(SS.in_window(_utc(2026, 10, 6, 19, 52)))      # 15:52 EDT
        self.assertFalse(SS.in_window(_utc(2026, 10, 6, 19, 19)))
        self.assertFalse(SS.in_window(_utc(2026, 10, 6, 19, 53)))

    def test_weekend_and_holiday(self):
        self.assertFalse(SS.in_window(_utc(2026, 10, 10, 19, 35)))    # Saturday
        self.assertFalse(SS.in_window(_utc(2026, 11, 26, 20, 35)))    # Thanksgiving
        self.assertFalse(SS.in_window(_utc(2026, 12, 25, 20, 35)))    # Christmas

    def test_sessions(self):
        self.assertEqual(SS.prev_session("2026-11-27"), dt.date(2026, 11, 25))
        self.assertEqual(SS.next_session("2026-11-25"), dt.date(2026, 11, 27))
        self.assertEqual(SS.next_session("2026-10-09"), dt.date(2026, 10, 12))
        self.assertEqual(SS.prev_session("2026-09-08"), dt.date(2026, 9, 4))    # Labor Day


class TestScannerParse(unittest.TestCase):
    def test_parse_bar(self):
        t = int(dt.datetime(2026, 10, 6, 13, 30, tzinfo=UTC).timestamp())       # 09:30 ET session open
        b = SS.parse_bar({"close": 10.0, "open": None, "high": 10.5, "low": None, "volume": None, "time": t,
                          "timezone": "America/New_York", "update_mode": "delayed_streaming_900",
                          "current_session": "market"})
        self.assertEqual(b["session_date"], dt.date(2026, 10, 6))
        self.assertEqual((b["open"], b["high"], b["low"], b["volume"]), (10.0, 10.5, 10.0, 0.0))
        self.assertIsNone(SS.parse_bar({"close": None, "time": t}))
        self.assertEqual(SS.feed_delay_s("delayed_streaming_900"), 900)


class TestFeatures(unittest.TestCase):
    def test_simple_features_match_hand_formulas(self):
        rng = np.random.default_rng(1)
        nd, ns = 330, 30
        C = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (nd, ns)), axis=0))
        O = C * (1 + rng.normal(0, 0.005, (nd, ns)))
        H = np.maximum(O, C) * 1.01
        L = np.minimum(O, C) * 0.99
        V = rng.uniform(5e5, 2e6, (nd, ns))
        dates = pd.bdate_range("2025-01-01", periods=nd)
        rows = [{"symbol": f"S{j:02d}", "date": dates[i], "open": O[i, j], "high": H[i, j], "low": L[i, j],
                 "close": C[i, j], "volume": V[i, j]} for i in range(nd) for j in range(ns)]
        P = FM.make_panel(pd.DataFrame(rows), {}, {f"S{j:02d}": 100 for j in range(ns)})
        f = FM.compute_sa(P).set_index("symbol")
        j = 7
        s = f.loc[f"S{j:02d}"]
        self.assertAlmostEqual(float(s.r_1d), C[-1, j] / C[-2, j] - 1, places=6)
        self.assertAlmostEqual(float(s.gap_1d), O[-1, j] / C[-2, j] - 1, places=6)
        self.assertAlmostEqual(float(s.clv_1d), (C[-1, j] - L[-1, j]) / (H[-1, j] - L[-1, j]), places=6)
        vp = V[-21:-1, j]
        self.assertAlmostEqual(float(s.vol_z_1d), (V[-1, j] - vp.mean()) / vp.std(ddof=1), places=4)
        self.assertAlmostEqual(float(s.r_252d), C[-1, j] / C[-253, j] - 1, places=5)
        self.assertEqual(float(s.hist_days), 100 + nd)
        self.assertEqual(list(f.columns[-len(FM.SA_FEATS):]), FM.SA_FEATS)

    def test_equivalence_report(self):
        """The 3-date proof (code/check_features_m023.py) passed: builder mode bit-exact, every other residual explained."""
        r = json.load(open(os.path.join(ROOT, "results", "shadow", "feature_equivalence.json")))
        self.assertTrue(r["pass_builder_strict"])
        self.assertTrue(r["pass"])
        for d, modes in r["results"].items():
            self.assertEqual(modes["builder"]["max_rel_diff"], 0.0, d)
            for m in ("t_end", "window"):
                self.assertEqual(modes[m]["unexplained"], 0, (d, m))
                self.assertLessEqual(modes[m]["n_mismatch_values"], 5, (d, m))

    def test_window_recompute_one_date(self):
        """Live recomputation (production window, 321 sessions) of the first equivalence date vs the dataset."""
        import check_features_m023 as CK
        d = json.load(open(os.path.join(ROOT, "results", "shadow", "feature_equivalence.json")))["dates"][0]
        P = CK.load_growth_panel()
        res = CK.equivalence([d], P, modes=("window",))[d]["window"]
        self.assertTrue(res["pass_explained"])
        self.assertLessEqual(res["n_mismatch_values"], 5)
        self.assertEqual(res["t2_mismatch"], 0)


class TestSettleArithmetic(unittest.TestCase):
    def _toy(self):
        syms = [f"N{i}" for i in range(30)]
        rng = np.random.default_rng(3)
        close_t = rng.uniform(10, 50, 30)
        y_co = np.linspace(-0.05, 0.09, 30)
        snap = pd.DataFrame({"symbol": syms, "t10": [True] * 25 + [False] * 5, "snap_close": close_t * 1.001,
                             "x6": y_co + rng.normal(0, 0.01, 30), "b3": rng.normal(size=30), "b4": rng.normal(size=30),
                             "b6": rng.normal(size=30)})
        bars_t = pd.DataFrame({"symbol": syms, "open": close_t, "close": close_t})
        bars_t1 = pd.DataFrame({"symbol": syms, "open": close_t * (1 + y_co), "close": close_t * (1 + y_co + 0.01)})
        return snap, bars_t, bars_t1, y_co

    def test_frame_and_books(self):
        snap, bt, b1, y_co = self._toy()
        f = ST.settle_frame(snap, bt, b1)
        np.testing.assert_allclose(f.y_co, y_co, atol=1e-12)
        np.testing.assert_allclose(f.gap_bp, 10.0, atol=1e-6)                    # snapshot 0.1% above the close
        u_co, _ = ST.universe_means(f)
        self.assertAlmostEqual(u_co, y_co[:25].mean(), places=12)               # t10 names only
        top = [{"symbol": f"N{i}", "rank": k + 1, "score": 0.0, "snapshot_price": 1.0} for k, i in enumerate(range(29, 9, -1))]
        picks = {"x6_top20": top, "b3_top10": top[:10], "b4_top10": top[:10], "b6_top10": top[:10]}
        daily, ledger = ST.books_for_day(f, picks)
        raw10 = y_co[20:30].mean()
        self.assertAlmostEqual(daily["x6_top10_raw_co"], raw10, places=12)
        self.assertAlmostEqual(daily["x6_top10_ex_co"], raw10 - u_co, places=12)
        self.assertAlmostEqual(daily["x6_top10_net20"], raw10 - u_co - 0.0020, places=12)
        self.assertAlmostEqual(daily["x6_top10_net40"], raw10 - u_co - 0.0040, places=12)
        self.assertAlmostEqual(daily["x6_top10_hit3_co"], float(np.mean(y_co[20:30] >= 0.03)), places=12)
        self.assertAlmostEqual(daily["x6_top10_hit3"], float(np.mean(y_co[20:30] + 0.01 >= 0.03)), places=12)
        self.assertEqual(len(ledger), 50)                                        # 20 X6 + 3 x 10 benchmark rows
        self.assertAlmostEqual(ST.spearman(f.x6[f.t10], f.y_co[f.t10]),
                               pd.Series(f.x6[:25]).corr(pd.Series(y_co[:25]), method="spearman"), places=12)

    def test_nw_t(self):
        x = np.r_[np.ones(30) * 0.01, np.ones(30) * 0.03]
        self.assertTrue(ST.nw_t(x) > 0)
        self.assertTrue(np.isnan(ST.nw_t(np.ones(10))))

    def test_monitor_triggers(self):
        tmp = tempfile.mkdtemp()
        try:
            n = 61
            dates = pd.DatetimeIndex([pd.Timestamp(d) for d in pd.bdate_range("2026-01-05", periods=n * 2)
                                      if SS.is_session(d)][:n])
            base = {c: 0.0 for c in ("u_co", "u_cc")}
            rows = []
            for i, d in enumerate(dates):
                r = dict(base, date=d, ic_x6=0.03 + 0.001 * np.sin(i), ic_b3=0.0, ic_b4=0.0, ic_b6=0.0,
                         overlap_top10_close=0.7, gap_abs_bp_mean_t10=5.0, gap_abs_bp_mean_x6top10=8.0,
                         x6_rank_rho_snap_vs_close_t10=0.9, close_scored_top10_ex_co=0.0)
                for c in ST.LATE:
                    r[f"rho_{c}_snap_vs_close"] = 0.9
                for b in ("x6_top5", "x6_top10", "x6_top20", "b6_top5", "b6_top10", "b3_top5", "b3_top10", "b4_top10"):
                    for k, v in (("ex_co", 0.0010), ("raw_co", 0.0010), ("net20", -0.0010), ("net40", -0.0030),
                                 ("hit3", 0.2), ("hit3_co", 0.1)):
                        r[f"{b}_{k}"] = v
                rows.append(r)
            daily = pd.DataFrame(rows)
            now = dt.datetime.combine(dates[-1].date(), dt.time(23, 30), tzinfo=UTC)   # 19:30 ET, before t+1
            m = ST.monitor(daily, tmp, now)
            self.assertEqual(m["verdict"], "RED")                                # net40 -30 bp < -10 bp after 61 sessions
            self.assertTrue(any("net (40 bp)" in s for s in m["reasons"]))
            daily2 = daily.copy()
            for c in [c for c in daily2 if c.endswith("_net40")]:
                daily2[c] = 0.0
            m2 = ST.monitor(daily2, tmp, now)
            self.assertNotEqual(m2["verdict"], "RED")
            daily3 = daily2.tail(10).copy()
            daily3.loc[daily3.index[-1], "overlap_top10_close"] = 0.4
            m3 = ST.monitor(daily3, tmp, now)
            self.assertEqual(m3["verdict"], "AMBER")                             # overlap 40% < 50%; RED not armed
            self.assertIn("red_note", m3)
        finally:
            shutil.rmtree(tmp)


class TestDryRunNoNetwork(unittest.TestCase):
    def test_dry_run_writes_picks_without_network(self):
        out = tempfile.mkdtemp()
        orig = urllib.request.urlopen

        def boom(*a, **k):
            raise AssertionError("network used in --dry-run")
        urllib.request.urlopen = boom
        status_before = open(SS.STATUS).read() if os.path.exists(SS.STATUS) else None
        try:
            rc = SS.main(["--dry-run", "--asof", "2026-09-03", "--out-dir", out])
            self.assertEqual(rc, 0)
            p = json.load(open(os.path.join(out, "picks_2026-09-03.json")))
            self.assertTrue(p["dry_run"])
            self.assertEqual(p["line"], "SHADOW — NOT FIT — no orders")
            self.assertEqual(len(p["x6_top20"]), 20)
            self.assertEqual(len(p["b6_top10"]), 10)
            snap = pd.read_parquet(os.path.join(out, "snap_2026-09-03.parquet"))
            self.assertTrue(snap.t2.all() and snap.dry_run.all())
            self.assertTrue(set(FM.SA_FEATS) <= set(snap.columns))
        finally:
            urllib.request.urlopen = orig
            shutil.rmtree(out)
            if status_before is not None:                                        # keep the live job's status file
                open(SS.STATUS, "w").write(status_before)


if __name__ == "__main__":
    unittest.main()
