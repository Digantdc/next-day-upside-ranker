"""LANE_FEAT tests (no network): dataset_v2 invariants, harness feature sets, store/cache agreement, pairwise Spearman."""
import json
import os
import sys
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
DS2 = os.path.join(ROOT, "data", "dataset_v2.parquet")
BASE = os.path.join(ROOT, "data", "dataset_m023.parquet")


@unittest.skipUnless(os.path.exists(DS2) and os.path.exists(BASE), "dataset_v2 not built")
class TestDatasetV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = pq.ParquetFile(DS2)
        cls.rg = cls.pf.num_row_groups // 2                     # one mid-panel row group
        cls.df = cls.pf.read_row_group(cls.rg).to_pandas()
        cls.d2 = {k: v for k, v in json.load(open(os.path.join(ROOT, "results", "feature_dictionary_v2.json"))).items()
                  if not k.startswith("_")}

    def test_rows_and_base_columns_unchanged(self):
        bp = pq.ParquetFile(BASE)
        self.assertEqual(self.pf.metadata.num_rows, bp.metadata.num_rows)
        self.assertEqual(self.pf.num_row_groups, bp.num_row_groups)
        b = bp.read_row_group(self.rg, columns=["date", "r_1d", "y_co", "t2"]).to_pandas()
        for c in ("date", "r_1d", "y_co", "t2"):
            self.assertTrue(b[c].equals(self.df[c]), c)

    def test_new_columns_float32_and_documented(self):
        self.assertEqual(len(self.d2), 86)
        for c, v in self.d2.items():
            self.assertEqual(str(self.df[c].dtype), "float32", c)
            for k in ("block", "definition", "availability_lag", "expected_sign", "where_else_used", "kind"):
                self.assertIn(k, v, (c, k))

    def test_internal_invariants(self):
        d = self.df
        ok = d.d_sma50.notna()
        self.assertTrue(((d.d_sma50[ok].abs() <= 0.5).astype("float32") == d.near_sma50[ok]).all())
        ms = d.ma_stack.dropna()                                  # +-2 / 0 only when two SMAs are exactly equal (rare ties)
        self.assertTrue(set(np.unique(ms)) <= {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0})
        self.assertLess(ms.isin([-2.0, 0.0, 2.0]).mean(), 1e-3)
        self.assertTrue((d.tom >= d.mend).all())
        okc = d.ins_nbuy30.notna()
        self.assertTrue(((d.ins_nbuy30[okc] >= 3).astype("float32") == d.ins_cluster[okc]).all())
        nz = d.pead_ear1.notna() & (d.pead_ear1 != 0)
        self.assertTrue((d.pead_ear1[nz] == d.pead_ear2[nz]).all() and (d.pead_ear2[nz] == d.pead_ear3[nz]).all())
        self.assertTrue(d.on_pos21.dropna().between(0, 1).all() and d.rs_rating.dropna().between(0, 1).all())
        # date-level columns are constant within a date
        for c in [k for k, v in self.d2.items() if v["kind"] == "date"]:
            self.assertTrue((d.groupby("date")[c].nunique(dropna=False) <= 1).all(), c)
        # EVT columns are NaN wherever the base E block marks no coverage (covered rows are NaN only when the
        # reaction-session return itself is missing, e.g. no prior bar)
        unc = d.earn_covered == 0
        self.assertTrue(d.pead_ear1[unc].isna().all())
        self.assertLess(d.pead_ear1[~unc].isna().mean(), 1e-3)


class TestHarness(unittest.TestCase):
    def test_feature_sets(self):
        import wf_m023 as W
        import wf_v2 as V
        meta = {"blocks": W.feature_blocks()}
        if not os.path.exists(os.path.join(ROOT, "results", "feature_dictionary_v2.json")):
            self.skipTest("dictionary missing")
        C = V.configs(meta)
        x6 = C["X6"]["feats"]
        self.assertEqual(len(x6), 53)
        for f in V.FAMS:
            self.assertEqual(C[f"X7_{f}"]["feats"][:53], x6)
        for k, drop in V.KO_SETS.items():
            self.assertTrue(set(drop) <= set(x6), k)
            self.assertEqual(len(C[k]["feats"]), 53 - len(drop))
            self.assertEqual(C[k]["folds"], [2021, 2023, 2025])
        if "X8" in C:
            self.assertEqual(C["X8"]["seeds"], [1, 2, 3])
            self.assertEqual(C["X8_cc"]["label"], "y_cc_x")
            self.assertEqual(len(set(C["X8"]["feats"])), len(C["X8"]["feats"]))

    @unittest.skipUnless(os.path.exists(os.path.join(ROOT, "data", "wf_v2_cache.json")), "v2 cache not built")
    def test_store_matches_original_cache(self):
        import wf_m023 as W
        import wf_v2 as V
        meta = json.load(open(W.CACHE_JSON))
        st = V.Store(meta)
        Xo = np.load(W.CACHE_X, mmap_mode="r")
        a, b = 1_000_000, 1_000_500
        names = ["r_1d", "atr_pct14", "dow", "on_pos21"]
        blk = st.block(a, b, names)
        for k in range(3):
            np.testing.assert_array_equal(blk[:, k], np.asarray(Xo[a:b, meta["feats"].index(names[k])]))
        self.assertTrue(np.nanmax(blk[:, 3]) <= 1.0)


class TestSpearman(unittest.TestCase):
    def test_pairwise_matches_pandas_without_missing(self):
        import feature_audit as FA
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3000, 4))
        x[:, 1] += x[:, 0]
        r = FA.spearman_pairwise(x.astype(np.float32))
        ref = pd.DataFrame(x).corr(method="spearman").to_numpy()
        np.testing.assert_allclose(r, ref, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
