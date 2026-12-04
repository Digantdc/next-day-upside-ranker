"""LANE_VAL: validator's own re-implementation of the X6 champion (no code imported from code/).

X6 = XGBoost regressor (hist, depth 4, eta 0.03, min_child_weight 200, subsample 0.8, colsample_bytree 0.8, max_bin 64,
<= 300 rounds, early stopping patience 30 on the last 10% of training dates with a 1-session purge) on within-date
percentile ranks (t2 population of the date) of the S + A feature blocks; target y_co_x clipped +-0.2; t2 rows train.
"""
import os, json, time, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from val_common import P, DS, SCR, ACC, log, rank_within

FD = json.load(open(os.path.join(P, "results", "feature_dictionary.json")))
FEATS = [k for k, v in FD.items() if v.get("block") == "S"] + [k for k, v in FD.items() if v.get("block") == "A"]
LATE = ["r_1d", "clv_1d", "oc_1d", "range_pct_1d", "vol_z_1d"]   # features most exposed to the last 20 minutes
PARAMS = {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "max_depth": 4, "eta": 0.03,
          "min_child_weight": 200, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 64, "nthread": 6}
ROUNDS, PATIENCE = 300, 30
BATCHED = False   # set True by callers that need the lower-memory feed
AUXC = ["t2", "t10", "delisted", "dv20", "close", "y_co", "y_cc", "y_oc", "y_oo", "y_co_x", "y_cc_x", "hit3", "hit3_co"]


def build(include_acceptance=False, late_lag=True, date_max_excl=None):
    """Ranked S+A matrix for t2 rows (sorted by date) + aux arrays. Acceptance rows only when explicitly asked."""
    t0 = time.time()
    filt = None if include_acceptance else [("date", "<", ACC)]
    if date_max_excl is not None:
        filt = [("date", "<", pd.Timestamp(date_max_excl))]
        assert pd.Timestamp(date_max_excl) <= ACC
    rd = lambda cols: pq.read_table(DS, columns=cols, filters=filt)
    base = rd(["date", "symbol"] + AUXC).to_pandas()
    if not include_acceptance:
        assert base.date.max() < ACC
    symcat = pd.Categorical(base.pop("symbol"))      # keep symbols as codes (memory)
    n_all = len(base)
    dates = base.date.to_numpy()
    assert (np.diff(dates.astype("int64")) >= 0).all(), "dataset not date-sorted"
    cal, dall = np.unique(dates, return_inverse=True)
    t2 = base.t2.to_numpy() == 1
    pop = np.flatnonzero(t2)
    di = dall[pop]
    log(f"build: rows {n_all:,}, t2 rows {len(pop):,}, sessions {len(cal)}, last {str(cal[-1])[:10]}")
    # previous / next session row of the same symbol (consecutive sessions only)
    sym_codes = symcat.codes.astype(np.int64)
    o = np.lexsort((dall, sym_codes))
    same = (sym_codes[o][1:] == sym_codes[o][:-1]) & (dall[o][1:] - dall[o][:-1] == 1)
    prev = np.full(n_all, -1, np.int64); nxt = np.full(n_all, -1, np.int64)
    prev[o[1:][same]] = o[:-1][same]
    nxt[o[:-1][same]] = o[1:][same]
    X = np.empty((len(pop), len(FEATS)), np.float32)
    XL = np.empty((len(pop), len(LATE)), np.float32) if late_lag else None
    for j, c in enumerate(FEATS):
        v = rd([c]).column(0).to_numpy(zero_copy_only=False).astype(np.float64)
        X[:, j] = rank_within(di, v[pop], pct=True).astype(np.float32)
        if late_lag and c in LATE:
            lv = np.where(prev[pop] >= 0, v[np.maximum(prev[pop], 0)], np.nan)
            XL[:, LATE.index(c)] = rank_within(di, lv, pct=True).astype(np.float32)
    aux = {"di": di, "date": dates[pop], "symbol": pd.Categorical.from_codes(symcat.codes[pop], symcat.categories)}
    for c in AUXC:
        aux[c] = base[c].to_numpy()[pop]
    yx = base.y_co_x.to_numpy()
    yco = base.y_co.to_numpy()
    nx = nxt[pop]
    aux["y_co_x_next"] = np.where(nx >= 0, yx[np.maximum(nx, 0)], np.nan)   # label one session later (t+1 -> t+2)
    aux["y_co_next"] = np.where(nx >= 0, yco[np.maximum(nx, 0)], np.nan)
    aux["is_last_bar"] = (nxt[pop] < 0) & ~np.isfinite(aux["y_co"])
    del base
    gc.collect()
    log(f"build done in {time.time() - t0:.0f}s; X {X.shape}")
    return X, XL, aux, pd.DatetimeIndex(cal)


def bounds(aux, cal, test_first, test_last, purge=1):
    """Rows for fit / validation / test. Train = t2 rows with label dated <= cal[i0 - 1 - purge]; validation = last
    10% of training dates; 1-session purge between fit and validation (as pre-registered)."""
    di = aux["di"]
    i0 = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(test_first)), side="left"))
    i1 = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(test_last)), side="right")) - 1
    last_train = i0 - 1 - purge
    return i0, i1, last_train


def split_rows(aux, label, i0, i1, last_train):
    di = aux["di"]
    lab_ok = np.isfinite(label)
    tr = np.flatnonzero((di <= last_train) & lab_ok)
    trd = np.unique(di[tr])
    nval = int(round(0.1 * len(trd)))
    val_first = trd[len(trd) - nval]
    fit_last = trd[len(trd) - nval - 2]
    fit = tr[di[tr] <= fit_last]
    val = tr[di[tr] >= val_first]
    test = np.flatnonzero((di >= i0) & (di <= i1))
    return fit, val, test, {"train_dates": int(len(trd)), "val_dates": nval, "fit_last_di": int(fit_last),
                            "val_first_di": int(val_first), "last_train_di": int(last_train),
                            "fit_rows": int(len(fit)), "val_rows": int(len(val)), "test_rows": int(len(test))}


def fit(X, y, fit_rows, val_rows, seed):
    import xgboost as xgb
    ycl = np.clip(y, -0.2, 0.2).astype(np.float32)
    # rows are date-sorted and contiguous; slicing keeps memory low
    class It(xgb.DataIter):            # batched feed: avoids a full in-memory copy of the fit rows
        def __init__(self, rows, batch=400_000):
            self.rows, self.batch, self.i = rows, batch, 0
            super().__init__()

        def next(self, input_data):
            if self.i >= len(self.rows):
                return 0
            r = self.rows[self.i:self.i + self.batch]
            input_data(data=X[r], label=ycl[r])
            self.i += self.batch
            return 1

        def reset(self):
            self.i = 0

    def mat(rows, ref=None):
        if not BATCHED:
            return xgb.QuantileDMatrix(X[rows], label=ycl[rows], max_bin=64, nthread=6, ref=ref)
        return xgb.QuantileDMatrix(It(rows), max_bin=64, nthread=6, ref=ref)
    t0 = time.time()
    dfit = mat(fit_rows)
    dval = mat(val_rows, ref=dfit)
    bst = xgb.train(dict(PARAMS, seed=seed), dfit, num_boost_round=ROUNDS, evals=[(dval, "val")],
                    early_stopping_rounds=PATIENCE, verbose_eval=False)
    info = {"seed": seed, "best_iteration": int(bst.best_iteration), "best_score": float(bst.best_score),
            "seconds": round(time.time() - t0, 1)}
    del dfit, dval
    gc.collect()
    return bst, info


def predict(bst, Xs, batch=400_000):
    out = np.empty(len(Xs), np.float32)
    for i in range(0, len(Xs), batch):
        out[i:i + batch] = bst.inplace_predict(np.ascontiguousarray(Xs[i:i + batch]),
                                               iteration_range=(0, bst.best_iteration + 1))
    return out
