#!/usr/bin/env python3
"""M-023 next-day upside ranker: walk-forward harness (SPEC v0.2 §3, pre-registered).

Folds: test years 2017..2025; train = all t2 rows dated <= (first test session - 2 sessions) (1-session purge), expanding
from 2016-01-04; early stopping on the last 10% of training dates (purged by 1 session), <= 300 rounds, patience 30.
Rows dated >= 2026-01-01 are never loaded (row groups are selected by their date statistics; the dataset writer keeps
row groups inside one calendar year). Transform: within-date percentile rank over t2 rows (NaN stays NaN); R block raw.
Evaluation on t10 rows only.

Usage:
  python3 code/wf_m023.py                 full run: folds (checkpointed; finished folds are skipped) + report + WF_DONE
  python3 code/wf_m023.py --time-one      time one X1 fit on the 2020 fold (writes state/wf_timing.json)
  python3 code/wf_m023.py --bench-only    B0-B6 on 2017-2025 + probe reproduction check (state/bench_check.json)
  python3 code/wf_m023.py --report-only   rebuild walkforward_m023.json + WF_REPORT.md from results/preds/
"""
import argparse, gc, json, math, os, statistics, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "data", "dataset_m023.parquet")
DS_META = os.path.join(ROOT, "results", "dataset_meta.json")
CACHE_X = os.path.join(ROOT, "data", "wf_X_m023.npy")
CACHE_AUX = os.path.join(ROOT, "data", "wf_aux_m023.npz")
CACHE_JSON = os.path.join(ROOT, "data", "wf_cache_m023.json")
PRED_DIR = os.path.join(ROOT, "results", "preds")
FOLD_DIR = os.path.join(ROOT, "state", "folds")
EXPLOG = os.path.join(ROOT, "experiments.log")
OUT_JSON = os.path.join(ROOT, "results", "walkforward_m023.json")
OUT_MD = os.path.join(ROOT, "results", "WF_REPORT.md")
PROBE_JSON = os.path.join(ROOT, "probe", "probe_results.json")
ACCEPT_START = pd.Timestamp("2026-01-01")
YEARS = list(range(2017, 2026))
NS = (3, 5, 10, 20)
COSTS = (0.0010, 0.0020, 0.0040)
NBOOT, BLOCK = 1000, 21
NTHREAD = 6
CACHE_VERSION = 3
MIN_IC_NAMES = 20
HIT = 0.03

XGB_BASE = {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "max_depth": 4, "eta": 0.03,
            "min_child_weight": 200, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 64, "nthread": NTHREAD}
RIDGE_DROP = ["r_1d_vs_mkt", "r_5d_vs_mkt", "r_3d", "rvol_63", "park_vol_21", "idio_vol_63", "range_pct_5", "min_ret_21"]
CONFIGS = {
    "B0": {"kind": "bench", "desc": "random (seeded uniform score)"},
    "B1": {"kind": "bench", "desc": "atr_pct14"},
    "B2": {"kind": "bench", "desc": "-r_1d"},
    "B3": {"kind": "bench", "desc": "-clv_1d"},
    "B4": {"kind": "bench", "desc": "r_12_1"},
    "B5": {"kind": "bench", "desc": "compA = mean within-date t10 pct rank(-r_1d, vol_z_1d, -clv_1d)"},
    "B6": {"kind": "bench", "desc": "compB = mean within-date t10 pct rank(-r_5d, atr_pct14)"},
    "L1": {"kind": "ridge", "desc": "ridge alpha 10 on standardised ranks, 45 S+A features (NaN rank -> 0.5), y_co_x clipped +-0.2",
           "alpha": 10.0, "blocks": "SA", "drop": RIDGE_DROP, "label": "y_co_x"},
    "X1": {"kind": "xgb", "desc": "XGB regressor y_co_x clip +-0.2, depth 4, S+A+R+E, 3 seeds averaged", "blocks": "SARE",
           "label": "y_co_x", "seeds": [1, 2, 3], "params": {}},
    "X2": {"kind": "xgb", "desc": "X1 with max_depth 6 (1 seed)", "blocks": "SARE", "label": "y_co_x", "seeds": [1],
           "params": {"max_depth": 6}},
    "X3": {"kind": "xgb", "desc": "X1 params, binary:logistic on hit3_co (1 seed)", "blocks": "SARE", "label": "hit3_co",
           "seeds": [1], "params": {"objective": "binary:logistic", "eval_metric": "logloss"}},
    "X4": {"kind": "xgb", "desc": "X1 trained on y_cc_x clip +-0.2 (1 seed)", "blocks": "SARE", "label": "y_cc_x", "seeds": [1],
           "params": {}},
    "X5": {"kind": "xgb", "desc": "X1 without the E block: S+A+R (1 seed)", "blocks": "SAR", "label": "y_co_x", "seeds": [1],
           "params": {}},
    "X6": {"kind": "xgb", "desc": "X1 on S+A only (no R, no E) (1 seed)", "blocks": "SA", "label": "y_co_x", "seeds": [1],
           "params": {}},
}
SIMPLICITY = ["B1", "B2", "B3", "B4", "B5", "B6", "L1", "X6", "X5", "X3", "X4", "X1", "X2"]   # B0 is a control, not a candidate
BENCH_RAW = ["r_1d", "r_5d", "clv_1d", "vol_z_1d", "atr_pct14", "r_12_1"]
LABELS = ["y_co", "y_cc", "y_oc", "y_oo", "y_co_x", "y_cc_x", "hit3", "hit3_co"]

T0 = time.time()
def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {m}", flush=True)

def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9

def explog(config, params, seed, note=""):
    cmd = "python3 code/wf_m023.py " + " ".join(sys.argv[1:])
    with open(EXPLOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | config={config} | params={json.dumps(params, sort_keys=True)} | "
                f"seed={seed} | cmd={cmd.strip()} | {note}\n")

# ================================================================================================= data
def feature_blocks():
    m = json.load(open(DS_META))
    return m["model_feature_blocks"]

def ds_stamp():
    st = os.stat(DS)
    return f"{st.st_size}-{int(st.st_mtime)}-v{CACHE_VERSION}"

def build_cache():
    """Read every t2 row dated < 2026-01-01 (row groups selected by statistics), rank features within date, save mmap cache."""
    blocks = feature_blocks()
    feats = blocks["S"] + blocks["A"] + blocks["R"] + blocks["E"]
    rblock = set(blocks["R"])
    pf = pq.ParquetFile(DS)
    names = pf.schema_arrow.names
    jd = names.index("date")
    rgs = []
    for i in range(pf.num_row_groups):
        st = pf.metadata.row_group(i).column(jd).statistics
        if pd.Timestamp(st.max) < ACCEPT_START:
            rgs.append(i)
        elif pd.Timestamp(st.min) < ACCEPT_START:
            raise RuntimeError(f"row group {i} straddles 2026-01-01; rebuild the dataset")
    log(f"row groups {len(rgs)}/{pf.num_row_groups} selected (all dated < {ACCEPT_START.date()})")
    def col(c):
        return pf.read_row_groups(rgs, columns=[c]).column(c).to_numpy()
    dates = col("date")
    assert dates.max() < np.datetime64(ACCEPT_START), "a 2026 row was loaded"
    t2 = col("t2").astype(bool)
    y_co = col("y_co")
    pop = np.flatnonzero(t2)                                   # ranking population: all t2 rows of the date
    keep = np.isfinite(y_co[pop])                              # training / evaluation rows: label present
    rows = pop[keep]
    udates, di_pop = np.unique(dates[pop], return_inverse=True)
    di = di_pop[keep].astype(np.int32)
    sym = pf.read_row_groups(rgs, columns=["symbol"]).column("symbol").to_pandas()
    sym_cat = pd.Categorical(sym)
    sym_codes = np.asarray(sym_cat.codes)[rows].astype(np.int32)
    sym_names = list(sym_cat.categories)
    del sym, sym_cat
    N, F = len(rows), len(feats)
    log(f"t2 rows {len(pop):,}; with label {N:,}; dates {len(udates)}; features {F}")
    X = np.lib.format.open_memmap(CACHE_X + ".tmp", mode="w+", dtype=np.float32, shape=(N, F))
    for j, c in enumerate(feats):
        v = col(c)[pop]
        if c in rblock:
            X[:, j] = v[keep]
        else:
            r = pd.Series(v).groupby(di_pop, sort=False).rank(method="average", pct=True).to_numpy(np.float32)
            X[:, j] = r[keep]
        if j % 10 == 0:
            log(f"  ranked {j + 1}/{F} ({c})")
    X.flush()
    del X
    aux = {"di": di, "sym": sym_codes, "t10": col("t10").astype(bool)[rows], "earn_covered": col("earn_covered")[rows],
           "delisted": col("delisted").astype(np.int8)[rows]}
    for c in LABELS + BENCH_RAW:
        aux[c] = col(c)[rows]
    np.savez(CACHE_AUX + ".tmp.npz", **aux)
    os.replace(CACHE_X + ".tmp", CACHE_X)
    os.replace(CACHE_AUX + ".tmp.npz", CACHE_AUX)
    json.dump({"stamp": ds_stamp(), "feats": feats, "blocks": blocks, "udates": [str(d)[:10] for d in udates],
               "sym_names": sym_names, "N": N, "F": F}, open(CACHE_JSON, "w"))
    log(f"cache written: {CACHE_X} ({N:,} x {F}), peak rss {rss_gb():.1f} GB")

def load_data():
    ok = os.path.exists(CACHE_JSON) and os.path.exists(CACHE_X) and os.path.exists(CACHE_AUX)
    if ok:
        meta = json.load(open(CACHE_JSON))
        ok = meta.get("stamp") == ds_stamp()
    if not ok:
        build_cache()
        meta = json.load(open(CACHE_JSON))
    X = np.load(CACHE_X, mmap_mode="r")
    aux = dict(np.load(CACHE_AUX))
    meta["udates"] = pd.to_datetime(meta["udates"])
    assert meta["udates"].max() < ACCEPT_START
    return X, aux, meta

# ================================================================================================= stats helpers
def within_rank(di, x, pct=False):
    return pd.Series(x).groupby(di, sort=False).rank(method="average", pct=pct).to_numpy(np.float64)

def daily_ic(di, nd, x, y):
    m = np.isfinite(x) & np.isfinite(y)
    d = di[m]
    rx, ry = within_rank(d, x[m]), within_rank(d, y[m])
    n = np.bincount(d, minlength=nd).astype(np.float64)
    sx, sy = np.bincount(d, rx, nd), np.bincount(d, ry, nd)
    sxx, syy, sxy = np.bincount(d, rx * rx, nd), np.bincount(d, ry * ry, nd), np.bincount(d, rx * ry, nd)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
    ic[(n < MIN_IC_NAMES) | ~np.isfinite(ic)] = np.nan
    return ic

def nw_t(x, L=5):
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 20:
        return float("nan")
    e = x - x.mean()
    lrv = e @ e / T
    for l in range(1, L + 1):
        lrv += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T
    return float(x.mean() / math.sqrt(lrv / T))

class Boot:
    """Moving-block bootstrap over dates (block 21, 1,000 resamples); one fixed index set per date set."""
    def __init__(self, n, seed):
        rng = np.random.default_rng(seed)
        b = max(1, min(BLOCK, n))
        nb = -(-n // b)
        st = rng.integers(0, n - b + 1, size=(NBOOT, nb))
        self.idx = (st[:, :, None] + np.arange(b)).reshape(NBOOT, -1)[:, :n]

    def dist(self, x):
        ok = np.isfinite(x)
        S, N = np.where(ok, x, 0.0), ok.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            est = S.sum() / N.sum() if N.sum() > 0 else np.nan
            bs = S[self.idx].sum(1) / N[self.idx].sum(1)
        return est, bs[np.isfinite(bs)]

    def ci(self, x):
        est, bs = self.dist(x)
        if len(bs) < 50:
            return [float(est), None, None]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return [float(est), float(lo), float(hi)]

    def ptest(self, x):
        est, bs = self.dist(x)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        return {"mean": float(est), "lo": float(lo), "hi": float(hi), "p": float(max(p, 1 / NBOOT))}

def tie_key(sym, di):
    x = sym.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + di.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(29)
    return x

def top_ranks(score, di, tk):
    """Rows with a finite score ordered by (date, -score, tie key); returns (row index, within-date rank 0..)."""
    idx = np.flatnonzero(np.isfinite(score))
    order = idx[np.lexsort((tk[idx], -score[idx], di[idx]))]
    ds = di[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ds)) + 1]
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    keep = rank < max(NS)
    return order[keep], rank[keep]

# ================================================================================================= benchmarks
def bench_scores(rows, aux, di_local):
    """B0..B6 for the given row indices (t2 rows of a test year); composites rank within t10 rows of the date."""
    out = {}
    rng = np.random.default_rng(20261006 + int(di_local.max()))
    out["B0"] = rng.random(len(rows)).astype(np.float64)
    g = lambda c: aux[c][rows].astype(np.float64)
    out["B1"] = g("atr_pct14")
    out["B2"] = -g("r_1d")
    out["B3"] = -g("clv_1d")
    out["B4"] = g("r_12_1")
    t10 = aux["t10"][rows]
    for name, parts in (("B5", [("r_1d", -1), ("vol_z_1d", 1), ("clv_1d", -1)]), ("B6", [("r_5d", -1), ("atr_pct14", 1)])):
        m = t10.copy()
        for c, _ in parts:
            m &= np.isfinite(g(c))
        acc = np.zeros(int(m.sum()))
        for c, s in parts:
            acc += within_rank(di_local[m], s * g(c)[m], pct=True)
        sc = np.full(len(rows), np.nan)
        sc[m] = acc / len(parts)
        out[name] = sc
    return out

# ================================================================================================= models
def make_iter(X, a, b, cols, y, names, batch=400_000):
    import xgboost as xgb

    class It(xgb.DataIter):
        def __init__(self):
            self._i = a
            super().__init__()

        def next(self, input_data):
            if self._i >= b:
                return 0
            j = min(self._i + batch, b)
            xb = X[self._i:j] if cols is None else X[self._i:j][:, cols]
            input_data(data=np.ascontiguousarray(xb, dtype=np.float32), label=y[self._i:j], feature_names=names)
            self._i = j
            return 1

        def reset(self):
            self._i = a
    return It()

def predict_rows(bst, X, a, b, cols, best_it, batch=500_000):
    out = np.empty(b - a, np.float32)
    for i in range(a, b, batch):
        j = min(i + batch, b)
        xb = X[i:j] if cols is None else X[i:j][:, cols]
        out[i - a:j - a] = bst.inplace_predict(np.ascontiguousarray(xb, dtype=np.float32), iteration_range=(0, best_it + 1))
    return out

def label_for(cfg_label, aux):
    y = aux[cfg_label].astype(np.float32)
    return np.clip(y, -0.2, 0.2) if cfg_label in ("y_co_x", "y_cc_x") else y

def fit_ridge(X, a, b, cols, y, alpha, batch=500_000):
    k = len(cols)
    S1, S2, Sy, Syy, n = np.zeros(k), np.zeros((k, k)), np.zeros(k), 0.0, 0
    ysum = 0.0
    for i in range(a, b, batch):
        j = min(i + batch, b)
        Z = np.asarray(X[i:j][:, cols], dtype=np.float64)
        Z[~np.isfinite(Z)] = 0.5
        yy = y[i:j].astype(np.float64)
        S1 += Z.sum(0); S2 += Z.T @ Z; Sy += Z.T @ yy; ysum += yy.sum(); n += j - i
    mu = S1 / n
    cov = S2 / n - np.outer(mu, mu)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    ybar = ysum / n
    G = cov / np.outer(sd, sd) * n
    rhs = (Sy / n - mu * ybar) / sd * n
    beta = np.linalg.solve(G + alpha * np.eye(k), rhs)
    return {"mu": mu, "sd": sd, "beta": beta, "ybar": ybar}

def predict_ridge(R, X, a, b, cols, batch=500_000):
    out = np.empty(b - a, np.float32)
    for i in range(a, b, batch):
        j = min(i + batch, b)
        Z = np.asarray(X[i:j][:, cols], dtype=np.float64)
        Z[~np.isfinite(Z)] = 0.5
        out[i - a:j - a] = ((Z - R["mu"]) / R["sd"]) @ R["beta"] + R["ybar"]
    return out

def mean_ic_rows(aux, a, b, pred, mask_t10=True):
    di = aux["di"][a:b]
    m = aux["t10"][a:b] if mask_t10 else np.ones(b - a, bool)
    d = di[m] - di[m].min() if m.any() else di[m]
    nd = int(d.max()) + 1 if m.any() else 0
    if nd == 0:
        return float("nan")
    ic = daily_ic(d, nd, pred[m].astype(np.float64), aux["y_co"][a:b][m].astype(np.float64))
    return float(np.nanmean(ic))

def fold_bounds(aux, meta, year):
    di = aux["di"]
    ud = meta["udates"]
    yrs = ud.year.to_numpy()
    tdates = np.flatnonzero(yrs == year)
    i0, i1 = int(tdates[0]), int(tdates[-1])
    last_train = i0 - 2                                           # 1-session purge
    ntr = int(np.searchsorted(di, last_train, side="right"))
    trd = np.unique(di[:ntr])
    nval = int(round(0.1 * len(trd)))
    val_first = trd[len(trd) - nval]
    fit_last = trd[len(trd) - nval - 2]                           # 1-session purge between fit and validation
    nfit = int(np.searchsorted(di, fit_last, side="right"))
    va = int(np.searchsorted(di, val_first, side="left"))
    te_a = int(np.searchsorted(di, i0, side="left"))
    te_b = int(np.searchsorted(di, i1, side="right"))
    return {"year": year, "nfit": nfit, "va": va, "ntr": ntr, "te_a": te_a, "te_b": te_b,
            "train_first": str(ud[trd[0]].date()), "train_last": str(ud[last_train].date()),
            "fit_last": str(ud[fit_last].date()), "val_first": str(ud[val_first].date()),
            "test_first": str(ud[i0].date()), "test_last": str(ud[i1].date()), "train_dates": int(len(trd)),
            "val_dates": nval}

def run_fold(year, X, aux, meta, only=None, timing_only=False):
    import xgboost as xgb
    fb = fold_bounds(aux, meta, year)
    feats = meta["feats"]
    blocks = meta["blocks"]
    colsets = {}
    for bl in ("SARE", "SAR", "SA"):
        names = [f for b_ in bl for f in blocks[b_]]
        colsets[bl] = (None if bl == "SARE" else np.array([feats.index(f) for f in names]), names)
    ridge_names = [f for f in blocks["S"] + blocks["A"] if f not in RIDGE_DROP]
    ridge_cols = np.array([feats.index(f) for f in ridge_names])
    nfit, va, ntr, te_a, te_b = fb["nfit"], fb["va"], fb["ntr"], fb["te_a"], fb["te_b"]
    log(f"fold {year}: fit rows {nfit:,} (to {fb['fit_last']}), val rows {ntr - va:,} ({fb['val_first']}..{fb['train_last']}), "
        f"test rows {te_b - te_a:,} ({fb['test_first']}..{fb['test_last']})")
    rows = np.arange(te_a, te_b)
    di_t = aux["di"][rows]
    scores = bench_scores(rows, aux, di_t) if not timing_only else {}
    info = {"fold": fb, "models": {}, "importance": {}}
    tm = {}
    # ridge
    if not timing_only and (only is None or "L1" in only):
        t1 = time.time()
        R = fit_ridge(X, 0, ntr, ridge_cols, label_for("y_co_x", aux), CONFIGS["L1"]["alpha"])
        scores["L1"] = predict_ridge(R, X, te_a, te_b, ridge_cols)
        fit_pred = predict_ridge(R, X, 0, ntr, ridge_cols)
        info["models"]["L1"] = {"fit_ic_t10": mean_ic_rows(aux, 0, ntr, fit_pred), "val_ic_t10": None,
                                "test_ic_t10": mean_ic_rows(aux, te_a, te_b, scores["L1"]), "seconds": round(time.time() - t1, 1),
                                "features": ridge_names, "beta": dict(zip(ridge_names, np.round(R["beta"], 6).tolist()))}
        del fit_pred
        log(f"  L1 done ({time.time() - t1:.0f}s) test IC {info['models']['L1']['test_ic_t10']:+.4f}")
    # xgboost, grouped by feature set so each QuantileDMatrix is built once
    order = [("SARE", ["X1", "X2", "X4", "X3"]), ("SAR", ["X5"]), ("SA", ["X6"])]
    if timing_only:
        order = [("SARE", ["X1"])]
    for bl, cfgs in order:
        cfgs = [c for c in cfgs if only is None or c in only]
        if not cfgs:
            continue
        cols, names = colsets[bl]
        t1 = time.time()
        y0 = label_for(CONFIGS[cfgs[0]]["label"], aux)
        dfit = xgb.QuantileDMatrix(make_iter(X, 0, nfit, cols, y0, names), max_bin=64, nthread=NTHREAD)
        dval = xgb.QuantileDMatrix(make_iter(X, va, ntr, cols, y0, names), ref=dfit, max_bin=64, nthread=NTHREAD)
        tm[f"qdm_{bl}"] = round(time.time() - t1, 1)
        log(f"  QuantileDMatrix {bl} built ({tm[f'qdm_{bl}']}s, rss peak {rss_gb():.1f} GB)")
        cur_label = CONFIGS[cfgs[0]]["label"]
        for c in cfgs:
            cfg = CONFIGS[c]
            if cfg["label"] != cur_label:
                yl = label_for(cfg["label"], aux)
                dfit.set_label(yl[:nfit])
                dval.set_label(yl[va:ntr])
                cur_label = cfg["label"]
            preds, mi = [], {"seeds": {}}
            for seed in (cfg["seeds"][:1] if timing_only else cfg["seeds"]):
                t2_ = time.time()
                params = dict(XGB_BASE, **cfg["params"], seed=seed)
                bst = xgb.train(params, dfit, num_boost_round=300, evals=[(dval, "val")], early_stopping_rounds=30,
                                verbose_eval=False)
                bi = int(bst.best_iteration)
                fit_s = round(time.time() - t2_, 1)
                p = predict_rows(bst, X, te_a, te_b, cols, bi)
                preds.append(p)
                sd = {"best_iteration": bi, "best_score": float(bst.best_score), "fit_seconds": fit_s,
                      "test_ic_t10": mean_ic_rows(aux, te_a, te_b, p)}
                if seed == cfg["seeds"][0] and not timing_only:
                    pf_ = predict_rows(bst, X, 0, nfit, cols, bi)
                    pv_ = predict_rows(bst, X, va, ntr, cols, bi)
                    sd["fit_ic_t10"] = mean_ic_rows(aux, 0, nfit, pf_)
                    sd["val_ic_t10"] = mean_ic_rows(aux, va, ntr, pv_)
                    del pf_, pv_
                g = bst.get_score(importance_type="total_gain")
                tot = sum(g.values()) or 1.0
                info["importance"].setdefault(c, []).append({k: v / tot for k, v in g.items()})
                mi["seeds"][seed] = sd
                if c == "X1":
                    scores[f"X1_s{seed}"] = p
                log(f"  {c} seed {seed}: best it {bi}, fit {fit_s}s, test IC {sd['test_ic_t10']:+.4f}"
                    + (f", fit IC {sd.get('fit_ic_t10', float('nan')):+.4f}, val IC {sd.get('val_ic_t10', float('nan')):+.4f}"
                       if "fit_ic_t10" in sd else "") + f", rss peak {rss_gb():.1f} GB")
                del bst
                if timing_only:
                    info["timing"] = {"fit_seconds": fit_s, "best_iteration": bi, "qdm_seconds": tm[f"qdm_{bl}"],
                                      "fit_rows": nfit, "rss_peak_gb": round(rss_gb(), 2)}
                    return info, scores
            scores[c] = np.mean(preds, axis=0)
            mi["test_ic_t10"] = mean_ic_rows(aux, te_a, te_b, scores[c])
            info["models"][c] = mi
        del dfit, dval
        gc.collect()
    info["timings"] = tm
    return info, scores

def save_fold(year, info, scores, aux, meta):
    fb = info["fold"]
    a, b = fb["te_a"], fb["te_b"]
    df = pd.DataFrame({"date": meta["udates"][aux["di"][a:b]], "symbol": np.array(meta["sym_names"])[aux["sym"][a:b]],
                       "sym_code": aux["sym"][a:b], "t10": aux["t10"][a:b].astype(np.int8),
                       "earn_covered": aux["earn_covered"][a:b], "delisted": aux["delisted"][a:b],
                       "atr_pct14": aux["atr_pct14"][a:b]})
    for c in LABELS:
        df[c] = aux[c][a:b]
    for k, v in scores.items():
        df[k] = np.asarray(v, np.float32)
    tmp = os.path.join(PRED_DIR, f"fold_{year}.parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(PRED_DIR, f"fold_{year}.parquet"))
    info["rss_peak_gb"] = round(rss_gb(), 2)
    json.dump(info, open(os.path.join(FOLD_DIR, f"fold_{year}.json"), "w"), indent=1, default=float)

def fold_done(year):
    return os.path.exists(os.path.join(PRED_DIR, f"fold_{year}.parquet")) and \
        os.path.exists(os.path.join(FOLD_DIR, f"fold_{year}.json"))

# ================================================================================================= evaluation
SCORE_COLS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "L1", "X1", "X2", "X3", "X4", "X5", "X6"]

def load_preds():
    fr = []
    for y in YEARS:
        p = os.path.join(PRED_DIR, f"fold_{y}.parquet")
        if os.path.exists(p):
            fr.append(pd.read_parquet(p))
    df = pd.concat(fr, ignore_index=True)
    df = df[df.t10 == 1].sort_values(["date", "sym_code"]).reset_index(drop=True)
    return df

def book_series(df, di, nd, score, tk, aux_rows):
    """Daily series for N in NS of the raw-score top-N book."""
    order, rank = top_ranks(score, di, tk)
    out = {}
    for N in NS:
        pk = order[rank < N]
        dd = di[pk]
        cnt = np.bincount(dd, minlength=nd).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            def dm(v):
                v = np.asarray(v, np.float64)[pk]
                ok = np.isfinite(v)
                return np.bincount(dd[ok], v[ok], nd) / np.bincount(dd[ok], minlength=nd)
            s = {"raw_co": dm(df.y_co), "raw_cc": dm(df.y_cc), "raw_oc": dm(df.y_oc), "raw_oo": dm(df.y_oo),
                 "hit_cc": dm(df.hit3), "hit_co": dm(df.hit3_co), "mhit_cc": dm(aux_rows["mhit_cc"]),
                 "mhit_co": dm(aux_rows["mhit_co"]), "delisted": dm(df.delisted), "uncovered": dm(1 - df.earn_covered)}
        s["ex_co"] = s["raw_co"] - aux_rows["U_co"]
        s["ex_cc"] = s["raw_cc"] - aux_rows["U_cc"]
        s["ex_oo"] = s["raw_oo"] - aux_rows["U_oo"]
        s["n"] = cnt
        out[N] = (s, pk, dd)
    return out

def evaluate():
    df = load_preds()
    ud, di = np.unique(df.date.to_numpy(), return_inverse=True)
    nd = len(ud)
    years_d = pd.DatetimeIndex(ud).year.to_numpy()
    ysl = {y: np.flatnonzero(years_d == y) for y in YEARS if (years_d == y).any()}
    boots = {"all": Boot(nd, 7)}
    for y, w in ysl.items():
        boots[y] = Boot(len(w), 1000 + y)
    tk = tie_key(df.sym_code.to_numpy(), di)
    # universe means and ATR-decile matched hit rates (same day, t10)
    def umean(v):
        v = v.astype(np.float64)
        ok = np.isfinite(v)
        return np.bincount(di[ok], v[ok], nd) / np.bincount(di[ok], minlength=nd)
    aux_rows = {"U_co": umean(df.y_co.to_numpy()), "U_cc": umean(df.y_cc.to_numpy()), "U_oo": umean(df.y_oo.to_numpy())}
    atr = df.atr_pct14.to_numpy(np.float64)
    pct = within_rank(di, atr, pct=True)
    dec = np.where(np.isfinite(pct), np.ceil(pct * 10).clip(1, 10) - 1, -1).astype(np.int64)
    key = di.astype(np.int64) * 10 + dec
    okd = dec >= 0
    for leg, col in (("cc", "hit3"), ("co", "hit3_co")):
        h = df[col].to_numpy(np.float64)
        s = np.bincount(key[okd], h[okd], nd * 10)
        c = np.bincount(key[okd], minlength=nd * 10)
        with np.errstate(invalid="ignore", divide="ignore"):
            aux_rows[f"mhit_{leg}"] = np.where(okd, (s / c)[np.where(okd, key, 0)], np.nan)
    R = {"configs": {k: {kk: vv for kk, vv in v.items() if kk != "drop"} for k, v in CONFIGS.items()}, "results": {},
         "eval": {"dates": int(nd), "rows_t10": int(len(df)), "first": str(ud[0])[:10], "last": str(ud[-1])[:10],
                  "names_per_day_median": float(np.median(np.bincount(di))),
                  "universe_mean_bp": {k: float(np.nanmean(aux_rows["U_" + k]) * 1e4) for k in ("co", "cc", "oo")}}}
    daily = {}
    for c in SCORE_COLS:
        if c not in df:
            continue
        sc = df[c].to_numpy(np.float64)
        res = {"ic": {}, "books": {}, "deciles": None}
        for lab in ("y_co", "y_cc", "y_oo", "hit3_co"):
            ic = daily_ic(di, nd, sc, df[lab].to_numpy(np.float64))
            if lab == "y_co":
                daily[(c, "ic")] = ic
            by = {}
            for y, w in ysl.items():
                by[y] = float(np.nanmean(ic[w]))
            sd = np.nanstd(ic)
            res["ic"][lab] = {"mean": boots["all"].ci(ic), "t_nw5": nw_t(ic), "icir_daily": float(np.nanmean(ic) / sd),
                              "icir_ann": float(np.nanmean(ic) / sd * math.sqrt(252)),
                              "years_pos": int(sum(v > 0 for v in by.values())), "n_years": len(by), "by_year": by}
        bs = book_series(df, di, nd, sc, tk, aux_rows)
        for N, (s, pk, dd) in bs.items():
            pooled = {k: boots["all"].ci(v) for k, v in s.items() if k != "n"}
            for cst in COSTS:
                pooled[f"net_ex_co_{int(cst * 1e4)}"] = [x - cst if x is not None else None for x in pooled["ex_co"]]
                pooled[f"net_raw_co_{int(cst * 1e4)}"] = [x - cst if x is not None else None for x in pooled["raw_co"]]
            pooled["net_ex_cc_20"] = [x - 0.002 if x is not None else None for x in pooled["ex_cc"]]
            with np.errstate(invalid="ignore", divide="ignore"):
                pooled["hit_ratio_cc"] = float(np.nanmean(s["hit_cc"]) / np.nanmean(s["mhit_cc"]))
                pooled["hit_ratio_co"] = float(np.nanmean(s["hit_co"]) / np.nanmean(s["mhit_co"]))
            by = {}
            for y, w in ysl.items():
                b_ = boots[y]
                by[y] = {k: b_.ci(s[k][w]) for k in ("raw_co", "ex_co", "raw_cc", "ex_cc", "raw_oo", "ex_oo", "hit_cc",
                                                     "mhit_cc", "hit_co", "mhit_co")}
                by[y]["days"] = int((s["n"][w] > 0).sum())
            res["books"][N] = {"pooled": pooled, "by_year": by, "days": int((s["n"] > 0).sum()), "picks": int(s["n"].sum())}
            daily[(c, N)] = s
            if N == 10:
                keyp = df.sym_code.to_numpy()[pk].astype(np.int64) * (nd + 1) + dd
                stay = np.isin(keyp - 1, keyp)
                first = dd == dd.min()
                res["overlap_top10"] = float(stay[~first].mean())
        # deciles of the score (within date, t10) -> mean y_co and hit3_co
        p = within_rank(di, sc, pct=True)
        dq = np.where(np.isfinite(p), np.ceil(p * 10).clip(1, 10) - 1, -1).astype(np.int64)
        okq = dq >= 0
        kq = di.astype(np.int64) * 10 + dq
        rows_ = []
        for lab in ("y_co", "hit3_co", "y_cc"):
            v = df[lab].to_numpy(np.float64)
            ok2 = okq & np.isfinite(v)
            s_ = np.bincount(kq[ok2], v[ok2], nd * 10).reshape(nd, 10)
            n_ = np.bincount(kq[ok2], minlength=nd * 10).reshape(nd, 10)
            with np.errstate(invalid="ignore", divide="ignore"):
                rows_.append(np.nanmean(s_ / n_, axis=0))
        dmean = rows_[0]
        res["deciles"] = {"mean_y_co_bp": (dmean * 1e4).tolist(), "hit3_co": rows_[1].tolist(),
                          "mean_y_cc_bp": (rows_[2] * 1e4).tolist(),
                          "monotonicity_spearman": float(pd.Series(dmean).corr(pd.Series(np.arange(10)), method="spearman")),
                          "d10_minus_d1_bp": float((dmean[9] - dmean[0]) * 1e4)}
        R["results"][c] = res
        log(f"evaluated {c}: IC co {res['ic']['y_co']['mean'][0]:+.4f}, top-10 ex co {res['books'][10]['pooled']['ex_co'][0] * 1e4:+.1f} bp")
    # paired tests (top-10 excess y_co; identical dates)
    for c in R["results"]:
        R["results"][c]["paired"] = {}
        for ref in ("B6", "B3"):
            if c == ref or ref not in R["results"]:
                continue
            d = daily[(c, 10)]["ex_co"] - daily[(ref, 10)]["ex_co"]
            R["results"][c]["paired"][ref] = boots["all"].ptest(d)
            dcc = daily[(c, 10)]["ex_cc"] - daily[(ref, 10)]["ex_cc"]
            R["results"][c]["paired"][ref + "_cc"] = boots["all"].ptest(dcc)
    # X1 seed rank correlation
    seeds = [c for c in ("X1_s1", "X1_s2", "X1_s3") if c in df]
    rho = {}
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            ic = daily_ic(di, nd, df[seeds[i]].to_numpy(np.float64), df[seeds[j]].to_numpy(np.float64))
            rho[f"{seeds[i]}~{seeds[j]}"] = float(np.nanmean(ic))
    R["x1_seed_rank_rho"] = rho
    # X3 reliability (global deciles of the predicted probability, pooled t10)
    if "X3" in df:
        pr = df.X3.to_numpy(np.float64)
        ob = df.hit3_co.to_numpy(np.float64)
        ok = np.isfinite(pr) & np.isfinite(ob)
        qs = pd.qcut(pd.Series(pr[ok]), 10, labels=False, duplicates="drop").to_numpy()
        R["x3_reliability"] = [{"decile": int(q) + 1, "n": int((qs == q).sum()), "pred": float(pr[ok][qs == q].mean()),
                                "obs": float(ob[ok][qs == q].mean())} for q in np.unique(qs)]
    # E increment by coverage (IC vs y_co within covered / uncovered t10 rows)
    cov = df.earn_covered.to_numpy() == 1
    einc = {}
    for c in ("X1", "X5", "X6", "B6"):
        if c not in df:
            continue
        sc = df[c].to_numpy(np.float64)
        e = {}
        for nm, m in (("covered", cov), ("uncovered", ~cov)):
            ic = daily_ic(di[m], nd, sc[m], df.y_co.to_numpy(np.float64)[m])
            e[nm] = boots["all"].ci(ic)
        einc[c] = e
    R["e_increment_by_coverage"] = einc
    R["coverage_share_t10_rows"] = float(cov.mean())
    R["delisted_share_t10_rows"] = float((df.delisted.to_numpy() == 1).mean())
    # deflated Sharpe of the X1 top-5 daily net (20 bp) book; trials = every evaluated configuration
    def srs(c):
        x = daily[(c, 5)]["raw_co"] - 0.002
        x = x[np.isfinite(x)]
        return x
    if "X1" in R["results"]:
        x = srs("X1")
        T = len(x)
        sr = x.mean() / x.std(ddof=1)
        g3 = float(pd.Series(x).skew())
        g4 = float(pd.Series(x).kurt()) + 3.0
        trials = [c for c in R["results"]]
        srm = np.array([srs(c).mean() / srs(c).std(ddof=1) for c in trials])
        M = len(trials)
        nd_ = statistics.NormalDist()
        ge = 0.5772156649
        sr0 = math.sqrt(srm.var(ddof=1)) * ((1 - ge) * nd_.inv_cdf(1 - 1 / M) + ge * nd_.inv_cdf(1 - 1 / (M * math.e)))
        z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
        R["dsr_x1_top5_net20"] = {"T": T, "sr_daily": float(sr), "sr_ann": float(sr * math.sqrt(252)), "skew": g3,
                                  "kurtosis": g4, "M": M, "sr0_daily": float(sr0), "dsr": float(nd_.cdf(z)),
                                  "trial_sr_daily": dict(zip(trials, srm.round(4).tolist()))}
    # gates
    gates = {}
    for c, res in R["results"].items():
        ic = res["ic"]["y_co"]
        s1 = ic["mean"][0] >= 0.02 and ic["mean"][1] is not None and ic["mean"][1] > 0 and ic["years_pos"] >= 7
        b10 = res["books"][10]["pooled"]
        ne = b10["net_ex_co_20"]
        s2 = ne[0] >= 0.0010 and (ne[1] if ne[1] is not None else -1) > 0
        s3 = b10["hit_ratio_cc"] >= 1.5
        pv = res["paired"].get("B6")
        s4 = bool(pv and pv["mean"] > 0 and pv["p"] < 0.05)
        gates[c] = {"S1": bool(s1), "S2": bool(s2), "S3": bool(s3), "S4": s4,
                    "S5": {"overlap_top10": res.get("overlap_top10"),
                           "seed_rho": (np.mean(list(rho.values())) if c == "X1" and rho else None)},
                    "n_pass": int(s1) + int(s2) + int(s3) + int(s4),
                    "S3_co_ratio": b10["hit_ratio_co"]}
    R["gates"] = gates
    cands = [c for c in SIMPLICITY if c in gates]
    best = max(gates[c]["n_pass"] for c in cands)
    champ = next(c for c in cands if gates[c]["n_pass"] == best)
    nsel = 3
    for N in NS:
        lo = R["results"][champ]["books"][N]["pooled"]["net_ex_co_20"][1]
        if lo is not None and lo > 0:
            nsel = N
    R["champion"] = {"config": champ, "gates_passed": best, "N": nsel,
                     "rule": "most of S1-S4 passed (B0 control excluded); ties -> simpler (order " + " < ".join(SIMPLICITY)
                     + "); N = largest N with net excess y_co (20 bp) CI > 0, floor 3"}
    return R

# ================================================================================================= report
def bp(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x * 1e4:+.{d}f}"

def bci(c, d=1):
    if c is None or c[0] is None:
        return "n/a"
    if c[1] is None:
        return bp(c[0], d)
    return f"{bp(c[0], d)} [{bp(c[1], d)}, {bp(c[2], d)}]"

def ici(c):
    return f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]" if c[1] is not None else f"{c[0]:+.4f}"

def tbl(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]

def render(R, folds):
    L = []
    ev = R["eval"]
    L += ["# M-023 walk-forward report (SPEC v0.2 §3; generated by code/wf_m023.py)", "",
          f"Run {time.strftime('%Y-%m-%d %H:%M')} SGT. Evaluation: t10 rows (dv20 >= $10M, close >= $5), {ev['first']}..{ev['last']}, "
          f"{ev['dates']:,} sessions, {ev['rows_t10']:,} symbol-days (median {ev['names_per_day_median']:.0f}/day); "
          f"t10 equal-weight means y_co {ev['universe_mean_bp']['co']:+.1f}, y_cc {ev['universe_mean_bp']['cc']:+.1f}, "
          f"y_oo {ev['universe_mean_bp']['oo']:+.1f} bp/day. Excess = book minus that day's t10 equal-weight mean. "
          "Returns in bp/day; [95% CI] = 21-session moving-block bootstrap over dates (1,000 resamples). Rows dated >= 2026-01-01 "
          "were never loaded. Books: raw-score top-N per date, equal weight, fixed pseudo-random tie key, enter close t.", ""]
    L += ["**Configurations** (each logged in experiments.log before it ran): " + "; ".join(
        f"{k} {v['desc']}" for k, v in R["configs"].items()), ""]
    L += ["## 1. Data per fold (train = t2 rows; test = t2 rows scored, t10 evaluated)", ""]
    rows = []
    for f in folds:
        fb = f["fold"]
        bi = {c: (f["models"][c]["seeds"][1]["best_iteration"] if c in f["models"] and "seeds" in f["models"][c] else None)
              for c in ("X1", "X2", "X3", "X4", "X5", "X6")}
        rows.append([fb["year"], f"{fb['train_first']}..{fb['train_last']}", f"{fb['nfit']:,}", f"{fb['ntr'] - fb['va']:,}",
                     f"{fb['te_b'] - fb['te_a']:,}", f.get("test_t10_rows", "") or "", f.get("test_t10_names", "") or "",
                     " / ".join(str(bi[c]) for c in bi)])
    L += tbl(["test yr", "train dates", "fit rows", "val rows", "test t2 rows", "test t10 rows", "t10 names",
              "best it X1..X6 (seed 1)"], rows)
    L += ["", "## 2. Headline (pooled 2017-2025, t10). IC = mean daily Spearman [CI]; books top-10 unless stated", ""]
    rows = []
    for c, res in R["results"].items():
        ic = res["ic"]
        b10 = res["books"][10]["pooled"]
        rows.append([c, ici(ic["y_co"]["mean"]), f"{ic['y_co']['t_nw5']:+.1f}", f"{ic['y_co']['years_pos']}/{ic['y_co']['n_years']}",
                     f"{ic['y_cc']['mean'][0]:+.4f}", f"{ic['y_oo']['mean'][0]:+.4f}", f"{ic['hit3_co']['mean'][0]:+.4f}",
                     bci(b10["ex_co"]), bci(b10["net_ex_co_20"]), bci(b10["ex_cc"]), bci(b10["ex_oo"]),
                     f"{b10['hit_ratio_cc']:.2f}", f"{res.get('overlap_top10', float('nan')):.2f}"])
    L += tbl(["cfg", "IC y_co [CI]", "NW t", "yrs>0", "IC y_cc", "IC y_oo", "IC hit3_co", "top-10 excess co",
              "net ex co 20bp", "excess cc", "excess oo (lagged)", "hit3 cc / ATR-match", "overlap"], rows)
    L += ["", "## 3. Top-N books: excess y_co and net excess at 20 bp (pooled 2017-2025)", ""]
    rows = []
    for c, res in R["results"].items():
        r_ = [c]
        for N in NS:
            p = res["books"][N]["pooled"]
            r_.append(f"{bci(p['ex_co'])} / net {bp(p['net_ex_co_20'][0])} [{bp(p['net_ex_co_20'][1])}]")
        rows.append(r_)
    L += tbl(["cfg"] + [f"N={N}: excess co [CI] / net 20bp [lo]" for N in NS], rows)
    L += ["", "Costs 10 / 40 bp and raw (not excess) books: walkforward_m023.json `books.<N>.pooled` "
          "(net_ex_co_10/40, net_raw_co_*, raw_co, raw_cc, raw_oc, hit_co, mhit_co, delisted/uncovered pick shares).", ""]
    for c in ("X1", "B6"):
        if c not in R["results"]:
            continue
        L += [f"## 4{'a' if c == 'X1' else 'b'}. By year, {c} (top-5 and top-10; excess bp/day [CI]; IC vs y_co)", ""]
        rows = []
        res = R["results"][c]
        for y in YEARS:
            if y not in res["books"][10]["by_year"]:
                continue
            b5, b10 = res["books"][5]["by_year"][y], res["books"][10]["by_year"][y]
            rows.append([y, b10["days"], f"{res['ic']['y_co']['by_year'][y]:+.4f}", bci(b5["ex_co"]), bci(b10["ex_co"]),
                         bp(b10["ex_co"][0] - 0.002), bci(b10["ex_cc"]), bp(b10["ex_oo"][0]),
                         f"{b10['hit_cc'][0] * 100:.1f} / {b10['mhit_cc'][0] * 100:.1f}"])
        L += tbl(["year", "days", "IC co", "top-5 excess co", "top-10 excess co", "top-10 net 20bp", "top-10 excess cc",
                  "top-10 excess oo", "top-10 hit3 % / ATR-match"], rows)
        L += [""]
    L += ["## 5. Paired tests: daily difference in top-10 excess y_co on identical dates (bootstrap mean [CI], two-sided p)", ""]
    rows = []
    for c, res in R["results"].items():
        pr = res["paired"]
        f_ = lambda k: (f"{bp(pr[k]['mean'])} [{bp(pr[k]['lo'])}, {bp(pr[k]['hi'])}] p={pr[k]['p']:.3f}" if k in pr else "-")
        rows.append([c, f_("B6"), f_("B3"), f_("B6_cc")])
    L += tbl(["cfg", "vs B6 (co)", "vs B3 (co)", "vs B6 (cc, info)"], rows)
    L += ["", "## 6. Score deciles (within date, t10): mean y_co bp/day, D1 (lowest) .. D10 (highest)", ""]
    rows = []
    for c, res in R["results"].items():
        d = res["deciles"]
        rows.append([c] + [f"{v:+.1f}" for v in d["mean_y_co_bp"]] + [f"{d['monotonicity_spearman']:+.2f}",
                                                                       f"{d['d10_minus_d1_bp']:+.1f}"])
    L += tbl(["cfg"] + [f"D{i}" for i in range(1, 11)] + ["mono rho", "D10-D1"], rows)
    if "x3_reliability" in R:
        L += ["", "## 7. X3 reliability: hit3_co by decile of predicted probability (pooled t10, global deciles)", ""]
        L += tbl(["decile", "n", "predicted %", "observed %"],
                 [[r["decile"], f"{r['n']:,}", f"{r['pred'] * 100:.2f}", f"{r['obs'] * 100:.2f}"] for r in R["x3_reliability"]])
    if R.get("importance_x1"):
        L += ["", "## 8. X1 feature importance (share of total gain, mean over 9 folds x 3 seeds), top 25", ""]
        imp = R["importance_x1"][:25]
        half = (len(imp) + 1) // 2
        rows = []
        for i in range(half):
            a = imp[i]
            b_ = imp[i + half] if i + half < len(imp) else None
            rows.append([i + 1, a[0], f"{a[1] * 100:.1f}%", (i + half + 1) if b_ else "", b_[0] if b_ else "",
                         f"{b_[1] * 100:.1f}%" if b_ else ""])
        L += tbl(["#", "feature", "gain", "#", "feature", "gain"], rows)
    L += ["", "## 9. Overfitting evidence: mean daily IC vs y_co on t10 rows of fit / validation / test (seed 1)", ""]
    rows = []
    for f in folds:
        r_ = [f["fold"]["year"]]
        for c in ("L1", "X1", "X2", "X4", "X5", "X6"):
            m = f["models"].get(c)
            if not m:
                r_.append("-")
                continue
            sd = m["seeds"][1] if "seeds" in m else m
            fi, vi, ti = sd.get("fit_ic_t10"), sd.get("val_ic_t10"), sd.get("test_ic_t10")
            r_.append(f"{fi:+.3f} / {('%+.3f' % vi) if vi is not None else 'n/a'} / {ti:+.3f}")
        rows.append(r_)
    L += tbl(["year", "L1", "X1", "X2", "X4", "X5", "X6"], rows)
    if R.get("e_increment_by_coverage"):
        L += ["", f"## 10. E block and coverage (t10 rows with any 8-K coverage: {R['coverage_share_t10_rows'] * 100:.0f}%; "
              "no delisted name is covered; delisted-later names are " + f"{R.get('delisted_share_t10_rows', float('nan')) * 100:.1f}% "
              "of t10 rows) — IC vs y_co within covered / uncovered rows", ""]
        L += tbl(["cfg", "covered IC [CI]", "uncovered IC [CI]", "top-10 picks uncovered %", "top-10 picks delisted-later %"],
                 [[c, ici(e["covered"]), ici(e["uncovered"]),
                   f"{R['results'][c]['books'][10]['pooled']['uncovered'][0] * 100:.0f}",
                   f"{R['results'][c]['books'][10]['pooled']['delisted'][0] * 100:.1f}"] for c, e in R["e_increment_by_coverage"].items()])
    if R.get("dsr_x1_top5_net20"):
        d = R["dsr_x1_top5_net20"]
        L += ["", f"## 11. Deflated Sharpe, X1 top-5 daily net book (raw y_co - 20 bp): SR {d['sr_daily']:+.4f}/day "
              f"({d['sr_ann']:+.2f} ann.), T {d['T']}, skew {d['skew']:+.2f}, kurtosis {d['kurtosis']:.1f}, M = {d['M']} "
              f"configurations, SR0 {d['sr0_daily']:+.4f}/day -> DSR = {d['dsr']:.3f}. X1 3-seed rank rho: "
              + ", ".join(f"{k} {v:.3f}" for k, v in R["x1_seed_rank_rho"].items())]
    L += ["", "## 12. Gates (SPEC §3): S1 IC vs y_co >= 0.02, CI > 0, > 0 in >= 7/9 years · S2 top-10 net excess y_co "
          "(20 bp) >= +10 bp/day, CI > 0 · S3 top-10 P(y_cc >= 3%) >= 1.5x ATR-decile-matched (co ratio shown) · S4 beats B6 "
          "top-10 excess y_co, paired p < 0.05 · S5 information", ""]
    rows = []
    for c, g in R["gates"].items():
        s5 = g["S5"]
        rows.append([c, "PASS" if g["S1"] else "fail", "PASS" if g["S2"] else "fail",
                     ("PASS" if g["S3"] else "fail") + f" ({R['results'][c]['books'][10]['pooled']['hit_ratio_cc']:.2f}; co "
                     f"{g['S3_co_ratio']:.2f})", "PASS" if g["S4"] else ("n/a" if c == "B6" else "fail"),
                     f"overlap {s5['overlap_top10']:.2f}" + (f", seed rho {s5['seed_rho']:.3f}" if s5["seed_rho"] else ""),
                     g["n_pass"]])
    L += tbl(["cfg", "S1", "S2", "S3 (ratio)", "S4", "S5 (info)", "passed"], rows)
    if R.get("pick_profile"):
        pp, uv = R["pick_profile"], R["pick_profile"]["_universe"]
        L += ["", f"## 13. Top-10 pick profile (pooled; t10 universe: median close ${uv['median_close']:.1f}, close < $10 "
              f"{uv['share_close_lt10'] * 100:.1f}%, median r_1d {uv['median_r_1d'] * 100:+.2f}%)", ""]
        L += tbl(["cfg", "mean / median / 1-99% trimmed excess co", "P(y_co>0)", "|ex|>20%: share / bp", "next-day y_oc",
                  "median close", "close<$10", "median r_1d", "delisted-later"],
                 [[c, f"{v['mean_ex_bp']:+.1f} / {v['median_ex_bp']:+.1f} / {v['trim_1_99_ex_bp']:+.1f}", f"{v['p_y_co_pos']:.3f}",
                   f"{v['abs_ex_gt20pct_share'] * 100:.2f}% / {v['abs_ex_gt20pct_contrib_bp']:+.1f}", f"{v['mean_y_oc_bp']:+.1f}",
                   f"${v['median_close']:.1f}", f"{v['share_close_lt10'] * 100:.0f}%", f"{v['median_r_1d'] * 100:+.2f}%",
                   f"{v['delisted_share'] * 100:.1f}%"] for c, v in pp.items() if c != "_universe"])
    rp = os.path.join(ROOT, "state", "bench_repro.json")
    if os.path.exists(rp):
        q = json.load(open(rp))
        g = lambda k, c: q[k][c]["10"]["ex_cc"] if "10" in q[k][c] else q[k][c][10]["ex_cc"]
        L += ["", "**Benchmark reconciliation with probe §5** (top-10 close->close excess, 2017-2025, bp/day; code/diag/"
              "bench_repro_m023.py -> state/bench_repro.json): probe pipeline on its survivor-only panel compA "
              f"{g('P_probe_as_is', 'compA'):+.1f} / compB {g('P_probe_as_is', 'compB'):+.1f}; same with the >=120-session "
              f"filter and the growth-panel symbol set {g('P_probe_hist120_in_growth_panel', 'compA'):+.1f} / "
              f"{g('P_probe_hist120_in_growth_panel', 'compB'):+.1f}; M-023 cache as built {g('M_m023_as_built', 'compA'):+.1f} / "
              f"{g('M_m023_as_built', 'compB'):+.1f}, without the 238 delisted names {g('M_m023_no_delisted', 'compA'):+.1f} / "
              f"{g('M_m023_no_delisted', 'compB'):+.1f}. Definitions match; the gap is the pre-registered universe "
              "(delisted names = survivorship, mainly compB; history filter; symbol coverage)."]
    ch = R["champion"]
    L += ["", f"**Pre-registered selection:** {ch['config']} ({ch['gates_passed']} of S1-S4 passed); N = {ch['N']}. "
          f"Rule: {ch['rule']}. The main session writes the verdict."]
    return L

def pick_profile(df, cfgs=("X6", "X1", "X3", "L1", "B6", "B3")):
    """Top-10 pick profile (pooled 2017-2025, t10): outlier dependence and what the picks are. Reads close and r_1d from
    the dataset row groups dated < 2026-01-01 only."""
    pf = pq.ParquetFile(DS)
    jd = pf.schema_arrow.names.index("date")
    rgs = [i for i in range(pf.num_row_groups) if pd.Timestamp(pf.metadata.row_group(i).column(jd).statistics.max) < ACCEPT_START]
    raw = pf.read_row_groups(rgs, columns=["date", "symbol", "t10", "close", "r_1d"]).to_pandas()
    raw = raw[(raw.t10 == 1) & (raw.date >= df.date.min())]
    raw["symbol"] = raw.symbol.astype(str)
    ud, di = np.unique(df.date.to_numpy(), return_inverse=True)
    tk = tie_key(df.sym_code.to_numpy(), di)
    U = df.groupby("date").y_co.transform("mean").to_numpy()
    out = {}
    for c in cfgs:
        if c not in df:
            continue
        o, r = top_ranks(df[c].to_numpy(np.float64), di, tk)
        sel = o[r < 10]
        pk = df.iloc[sel][["date", "symbol", "y_co", "y_oc", "delisted"]].copy()
        pk["ex"] = pk.y_co.to_numpy() - U[sel]
        pk = pk.merge(raw[["date", "symbol", "close", "r_1d"]], on=["date", "symbol"], how="left")
        q1, q99 = pk.ex.quantile([0.01, 0.99])
        big = pk.ex.abs() > 0.2
        out[c] = {"mean_ex_bp": float(pk.ex.mean() * 1e4), "median_ex_bp": float(pk.ex.median() * 1e4),
                  "trim_1_99_ex_bp": float(pk.ex[(pk.ex > q1) & (pk.ex < q99)].mean() * 1e4),
                  "p_y_co_pos": float((pk.y_co > 0).mean()), "abs_ex_gt20pct_share": float(big.mean()),
                  "abs_ex_gt20pct_contrib_bp": float(pk.ex[big].sum() / len(pk) * 1e4), "mean_y_oc_bp": float(pk.y_oc.mean() * 1e4),
                  "median_close": float(pk.close.median()), "share_close_lt10": float((pk.close < 10).mean()),
                  "median_r_1d": float(pk.r_1d.median()), "delisted_share": float(pk.delisted.mean())}
    out["_universe"] = {"median_close": float(raw.close.median()), "share_close_lt10": float((raw.close < 10).mean()),
                        "median_r_1d": float(raw.r_1d.median())}
    return out

def report():
    folds = []
    for y in YEARS:
        p = os.path.join(FOLD_DIR, f"fold_{y}.json")
        if os.path.exists(p):
            folds.append(json.load(open(p), object_hook=lambda d: {int(k) if k.isdigit() else k: v for k, v in d.items()}))
    R = evaluate()
    # per-fold test t10 counts for the data table
    df = load_preds()
    for f in folds:
        y = f["fold"]["year"]
        m = df.date.dt.year == y
        f["test_t10_rows"] = f"{int(m.sum()):,}"
        f["test_t10_names"] = f"{df.loc[m, 'symbol'].nunique():,}"
    imp = {}
    n = 0
    for f in folds:
        for d in f.get("importance", {}).get("X1", []):
            n += 1
            for k, v in d.items():
                imp[k] = imp.get(k, 0.0) + v
    R["importance_x1"] = sorted(((k, v / max(n, 1)) for k, v in imp.items()), key=lambda kv: -kv[1])
    R["folds"] = folds
    R["pick_profile"] = pick_profile(df)
    R["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset_stamp": ds_stamp(), "nboot": NBOOT, "block": BLOCK,
                 "harness": os.path.relpath(os.path.abspath(__file__), ROOT)}
    json.dump(R, open(OUT_JSON + ".tmp", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(OUT_JSON + ".tmp", OUT_JSON)
    L = render(R, folds)
    open(OUT_MD, "w").write("\n".join(L) + "\n")
    log(f"report: {OUT_JSON}, {OUT_MD} ({len(L)} lines); champion {R['champion']}")
    return R

# ================================================================================================= modes
def bench_only(X, aux, meta):
    """B0-B6 on 2017-2025 and the probe reproduction check (top-10 close->close excess, pooled 2017-2025)."""
    explog("BENCH_ONLY", {"configs": ["B0", "B1", "B2", "B3", "B4", "B5", "B6"], "years": "2017-2025"}, 0,
           "probe reproduction check of B5/B6 top-10 y_cc excess (+-2 bp)")
    fr = []
    for y in YEARS:
        fb = fold_bounds(aux, meta, y)
        rows = np.arange(fb["te_a"], fb["te_b"])
        sc = bench_scores(rows, aux, aux["di"][rows])
        d = pd.DataFrame({"date": meta["udates"][aux["di"][rows]], "sym_code": aux["sym"][rows], "t10": aux["t10"][rows].astype(np.int8),
                          "earn_covered": aux["earn_covered"][rows], "delisted": aux["delisted"][rows],
                          "atr_pct14": aux["atr_pct14"][rows], **{c: aux[c][rows] for c in LABELS}, **sc})
        fr.append(d)
    df = pd.concat(fr, ignore_index=True)
    df = df[df.t10 == 1].sort_values(["date", "sym_code"]).reset_index(drop=True)
    ud, di = np.unique(df.date.to_numpy(), return_inverse=True)
    nd = len(ud)
    tk = tie_key(df.sym_code.to_numpy(), di)
    U = {}
    for leg in ("co", "cc", "oo"):
        v = df[f"y_{leg}"].to_numpy(np.float64)
        ok = np.isfinite(v)
        U[f"U_{leg}"] = np.bincount(di[ok], v[ok], nd) / np.bincount(di[ok], minlength=nd)
    nanv = np.full(len(df), np.nan)
    aux_rows = {**U, "mhit_cc": nanv, "mhit_co": nanv}
    probe = json.load(open(PROBE_JSON))
    ref = {}
    for r in probe["s5"]["books"]:
        if r["N"] in (5, 10) and r["rule"].startswith("comp"):
            yy = [x for x in r["by_year"] if 2017 <= x["year"] <= 2025]
            days = sum(x["days"] for x in yy)
            ref[(r["rule"][:5], r["N"])] = {k: sum(x[k][0] * x["days"] for x in yy) / days for k in ("excess_cc", "excess_co", "raw_cc")}
    out = {"dates": int(nd), "t10_rows": int(len(df)), "rules": {}}
    boot = Boot(nd, 7)
    for c in ("B0", "B1", "B2", "B3", "B4", "B5", "B6"):
        bs = book_series(df, di, nd, df[c].to_numpy(np.float64), tk, aux_rows)
        ic = daily_ic(di, nd, df[c].to_numpy(np.float64), df.y_co.to_numpy(np.float64))
        icc = daily_ic(di, nd, df[c].to_numpy(np.float64), df.y_cc.to_numpy(np.float64))
        out["rules"][c] = {"ic_co": float(np.nanmean(ic)), "ic_cc": float(np.nanmean(icc))}
        for N in (5, 10):
            s = bs[N][0]
            out["rules"][c][f"top{N}"] = {k: boot.ci(s[k]) for k in ("ex_cc", "ex_co", "raw_cc", "raw_co")}
    chk = {}
    for c, pname in (("B5", "compA"), ("B6", "compB")):
        for N in (5, 10):
            mine = out["rules"][c][f"top{N}"]["ex_cc"][0]
            pr = ref[(pname, N)]["excess_cc"]
            chk[f"{c}_top{N}_ex_cc"] = {"mine_bp": mine * 1e4, "probe_bp": pr * 1e4, "diff_bp": (mine - pr) * 1e4,
                                        "mine_ex_co_bp": out["rules"][c][f"top{N}"]["ex_co"][0] * 1e4,
                                        "probe_ex_co_bp": ref[(pname, N)]["excess_co"] * 1e4}
    out["probe_check"] = chk
    out["pass_top10_within_2bp"] = all(abs(chk[f"{c}_top10_ex_cc"]["diff_bp"]) <= 2.0 for c in ("B5", "B6"))
    json.dump(out, open(os.path.join(ROOT, "state", "bench_check.json"), "w"), indent=1)
    for k, v in chk.items():
        log(f"{k}: mine {v['mine_bp']:+.2f} bp vs probe {v['probe_bp']:+.2f} (diff {v['diff_bp']:+.2f}); "
            f"ex_co mine {v['mine_ex_co_bp']:+.2f} vs probe {v['probe_ex_co_bp']:+.2f}")
    for c, r in out["rules"].items():
        log(f"{c}: IC co {r['ic_co']:+.4f} cc {r['ic_cc']:+.4f}; top10 ex_co {r['top10']['ex_co'][0] * 1e4:+.1f} "
            f"ex_cc {r['top10']['ex_cc'][0] * 1e4:+.1f}")
    log(f"probe reproduction (top-10 cc excess within +-2 bp): {out['pass_top10_within_2bp']}")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-one", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--years", default=None)
    a = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, "state", "DATASET_DONE")):
        log("state/DATASET_DONE missing - refusing to run")
        sys.exit(3)
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(FOLD_DIR, exist_ok=True)
    if a.report_only:
        report()
        return
    X, aux, meta = load_data()
    log(f"data: X {X.shape} (mmap), dates {len(meta['udates'])} ({meta['udates'][0].date()}..{meta['udates'][-1].date()}), "
        f"rss peak {rss_gb():.1f} GB")
    if a.bench_only:
        bench_only(X, aux, meta)
        return
    if a.time_one:
        explog("X1_TIMING", dict(XGB_BASE, label="y_co_x clip 0.2", blocks="SARE", fold=2020), 1, "runtime estimate only")
        info, _ = run_fold(2020, X, aux, meta, only=["X1"], timing_only=True)
        json.dump(info, open(os.path.join(ROOT, "state", "wf_timing.json"), "w"), indent=1, default=float)
        log(f"timing: {info.get('timing')}")
        return
    years = [int(y) for y in a.years.split(",")] if a.years else YEARS
    todo = [y for y in years if not fold_done(y)]
    log(f"folds to run: {todo} (done: {[y for y in years if fold_done(y)]})")
    if todo:
        for c, cfg in CONFIGS.items():
            params = {k: v for k, v in cfg.items() if k not in ("desc",)}
            if cfg["kind"] == "xgb":
                params = dict(XGB_BASE, **cfg["params"], label=cfg["label"], blocks=cfg["blocks"], rounds_max=300,
                              patience=30, val="last 10% of train dates, 1-session purge")
            explog(c, params, cfg.get("seeds", [0]) if cfg["kind"] == "xgb" else (20261006 if c == "B0" else 0),
                   f"{cfg['desc']}; folds {todo}")
    for y in todo:
        t1 = time.time()
        with open(EXPLOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | fold={y} start | configs={','.join(CONFIGS)}\n")
        info, scores = run_fold(y, X, aux, meta)
        info["fold_seconds"] = round(time.time() - t1, 1)
        save_fold(y, info, scores, aux, meta)
        log(f"fold {y} saved ({info['fold_seconds']:.0f}s)")
        gc.collect()
    if all(fold_done(y) for y in YEARS):
        report()
        open(os.path.join(ROOT, "state", "WF_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M") + "\n")
        log("WF_DONE written")

if __name__ == "__main__":
    main()
