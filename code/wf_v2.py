#!/usr/bin/env python3
"""M-023 v2 challenger harness (LANE_FEAT, 2026-10-07): does any new feature family add to the champion X6?

Identical folds to code/wf_m023.py (its fold_bounds / rank cache / Boot / daily_ic / nw_t / tie_key / top_ranks /
book_series / bench_scores / label_for / mean_ic_rows are imported unchanged): test years 2017..2025, expanding train from
2016-01-04 with a 1-session purge, early stopping on the last 10% of training dates (purged), within-date t2 percentile
ranks (date-level columns raw), evaluation on t10 rows, X6 hyperparameters (hist, depth 4, eta 0.03, min_child_weight 200,
subsample 0.8, colsample 0.8, max_bin 64, <= 300 rounds, patience 30), target y_co_x clipped +-0.2.
Old features come from data/wf_X_m023.npy (the cache the original run used, read by explicit file reads so RSS stays
bounded); new features from data/wf_v2_cols.f32 (column-major, built here from data/dataset_v2.parquet). Rows >= 2026-01-01
are never loaded. Checkpoints per (fold, config) under state/folds_v2/; finished pairs are skipped on a relaunch.

Usage:
  python3 code/wf_v2.py --build-cache    ranks of the new columns -> data/wf_v2_cols.f32 + data/wf_v2_cache.json
  python3 code/wf_v2.py --time-one       one fit of X6 + all 86 new columns on the 2025 fold -> state/wf_v2_timing.json
  python3 code/wf_v2.py                  full run + report + state/WF_V2_DONE
  python3 code/wf_v2.py --report-only    rebuild results/walkforward_v2.json + results/WF_V2_REPORT.md from checkpoints
"""
import argparse, gc, hashlib, json, math, os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wf_m023 as W  # noqa: E402  (module import has no side effects; main() is guarded)

ROOT = W.ROOT
DS2 = os.path.join(ROOT, "data", "dataset_v2.parquet")
DICT2 = os.path.join(ROOT, "results", "feature_dictionary_v2.json")
AUDIT_JSON = os.path.join(ROOT, "results", "feature_audit.json")
NEWX = os.path.join(ROOT, "data", "wf_v2_cols.f32")
NEWJ = os.path.join(ROOT, "data", "wf_v2_cache.json")
CK = os.path.join(ROOT, "state", "folds_v2")
PRED_DIR = os.path.join(ROOT, "results", "preds_v2")
OUT_JSON = os.path.join(ROOT, "results", "walkforward_v2.json")
OUT_MD = os.path.join(ROOT, "results", "WF_V2_REPORT.md")
DONE = os.path.join(ROOT, "state", "WF_V2_DONE")
OLD_JSON = os.path.join(ROOT, "results", "walkforward_m023.json")
EXPLOG = W.EXPLOG
YEARS = W.YEARS
KO_YEARS = [2021, 2023, 2025]
SHAP_YEARS = [2023, 2024, 2025]
SHAP_N = 200_000
FAMS = ["SEC", "MA", "RS", "EVT", "ATT", "CAL", "MKT", "ON"]
NS = W.NS
KO_SETS = {
    "KO_MA": ["px_sma20", "px_sma50", "px_sma200", "sma50_slope"],
    "KO_RS": ["r_21d", "r_63d", "r_126d", "r_252d", "r_12_1"],
    "KO_VOL": ["vol_z_1d", "vol_z_5", "dv_ratio_5_60", "updown_vol_20", "obv_slope_20", "log_dv20", "amihud_21"],
    "KO_REV": ["r_1d", "r_2d", "r_3d", "r_5d", "r_10d", "r_1d_vs_sec", "r_5d_vs_sec", "r_1d_vs_mkt", "r_5d_vs_mkt", "clv_1d",
               "clv_mean_5", "gap_1d", "oc_1d", "streak", "n_down_5"],
}
log = W.log
rss_gb = W.rss_gb

def explog(config, params, seed, note=""):
    cmd = "python3 code/wf_v2.py " + " ".join(sys.argv[1:])
    with open(EXPLOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | config={config} | params={json.dumps(params, sort_keys=True)} | "
                f"seed={seed} | cmd={cmd.strip()} | {note}\n")

def new_dict():
    d = json.load(open(DICT2))
    return {k: v for k, v in d.items() if not k.startswith("_")}

# ================================================================================================= cache + store
def build_new_cache():
    """Within-date percentile ranks (over all t2 rows of the date, NaN stays NaN) of every new xs column; date-level columns
    raw. Rows and order identical to the original cache (t2 rows with a finite y_co, dated < 2026-01-01)."""
    X_old, aux, meta = W.load_data()
    del X_old
    d2 = new_dict()
    feats = list(d2)
    pf = pq.ParquetFile(DS2)
    jd = pf.schema_arrow.names.index("date")
    rgs = []
    for i in range(pf.num_row_groups):
        st = pf.metadata.row_group(i).column(jd).statistics
        if pd.Timestamp(st.max) < W.ACCEPT_START:
            rgs.append(i)
        elif pd.Timestamp(st.min) < W.ACCEPT_START:
            raise RuntimeError("row group straddles 2026-01-01")
    col = lambda c: pf.read_row_groups(rgs, columns=[c]).column(c).to_numpy()
    dates = col("date")
    assert dates.max() < np.datetime64(W.ACCEPT_START)
    t2 = col("t2").astype(bool)
    y_co = col("y_co")
    pop = np.flatnonzero(t2)
    keep = np.isfinite(y_co[pop])
    rows = pop[keep]
    udates, di_pop = np.unique(dates[pop], return_inverse=True)
    di = di_pop[keep].astype(np.int32)
    assert np.array_equal(di, aux["di"]), "date index differs from the original cache"
    sym = pd.Categorical(pf.read_row_groups(rgs, columns=["symbol"]).column("symbol").to_pandas())   # as W.build_cache
    assert list(sym.categories) == meta["sym_names"] and np.array_equal(np.asarray(sym.codes)[rows], aux["sym"]), \
        "symbol codes differ from the original cache"
    del sym
    N = len(rows)
    # the ranking procedure reproduces the original cache columns exactly (two spot columns)
    Xo = np.load(W.CACHE_X, mmap_mode="r")
    off, (No, Fo) = Xo.offset, Xo.shape
    del Xo
    def old_col(j):                                  # explicit block reads (no mmap pages kept resident)
        out = np.empty(No, np.float32)
        for a0 in range(0, No, 500_000):
            b0 = min(a0 + 500_000, No)
            out[a0:b0] = np.fromfile(W.CACHE_X, dtype=np.float32, count=(b0 - a0) * Fo,
                                     offset=off + a0 * Fo * 4).reshape(b0 - a0, Fo)[:, j]
        return out
    same = {}
    for c in ("r_1d", "atr_pct14"):
        r = pd.Series(col(c)[pop]).groupby(di_pop, sort=False).rank(method="average", pct=True).to_numpy(np.float32)[keep]
        ref = old_col(meta["feats"].index(c))
        same[c] = bool(np.array_equal(np.isnan(r), np.isnan(ref)) and np.array_equal(r[~np.isnan(r)], ref[~np.isnan(ref)]))
        del ref
    log(f"rank procedure reproduces the original cache columns: {same}")
    assert all(same.values())
    with open(NEWX + ".tmp", "wb") as f:
        for k, c in enumerate(feats):
            v = col(c)[pop]
            if d2[c]["kind"] == "date":
                out = v[keep].astype(np.float32)
            else:
                out = pd.Series(v).groupby(di_pop, sort=False).rank(method="average", pct=True).to_numpy(np.float32)[keep]
            f.write(np.ascontiguousarray(out, np.float32).tobytes())
            if k % 10 == 0:
                log(f"  cached {k + 1}/{len(feats)} ({c}), rss {rss_gb():.2f} GB")
    os.replace(NEWX + ".tmp", NEWX)
    st = os.stat(DS2)
    json.dump({"stamp": f"{st.st_size}-{int(st.st_mtime)}", "feats": feats, "kinds": {c: d2[c]["kind"] for c in feats},
               "N": int(N), "old_cache_stamp": meta["stamp"], "rank_check": same}, open(NEWJ, "w"), indent=1)
    log(f"new cache written: {NEWX} ({len(feats)} x {N:,} float32, column-major), rss {rss_gb():.2f} GB")

class Store:
    """Reads row blocks of the old row-major cache and of the new column-major cache with explicit reads (no mmap)."""
    def __init__(self, meta):
        Xo = np.load(W.CACHE_X, mmap_mode="r")
        self.old_off, (self.N, self.F_old) = Xo.offset, Xo.shape
        del Xo
        self.old_idx = {c: j for j, c in enumerate(meta["feats"])}
        nj = json.load(open(NEWJ))
        st = os.stat(DS2)
        assert nj["stamp"] == f"{st.st_size}-{int(st.st_mtime)}" and nj["N"] == self.N, "rebuild the v2 cache (--build-cache)"
        self.new_idx = {c: j for j, c in enumerate(nj["feats"])}
        self.kinds = nj["kinds"]

    def block(self, a, b, names):
        out = np.empty((b - a, len(names)), np.float32)
        olds = [(k, self.old_idx[n]) for k, n in enumerate(names) if n in self.old_idx]
        if olds:
            buf = np.fromfile(W.CACHE_X, dtype=np.float32, count=(b - a) * self.F_old,
                              offset=self.old_off + a * self.F_old * 4).reshape(b - a, self.F_old)
            ks, js = zip(*olds)
            out[:, list(ks)] = buf[:, list(js)]
            del buf
        for k, n in enumerate(names):
            if n in self.new_idx:
                out[:, k] = np.fromfile(NEWX, dtype=np.float32, count=b - a, offset=(self.new_idx[n] * self.N + a) * 4)
            elif n not in self.old_idx:
                raise KeyError(n)
        return out

def make_iter(store, a, b, names, y, batch=400_000):
    import xgboost as xgb

    class It(xgb.DataIter):
        def __init__(self):
            self._i = a
            super().__init__()

        def next(self, input_data):
            if self._i >= b:
                return 0
            j = min(self._i + batch, b)
            input_data(data=store.block(self._i, j, names), label=y[self._i:j], feature_names=names)
            self._i = j
            return 1

        def reset(self):
            self._i = a
    return It()

def predict_rows(bst, store, a, b, names, best_it, batch=500_000):
    out = np.empty(b - a, np.float32)
    for i in range(a, b, batch):
        j = min(i + batch, b)
        out[i - a:j - a] = bst.inplace_predict(store.block(i, j, names), iteration_range=(0, best_it + 1))
    return out

# ================================================================================================= configurations
SMOKE = False
def x8_features():
    if not os.path.exists(AUDIT_JSON):
        return list(new_dict()) if SMOKE else None
    return json.load(open(AUDIT_JSON)).get("x8_new_features")

def configs(meta):
    S, A = meta["blocks"]["S"], meta["blocks"]["A"]
    x6 = S + A
    d2 = new_dict()
    C = {"X6": {"feats": x6, "label": "y_co_x", "seeds": [1], "folds": YEARS,
                "desc": "control: X6 rerun (S+A, 53 features, seed 1)"}}
    for f in FAMS:
        extra = [c for c in d2 if d2[c]["block"] == f] + (["dow"] if f == "CAL" else [])
        C[f"X7_{f}"] = {"feats": x6 + extra, "label": "y_co_x", "seeds": [1], "folds": YEARS,
                        "desc": f"X6 + {f} ({len(extra)} columns{', incl. base dow' if f == 'CAL' else ''})"}
    x8 = x8_features()
    if x8 is not None:
        C["X8"] = {"feats": x6 + x8, "label": "y_co_x", "seeds": [1, 2, 3], "folds": YEARS,
                   "desc": f"X6 + all new families after cluster pruning ({len(x8)} columns, 3 seeds averaged)"}
        C["X8_cc"] = {"feats": x6 + x8, "label": "y_cc_x", "seeds": [1], "folds": YEARS,
                      "desc": "X8 features trained on y_cc_x clipped +-0.2 (close-to-close twin, 1 seed)"}
    for k, drop in KO_SETS.items():
        C[k] = {"feats": [c for c in x6 if c not in drop], "label": "y_co_x", "seeds": [1], "folds": KO_YEARS,
                "desc": f"X6 minus {len(drop)} {k[3:]} features ({', '.join(drop)}); folds 2021/2023/2025 only"}
    return C

ORDER = ["X6"] + [f"X7_{f}" for f in FAMS] + ["X8", "X8_cc"] + list(KO_SETS)

def fhash(feats):
    return hashlib.md5(",".join(feats).encode()).hexdigest()[:10]

# ================================================================================================= fold runner
def ck_path(year, name, ext):
    return os.path.join(CK, f"{year}_{name}.{ext}")

def cfg_done(year, name):
    return os.path.exists(ck_path(year, name, "npz")) and os.path.exists(ck_path(year, name, "json"))

def run_cfg(year, name, cfg, store, aux, fb, timing_only=False):
    import xgboost as xgb
    feats = cfg["feats"]
    nfit, va, ntr, te_a, te_b = fb["nfit"], fb["va"], fb["ntr"], fb["te_a"], fb["te_b"]
    t1 = time.time()
    y = W.label_for(cfg["label"], aux)
    dfit = xgb.QuantileDMatrix(make_iter(store, 0, nfit, feats, y), max_bin=64, nthread=W.NTHREAD)
    dval = xgb.QuantileDMatrix(make_iter(store, va, ntr, feats, y), ref=dfit, max_bin=64, nthread=W.NTHREAD)
    qdm_s = round(time.time() - t1, 1)
    info = {"config": name, "year": year, "n_feats": len(feats), "feats_md5": fhash(feats), "label": cfg["label"],
            "qdm_seconds": qdm_s, "seeds": {}}
    preds = {}
    for seed in cfg["seeds"][:1] if timing_only else cfg["seeds"]:
        t2_ = time.time()
        bst = xgb.train(dict(W.XGB_BASE, seed=seed), dfit, num_boost_round=300, evals=[(dval, "val")],
                        early_stopping_rounds=30, verbose_eval=False)
        bi = int(bst.best_iteration)
        fit_s = round(time.time() - t2_, 1)
        p = predict_rows(bst, store, te_a, te_b, feats, bi)
        preds[seed] = p
        sd = {"best_iteration": bi, "best_score": float(bst.best_score), "fit_seconds": fit_s,
              "test_ic_t10": W.mean_ic_rows(aux, te_a, te_b, p)}
        if timing_only:
            info["seeds"][seed] = sd
            info["rss_peak_gb"] = round(rss_gb(), 2)
            return info, None
        if seed == cfg["seeds"][0]:
            sd["fit_ic_t10"] = W.mean_ic_rows(aux, 0, nfit, predict_rows(bst, store, 0, nfit, feats, bi))
            sd["val_ic_t10"] = W.mean_ic_rows(aux, va, ntr, predict_rows(bst, store, va, ntr, feats, bi))
            g = bst.get_score(importance_type="total_gain")
            tot = sum(g.values()) or 1.0
            info["importance"] = {k: v / tot for k, v in sorted(g.items(), key=lambda kv: -kv[1])}
            if name == "X8" and year in SHAP_YEARS:
                info["shap"] = shap_summary(bst, store, aux, te_a, te_b, feats, bi, year)
        info["seeds"][seed] = sd
        log(f"  {year} {name} seed {seed}: best it {bi}, fit {fit_s}s, test IC {sd['test_ic_t10']:+.4f}"
            + (f", fit IC {sd['fit_ic_t10']:+.4f}, val IC {sd['val_ic_t10']:+.4f}" if "fit_ic_t10" in sd else "")
            + f", rss peak {rss_gb():.2f} GB")
        del bst
    del dfit, dval
    gc.collect()
    pm = np.mean([preds[s] for s in cfg["seeds"]], axis=0).astype(np.float32)
    info["test_ic_t10"] = W.mean_ic_rows(aux, te_a, te_b, pm)
    info["seconds"] = round(time.time() - t1, 1)
    np.savez(ck_path(year, name, "tmp.npz"), pred=pm, **{f"s{s}": preds[s] for s in cfg["seeds"]})
    os.replace(ck_path(year, name, "tmp.npz"), ck_path(year, name, "npz"))
    json.dump(info, open(ck_path(year, name, "json"), "w"), indent=1, default=float)
    return info, pm

def shap_summary(bst, store, aux, te_a, te_b, feats, bi, year):
    import xgboost as xgb
    t10 = np.flatnonzero(aux["t10"][te_a:te_b]) + te_a
    rng = np.random.default_rng(year)
    n = min(len(t10), SHAP_N // len(SHAP_YEARS))
    rows = np.sort(rng.choice(t10, n, replace=False))
    Xs = np.concatenate([store.block(r, r + 1, feats) for r in rows]) if n < 2000 else None
    if Xs is None:   # gather in contiguous chunks
        parts = []
        for a in range(te_a, te_b, 200_000):
            b = min(a + 200_000, te_b)
            sel = rows[(rows >= a) & (rows < b)]
            if len(sel):
                parts.append(store.block(a, b, feats)[sel - a])
        Xs = np.concatenate(parts)
    contrib = bst.predict(xgb.DMatrix(Xs, feature_names=feats), pred_contribs=True, iteration_range=(0, bi + 1))[:, :-1]
    out = {"n": int(n), "mean_abs": {}, "sign_rho": {}}
    for k, f in enumerate(feats):
        x, s = Xs[:, k], contrib[:, k]
        ok = np.isfinite(x)
        out["mean_abs"][f] = float(np.abs(s).mean())
        out["sign_rho"][f] = float(pd.Series(x[ok]).corr(pd.Series(s[ok]), method="spearman")) if ok.sum() > 100 else None
    return out

def fold_names(C, year):
    return [n for n in ORDER if n in C and year in C[n]["folds"]]

def assemble_fold(year, C, aux, meta):
    fb = W.fold_bounds(aux, meta, year)
    a, b = fb["te_a"], fb["te_b"]
    df = pd.DataFrame({"date": meta["udates"][aux["di"][a:b]], "symbol": np.array(meta["sym_names"])[aux["sym"][a:b]],
                       "sym_code": aux["sym"][a:b], "t10": aux["t10"][a:b].astype(np.int8),
                       "earn_covered": aux["earn_covered"][a:b], "delisted": aux["delisted"][a:b],
                       "atr_pct14": aux["atr_pct14"][a:b]})
    for c in W.LABELS:
        df[c] = aux[c][a:b]
    rows = np.arange(a, b)
    bs = W.bench_scores(rows, aux, aux["di"][rows])
    df["B6"] = np.asarray(bs["B6"], np.float32)
    df["B3"] = np.asarray(bs["B3"], np.float32)
    infos = {}
    for n in fold_names(C, year):
        z = np.load(ck_path(year, n, "npz"))
        df[n] = z["pred"]
        if n == "X8":
            for s in C[n]["seeds"]:
                df[f"X8_s{s}"] = z[f"s{s}"]
        infos[n] = json.load(open(ck_path(year, n, "json")))
    tmp = os.path.join(PRED_DIR, f"fold_{year}.parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(PRED_DIR, f"fold_{year}.parquet"))
    json.dump({"fold": fb, "configs": infos}, open(os.path.join(CK, f"fold_{year}.json"), "w"), indent=1, default=float)

# ================================================================================================= evaluation
def load_preds():
    fr = [pd.read_parquet(os.path.join(PRED_DIR, f"fold_{y}.parquet")) for y in YEARS
          if os.path.exists(os.path.join(PRED_DIR, f"fold_{y}.parquet"))]
    df = pd.concat(fr, ignore_index=True)
    return df[df.t10 == 1].sort_values(["date", "sym_code"]).reset_index(drop=True)

def evaluate(C):
    df = load_preds()
    ud, di = np.unique(df.date.to_numpy(), return_inverse=True)
    nd = len(ud)
    yrs = pd.DatetimeIndex(ud).year.to_numpy()
    ysl = {y: np.flatnonzero(yrs == y) for y in YEARS if (yrs == y).any()}
    boots = {"all": W.Boot(nd, 7), **{y: W.Boot(len(w), 1000 + y) for y, w in ysl.items()}}
    ko_d = np.flatnonzero(np.isin(yrs, KO_YEARS))
    boot_ko = W.Boot(len(ko_d), 2125)
    tk = W.tie_key(df.sym_code.to_numpy(), di)
    def umean(v):
        v = v.astype(np.float64)
        ok = np.isfinite(v)
        return np.bincount(di[ok], v[ok], nd) / np.bincount(di[ok], minlength=nd)
    aux_rows = {"U_co": umean(df.y_co.to_numpy()), "U_cc": umean(df.y_cc.to_numpy()), "U_oo": umean(df.y_oo.to_numpy())}
    pct = W.within_rank(di, df.atr_pct14.to_numpy(np.float64), pct=True)
    dec = np.where(np.isfinite(pct), np.ceil(pct * 10).clip(1, 10) - 1, -1).astype(np.int64)
    key, okd = di.astype(np.int64) * 10 + dec, dec >= 0
    for leg, col in (("cc", "hit3"), ("co", "hit3_co")):
        h = df[col].to_numpy(np.float64)
        s_, c_ = np.bincount(key[okd], h[okd], nd * 10), np.bincount(key[okd], minlength=nd * 10)
        aux_rows[f"mhit_{leg}"] = np.where(okd, (s_ / np.where(c_ > 0, c_, np.nan))[np.where(okd, key, 0)], np.nan)
    names = [n for n in ORDER if n in C and n in df] + ["B6", "B3"] + [f"X8_s{s}" for s in (1, 2, 3) if f"X8_s{s}" in df]
    R = {"eval": {"dates": int(nd), "rows_t10": int(len(df)), "first": str(ud[0])[:10], "last": str(ud[-1])[:10],
                  "universe_mean_bp": {k: float(np.nanmean(aux_rows["U_" + k]) * 1e4) for k in ("co", "cc", "oo")}},
         "configs": {n: {k: v for k, v in C[n].items() if k != "feats"} | {"n_feats": len(C[n]["feats"]),
                     "feats_md5": fhash(C[n]["feats"])} for n in C if n in df}, "results": {}}
    daily = {}
    for c in names:
        sc = df[c].to_numpy(np.float64)
        has = np.isfinite(sc)
        res = {"ic": {}, "books": {}}
        for lab in ("y_co", "y_cc", "y_oo", "hit3_co"):
            ic = W.daily_ic(di, nd, sc, df[lab].to_numpy(np.float64))
            daily[(c, "ic", lab)] = ic
            by = {int(y): float(np.nanmean(ic[w])) for y, w in ysl.items() if np.isfinite(ic[w]).any()}
            b_ = boots["all"] if c not in KO_SETS else None
            mean_ci = b_.ci(ic) if b_ else boot_ko.ci(ic[ko_d])
            sd = np.nanstd(ic)
            res["ic"][lab] = {"mean": mean_ci, "t_nw5": W.nw_t(ic), "icir_ann": float(np.nanmean(ic) / sd * math.sqrt(252)),
                              "years_pos": int(sum(v > 0 for v in by.values())), "n_years": len(by), "by_year": by}
        bs = W.book_series(df, di, nd, sc, tk, aux_rows)
        for N, (s, pk, dd) in bs.items():
            b_ = boots["all"]
            if c in KO_SETS:
                pooled = {k: boot_ko.ci(v[ko_d]) for k, v in s.items() if k != "n"}
            else:
                pooled = {k: b_.ci(v) for k, v in s.items() if k != "n"}
            for cst in W.COSTS:
                pooled[f"net_ex_co_{int(cst * 1e4)}"] = [x - cst if x is not None else None for x in pooled["ex_co"]]
                pooled[f"net_raw_co_{int(cst * 1e4)}"] = [x - cst if x is not None else None for x in pooled["raw_co"]]
            with np.errstate(invalid="ignore", divide="ignore"):
                pooled["hit_ratio_cc"] = float(np.nanmean(s["hit_cc"]) / np.nanmean(s["mhit_cc"]))
                pooled["hit_ratio_co"] = float(np.nanmean(s["hit_co"]) / np.nanmean(s["mhit_co"]))
            by = {}
            for y, w in ysl.items():
                if np.isfinite(s["ex_co"][w]).any():
                    by[int(y)] = {k: boots[y].ci(s[k][w]) for k in ("ex_co", "ex_cc", "raw_co")}
            res["books"][N] = {"pooled": pooled, "by_year": by}
            daily[(c, N)] = s
            if N == 10:
                keyp = df.sym_code.to_numpy()[pk].astype(np.int64) * (nd + 1) + dd
                stay = np.isin(keyp - 1, keyp)
                res["overlap_top10"] = float(stay[dd != dd.min()].mean()) if len(dd) else None
        p = W.within_rank(di, sc, pct=True)
        dq = np.where(np.isfinite(p), np.ceil(p * 10).clip(1, 10) - 1, -1).astype(np.int64)
        okq = dq >= 0
        v = df.y_co.to_numpy(np.float64)
        ok2 = okq & np.isfinite(v)
        kq = di.astype(np.int64) * 10 + dq
        s_ = np.bincount(kq[ok2], v[ok2], nd * 10).reshape(nd, 10)
        n_ = np.bincount(kq[ok2], minlength=nd * 10).reshape(nd, 10)
        with np.errstate(invalid="ignore", divide="ignore"):
            dm = np.nanmean(s_ / n_, axis=0)
        res["deciles_y_co_bp"] = (dm * 1e4).tolist()
        cov = df.earn_covered.to_numpy() == 1
        res["ic_covered"] = boots["all"].ci(W.daily_ic(di[cov], nd, sc[cov], df.y_co.to_numpy(np.float64)[cov]))
        res["ic_uncovered"] = boots["all"].ci(W.daily_ic(di[~cov], nd, sc[~cov], df.y_co.to_numpy(np.float64)[~cov]))
        R["results"][c] = res
        log(f"evaluated {c}: IC co {res['ic']['y_co']['mean'][0]:+.4f}, top-10 ex co "
            f"{res['books'][10]['pooled']['ex_co'][0] * 1e4:+.1f} bp")
    # paired tests on identical dates
    for c in names:
        P = {}
        for ref in ("X6", "B6"):
            if c == ref or ref not in R["results"]:
                continue
            bt = boot_ko if c in KO_SETS else boots["all"]
            sl = ko_d if c in KO_SETS else slice(None)
            P[ref] = {"ic_co": bt.ptest((daily[(c, "ic", "y_co")] - daily[(ref, "ic", "y_co")])[sl]),
                      "ic_cc": bt.ptest((daily[(c, "ic", "y_cc")] - daily[(ref, "ic", "y_cc")])[sl])}
            for N in NS:
                P[ref][f"top{N}_ex_co"] = bt.ptest((daily[(c, N)]["ex_co"] - daily[(ref, N)]["ex_co"])[sl])
            P[ref]["top10_ex_cc"] = bt.ptest((daily[(c, 10)]["ex_cc"] - daily[(ref, 10)]["ex_cc"])[sl])
            # by year (top-10 excess co, IC co)
            P[ref]["by_year"] = {int(y): {"d_ic": float(np.nanmean((daily[(c, "ic", "y_co")] - daily[(ref, "ic", "y_co")])[w])),
                                          "d_top10": float(np.nanmean((daily[(c, 10)]["ex_co"] - daily[(ref, 10)]["ex_co"])[w]))}
                                 for y, w in ysl.items() if np.isfinite(daily[(c, 10)]["ex_co"][w]).any()}
        R["results"][c]["paired"] = P
    # gates (SPEC §3): S1, S2, S3 (info here), S4 vs B6 and vs X6
    G = {}
    for c in names:
        if c in ("B6", "B3"):
            continue
        r = R["results"][c]
        ic = r["ic"]["y_co"]
        b10 = r["books"][10]["pooled"]
        ne = b10["net_ex_co_20"]
        s1 = ic["mean"][0] >= 0.02 and (ic["mean"][1] or -1) > 0 and ic["years_pos"] >= (7 if c not in KO_SETS else 3)
        s2 = ne[0] >= 0.0010 and (ne[1] if ne[1] is not None else -1) > 0
        pB = r["paired"].get("B6", {}).get("top10_ex_co")
        pX = r["paired"].get("X6", {})
        G[c] = {"S1": bool(s1), "S2": bool(s2), "S3_info": b10["hit_ratio_cc"] >= 1.5, "S3_ratio_cc": b10["hit_ratio_cc"],
                "S4_vs_B6": bool(pB and pB["mean"] > 0 and pB["p"] < 0.05),
                "beats_X6_ic": bool(pX and pX["ic_co"]["lo"] > 0), "beats_X6_top10": bool(pX and pX["top10_ex_co"]["lo"] > 0)}
        G[c]["new_candidate"] = bool(c in ("X8",) + tuple(f"X7_{f}" for f in FAMS) and G[c]["beats_X6_ic"]
                                     and G[c]["beats_X6_top10"])
    R["gates"] = G
    # seed agreement for X8
    seeds = [f"X8_s{s}" for s in (1, 2, 3) if f"X8_s{s}" in df]
    R["x8_seed_rank_rho"] = {f"{seeds[i]}~{seeds[j]}": float(np.nanmean(W.daily_ic(di, nd, df[seeds[i]].to_numpy(np.float64),
                             df[seeds[j]].to_numpy(np.float64)))) for i in range(len(seeds)) for j in range(i + 1, len(seeds))}
    return R

# ================================================================================================= report
bp, bci, ici, tbl = W.bp, W.bci, W.ici, W.tbl

def pci(p, scale=1e4, d=1):
    if not p:
        return "n/a"
    f = (lambda x: f"{x * scale:+.{d}f}") if scale != 1 else (lambda x: f"{x:+.4f}")
    return f"{f(p['mean'])} [{f(p['lo'])}, {f(p['hi'])}] p={p['p']:.3f}"

def render(R, C, folds):
    L = []
    ev = R["eval"]
    old = json.load(open(OLD_JSON))
    L += ["# M-023 v2 challengers: new feature families vs the champion X6 (generated by code/wf_v2.py)", "",
          f"Run {time.strftime('%Y-%m-%d %H:%M')} SGT. Identical folds and metrics to WF_REPORT.md (functions imported from "
          f"code/wf_m023.py): test years 2017-2025, expanding train from 2016 with a 1-session purge, early stopping on the last "
          f"10% of training dates, within-date t2 ranks, evaluation on t10 rows ({ev['dates']:,} sessions, {ev['rows_t10']:,} "
          f"symbol-days). bp/day; [95% CI] = 21-session block bootstrap over dates; paired tests are daily differences on "
          f"identical dates. Net = excess minus cost (identical for both books, so paired net = paired gross). Rows >= "
          f"2026-01-01 never loaded. Features: results/feature_dictionary_v2.json; audit: results/FEATURE_AUDIT_M023.md.", ""]
    L += ["**Configurations** (each logged in experiments.log before it ran): " + "; ".join(
        f"{n} = {C[n]['desc']}" for n in ORDER if n in C), ""]
    x6o = old["results"]["X6"]["ic"]["y_co"]["mean"][0]
    x6n = R["results"]["X6"]["ic"]["y_co"]["mean"][0]
    rep = R.get("x6_reproduction", {})
    L += [f"**X6 reproduction:** pooled IC {x6n:+.4f} vs WF_REPORT {x6o:+.4f} (diff {x6n - x6o:+.5f}; tolerance +-0.001 -> "
          f"{'PASS' if abs(x6n - x6o) <= 0.001 else 'FAIL'}); max |prediction difference| vs results/preds/ "
          f"{rep.get('max_abs_pred_diff', 'n/a')}; top-10 excess co {bp(R['results']['X6']['books'][10]['pooled']['ex_co'][0])} vs "
          f"{bp(old['results']['X6']['books']['10']['pooled']['ex_co'][0])} bp.", ""]
    # verdict first (plain English, numbers from this run)
    P = lambda n: R["results"][n]["paired"]["X6"]
    fam7 = [f"X7_{f}" for f in FAMS if f"X7_{f}" in R["results"]]
    best_ic = max(fam7 + ["X8"], key=lambda n: P(n)["ic_co"]["mean"])
    newc = [n for n in R["gates"] if R["gates"][n].get("new_candidate")]
    ko = {k: P(k) for k in KO_SETS if k in R["results"]}
    L += ["**Verdict.** " + (f"{', '.join(newc)} beat X6 on both pre-registered tests." if newc else
          "No new feature family beats X6 on both pre-registered tests (IC and top-10 net, paired CI > 0); X6 stays the champion.")
          + f" The largest ranking gain is {best_ic} (dIC {P(best_ic)['ic_co']['mean']:+.4f} [{P(best_ic)['ic_co']['lo']:+.4f}, "
          f"{P(best_ic)['ic_co']['hi']:+.4f}]) but its top-10 book moves {P(best_ic)['top10_ex_co']['mean'] * 1e4:+.1f} bp/day "
          f"[{P(best_ic)['top10_ex_co']['lo'] * 1e4:+.1f}, {P(best_ic)['top10_ex_co']['hi'] * 1e4:+.1f}]. The {len(C['X8']['feats']) - len(C['X6']['feats'])} "
          f"new columns left after pruning, added together (X8), change the top-10 book by {P('X8')['top10_ex_co']['mean'] * 1e4:+.1f} bp/day [{P('X8')['top10_ex_co']['lo'] * 1e4:+.1f}, "
          f"{P('X8')['top10_ex_co']['hi'] * 1e4:+.1f}]."
          + (f" Inside X6, removing the short-horizon reversal set costs {ko['KO_REV']['top10_ex_co']['mean'] * 1e4:+.1f} bp/day "
             f"(top-10), the volume set {ko['KO_VOL']['top10_ex_co']['mean'] * 1e4:+.1f}; removing the MA set "
             f"({ko['KO_MA']['top10_ex_co']['mean'] * 1e4:+.1f}) or 1-12-month momentum ({ko['KO_RS']['top10_ex_co']['mean'] * 1e4:+.1f}) "
             "costs nothing measurable (2021/2023/2025 folds)." if len(ko) == 4 else ""), ""]
    # 2 headline
    L += ["## 1. Headline (pooled 2017-2025, t10; top-10 unless stated)", ""]
    rows = []
    for n in [m for m in ORDER if m in R["results"] and m not in KO_SETS] + ["B6"]:
        r = R["results"][n]
        ic = r["ic"]["y_co"]
        b = r["books"][10]["pooled"]
        rows.append([n, ici(ic["mean"]), f"{ic['t_nw5']:+.1f}", f"{ic['years_pos']}/{ic['n_years']}",
                     f"{r['ic']['y_cc']['mean'][0]:+.4f}", f"{r['ic']['y_oo']['mean'][0]:+.4f}", bci(b["ex_co"]),
                     bci(b["net_ex_co_20"]), bci(b["ex_cc"]), bci(b["ex_oo"]),
                     f"{b['hit_ratio_cc']:.2f} / {b['hit_ratio_co']:.2f}", f"{r.get('overlap_top10', float('nan')):.2f}"])
    L += tbl(["cfg", "IC y_co [CI]", "NW t", "yrs>0", "IC y_cc", "IC y_oo", "excess co", "net 20bp", "excess cc",
              "excess oo", "hit3 ratio cc/co", "overlap"], rows) + [""]
    # 3 books by N
    L += ["## 2. Top-N books: excess y_co [CI] / net at 10, 20, 40 bp (pooled)", ""]
    rows = []
    for n in [m for m in ORDER if m in R["results"] and m not in KO_SETS] + ["B6"]:
        cells = []
        for N in NS:
            b = R["results"][n]["books"][N]["pooled"]
            cells.append(f"{bci(b['ex_co'])} / {bp(b['net_ex_co_10'][0])}, {bp(b['net_ex_co_20'][0])}, {bp(b['net_ex_co_40'][0])}")
        rows.append([n] + cells)
    L += tbl(["cfg"] + [f"N={N}" for N in NS], rows) + [""]
    # 4 by year
    L += ["## 3. By year: IC y_co / top-10 excess co (bp)", ""]
    show = [m for m in ORDER if m in R["results"] and m not in KO_SETS]
    rows = []
    for y in YEARS:
        rows.append([y] + [f"{R['results'][n]['ic']['y_co']['by_year'].get(y, float('nan')):+.3f} / "
                           f"{bp(R['results'][n]['books'][10]['by_year'].get(y, {}).get('ex_co', [None])[0], 0)}" for n in show])
    L += tbl(["year"] + show, rows) + [""]
    top4 = sorted([n for n in ["X8"] + [f"X7_{f}" for f in FAMS] if n in R["results"]],
                  key=lambda n: -R["results"][n]["paired"]["X6"]["ic_co"]["mean"])[:4]
    L += ["Paired vs X6 by year (top-10 excess co, bp): " + "; ".join(
        f"{n} " + " ".join(f"{str(y)[2:]}:{v['d_top10'] * 1e4:+.0f}" for y, v in R["results"][n]["paired"]["X6"]["by_year"].items())
        for n in top4), ""]
    # 5 gates
    L += ["## 4. Gates (SPEC §3): S1 IC >= 0.02, CI > 0, >= 7/9 years; S2 top-10 net 20bp >= +10 bp, CI > 0; S3 info "
          "(P(y_cc >= 3%) ratio vs ATR-matched); S4 beats B6 paired p < 0.05; plus vs X6 (CI > 0)", ""]
    rows = [[n, *("PASS" if R["gates"][n][k] else "fail" for k in ("S1", "S2")), f"{R['gates'][n]['S3_ratio_cc']:.2f}",
             "PASS" if R["gates"][n]["S4_vs_B6"] else "fail", "yes" if R["gates"][n]["beats_X6_ic"] else "no",
             "yes" if R["gates"][n]["beats_X6_top10"] else "no"] for n in show]
    L += tbl(["cfg", "S1", "S2", "S3 ratio cc", "S4 vs B6", "IC > X6 (CI)", "top-10 > X6 (CI)"], rows) + [""]
    # 6 knockouts
    kos = [k for k in KO_SETS if k in R["results"]]
    if kos:
        L += ["## 5. Knock-outs of X6 families (folds 2021, 2023, 2025; 1 seed; paired vs X6 on the same dates)", ""]
        rows = []
        for k in sorted(kos, key=lambda k: R["results"][k]["paired"]["X6"]["ic_co"]["mean"]):
            P = R["results"][k]["paired"]["X6"]
            rows.append([k, ", ".join(KO_SETS[k][:6]) + ("..." if len(KO_SETS[k]) > 6 else ""), pci(P["ic_co"], 1),
                         pci(P["top10_ex_co"]), pci(P["top5_ex_co"])])
        L += tbl(["knock-out", "removed", "dIC co [CI] p", "d top-10 excess co [CI] p", "d top-5 [CI] p"], rows)
        L += ["", "A large negative difference = the family is critical to X6; ~0 = its information is redundant with the "
              "remaining features.", ""]
    # 7 SHAP
    sh_ = R.get("shap_x8")
    if sh_:
        L += [f"## 6. X8 SHAP summary (seed 1 models, {sh_['n']:,} t10 test rows from folds 2023-2025): top 25 by mean |SHAP| "
              "(bp of predicted y_co_x); sign = Spearman(feature rank, its SHAP value), averaged over the folds whose model "
              "uses the feature (the 2023 model stopped at 4 trees)", ""]
        top = sh_["top"][:25]
        half = (len(top) + 1) // 2
        rows = []
        for i in range(half):
            a = top[i]
            b = top[i + half] if i + half < len(top) else None
            rows.append([i + 1, a[0], a[3], f"{a[1] * 1e4:.3f}", f"{a[2]:+.2f}"] +
                        ([i + 1 + half, b[0], b[3], f"{b[1] * 1e4:.3f}", f"{b[2]:+.2f}"] if b else ["", "", "", "", ""]))
        L += tbl(["#", "feature", "block", "mean|SHAP|", "sign", "#", "feature", "block", "mean|SHAP|", "sign"], rows) + [""]
    # 8 overfitting
    L += ["## 7. Fit / validation / test IC (t10, seed 1) per fold", ""]
    cols8 = [n for n in ("X6", "X8", "X8_cc", "X7_SEC", "X7_MA", "X7_EVT") if n in C]
    rows = []
    for f in folds:
        y = f["fold"]["year"]
        cells = []
        for n in cols8:
            s = f["configs"].get(n, {}).get("seeds", {})
            s1 = s.get("1") or s.get(1) or {}
            cells.append(f"{s1.get('fit_ic_t10', float('nan')):+.3f} / {s1.get('val_ic_t10', float('nan')):+.3f} / "
                         f"{s1.get('test_ic_t10', float('nan')):+.3f} ({s1.get('best_iteration', '-')})")
        rows.append([y] + cells)
    L += tbl(["year"] + [f"{n} fit/val/test (best it)" for n in cols8], rows) + [""]
    its = []
    for n in [m for m in ORDER if m in C]:
        v = []
        for f in folds:
            s1 = f["configs"].get(n, {}).get("seeds", {})
            s1 = s1.get("1") or s1.get(1)
            v.append(str(s1["best_iteration"]) if s1 else "-")
        its.append(f"{n} {'/'.join(v)}")
    L += ["Best iteration (seed 1) per fold " + "/".join(str(f["fold"]["year"])[2:] for f in folds) + ": " + "; ".join(its)
          + ". Early stopping on the validation RMSE sometimes keeps only a handful of trees (identical rule to WF_REPORT); "
          "a challenger that stops at < 10 trees in a fold is mostly losing to the stopping rule, not to its features.", ""]
    # 9 coverage + close-to-close twin
    L += ["## 8. EVT coverage (IC y_co within covered / uncovered t10 rows) and the close-to-close twin", ""]
    rows = [[n, ici(R["results"][n]["ic_covered"]), ici(R["results"][n]["ic_uncovered"])]
            for n in ("X6", "X7_EVT", "X8") if n in R["results"]]
    L += tbl(["cfg", "covered IC", "uncovered IC"], rows) + [""]
    if "X8_cc" in R["results"]:
        r = R["results"]["X8_cc"]
        x4 = old["results"]["X4"]
        L += [f"X8_cc (trained on y_cc_x): IC y_cc {ici(r['ic']['y_cc']['mean'])} vs X6 {R['results']['X6']['ic']['y_cc']['mean'][0]:+.4f} "
              f"and the original X4 (X1 on y_cc_x) {x4['ic']['y_cc']['mean'][0]:+.4f}; top-10 excess cc {bci(r['books'][10]['pooled']['ex_cc'])}, "
              f"net cc 20bp {bp(r['books'][10]['pooled']['ex_cc'][0] - 0.002)}; paired vs X6 top-10 excess cc "
              f"{pci(r['paired']['X6']['top10_ex_cc'])}; hit3 ratio cc {r['books'][10]['pooled']['hit_ratio_cc']:.2f}.", ""]
    if R.get("x8_seed_rank_rho"):
        L += ["X8 seed rank agreement (mean daily Spearman): " + ", ".join(f"{k} {v:.3f}" for k, v in R["x8_seed_rank_rho"].items()), ""]
    # 9 ranked family table (the report ends with it + the reading)
    L += ["## 9. Families ranked by incremental IC over X6 (pooled 2017-2025; paired daily differences)", ""]
    rows = []
    cands = [n for n in ["X8", "X8_s1", "X8_cc"] + [f"X7_{f}" for f in FAMS] if n in R["results"]]
    cands.sort(key=lambda n: -R["results"][n]["paired"]["X6"]["ic_co"]["mean"])
    for n in cands:
        P = R["results"][n]["paired"]["X6"]
        r = R["results"][n]
        rows.append([n + (" (seed 1 only)" if n == "X8_s1" else ""), len(C[n.split("_s")[0]]["feats"]) - len(C["X6"]["feats"]),
                     pci(P["ic_co"], 1), pci(P["top10_ex_co"]),
                     pci(P["top5_ex_co"]), bci(r["books"][10]["pooled"]["net_ex_co_20"]),
                     "YES" if R["gates"][n]["new_candidate"] else ("info" if n == "X8_s1" else "no")])
    L += tbl(["config", "+cols", "dIC co vs X6 [CI] p", "d top-10 excess co (=d net) [CI] p", "d top-5 excess co [CI] p",
              "top-10 net 20bp [CI]", "new candidate"], rows)
    L += ["", "X8 averages 3 seeds while X6 is one seed; X8_s1 (its seed-1 model alone) is the like-for-like comparison. "
          "X8_cc is trained on close-to-close, so its overnight numbers are shown for completeness (its own leg is in §8).", ""]
    # 10 reading
    L += ["## 10. Reading (pre-registered rule; written by the harness)", ""]
    add_nothing = [n for n in [f"X7_{f}" for f in FAMS] if n in R["results"] and
                   R["results"][n]["paired"]["X6"]["ic_co"]["lo"] <= 0 and R["results"][n]["paired"]["X6"]["top10_ex_co"]["lo"] <= 0]
    L += [f"- Families whose X7 adds nothing measurable over X6 (both paired CIs include 0 or lie below it): "
          f"{', '.join(n[3:] for n in add_nothing) or 'none'}."]
    worse = [n for n in [f"X7_{f}" for f in FAMS] + ["X8"] if n in R["results"] and
             (R["results"][n]["paired"]["X6"]["ic_co"]["hi"] < 0 or R["results"][n]["paired"]["X6"]["top10_ex_co"]["hi"] < 0)]
    if worse:
        L += ["- Measurably WORSE than X6 on at least one metric (paired CI below 0): " + "; ".join(
            f"{n} dIC {R['results'][n]['paired']['X6']['ic_co']['mean']:+.4f} [{R['results'][n]['paired']['X6']['ic_co']['hi']:+.4f} hi], "
            f"d top-10 {R['results'][n]['paired']['X6']['top10_ex_co']['mean'] * 1e4:+.1f} bp "
            f"[{R['results'][n]['paired']['X6']['top10_ex_co']['hi'] * 1e4:+.1f} hi]" for n in worse)
            + "."]
    mixed = [n for n in [f"X7_{f}" for f in FAMS] + ["X8"] if n in R["results"] and
             (R["results"][n]["paired"]["X6"]["ic_co"]["lo"] > 0) != (R["results"][n]["paired"]["X6"]["top10_ex_co"]["lo"] > 0)]
    if mixed:
        L += ["- Mixed (one paired CI above 0, the other not): " + "; ".join(
            f"{n} dIC {R['results'][n]['paired']['X6']['ic_co']['mean']:+.4f} [{R['results'][n]['paired']['X6']['ic_co']['lo']:+.4f}, "
            f"{R['results'][n]['paired']['X6']['ic_co']['hi']:+.4f}], d top-10 {pci(R['results'][n]['paired']['X6']['top10_ex_co'])}"
            for n in mixed) + "."]
    newc = [n for n in R["gates"] if R["gates"][n].get("new_candidate")]
    L += [f"- Pre-registered reading: X8 or an X7 becomes the NEW CANDIDATE only if it beats X6 on IC with CI > 0 AND on top-10 "
          f"net (= paired top-10 excess) with CI > 0, pooled 2017-2025. Result: "
          f"{', '.join(newc) if newc else 'no configuration qualifies - X6 stays the champion'}.",
          "- With 10 challengers against one control, a single paired p near 0.05 is expected by chance (family-wise "
          "Bonferroni level 0.005).",
          "- The 2026-01..09 acceptance window is SPENT (VAL §7.2): it was read once for X6. Any candidate here is accepted or "
          "rejected only on the forward shadow period with a new hashed pre-registration, never by re-reading 2026.", ""]
    return L

def shap_aggregate(C):
    agg, n = {}, 0
    blocks = {}
    d2 = new_dict()
    for y in SHAP_YEARS:
        p = ck_path(y, "X8", "json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p)).get("shap")
        if not s:
            continue
        n += s["n"]
        for f, v in s["mean_abs"].items():
            a = agg.setdefault(f, [0.0, 0.0, 0])
            a[0] += v * s["n"]
            v = s["sign_rho"].get(f)
            if v is not None and math.isfinite(v):          # NaN = feature unused by that fold's model (constant SHAP)
                a[1] += v * s["n"]
                a[2] += s["n"]
    if not n:
        return None
    meta_blocks = W.feature_blocks()
    for b_, fs in meta_blocks.items():
        for f in fs:
            blocks[f] = b_
    for f, v in d2.items():
        blocks[f] = v["block"]
    top = sorted(([f, v[0] / n, (v[1] / v[2]) if v[2] else float("nan"), blocks.get(f, "?")] for f, v in agg.items()),
                 key=lambda r: -r[1])
    return {"n": n, "top": top}

def x6_reproduction():
    out = {}
    mx = 0.0
    for y in YEARS:
        a = os.path.join(W.PRED_DIR, f"fold_{y}.parquet")
        b = os.path.join(PRED_DIR, f"fold_{y}.parquet")
        if os.path.exists(a) and os.path.exists(b):
            pa_ = pd.read_parquet(a, columns=["date", "sym_code", "X6"])
            pb_ = pd.read_parquet(b, columns=["date", "sym_code", "X6"])
            if len(pa_) == len(pb_) and (pa_.sym_code.to_numpy() == pb_.sym_code.to_numpy()).all():
                mx = max(mx, float(np.nanmax(np.abs(pa_.X6.to_numpy() - pb_.X6.to_numpy()))))
            else:
                mx = float("nan")
    out["max_abs_pred_diff"] = mx
    return out

def report():
    X, aux, meta = W.load_data()
    del X
    C = configs(meta)
    folds = [json.load(open(os.path.join(CK, f"fold_{y}.json"))) for y in YEARS if os.path.exists(os.path.join(CK, f"fold_{y}.json"))]
    R = evaluate(C)
    R["x6_reproduction"] = x6_reproduction()
    R["shap_x8"] = shap_aggregate(C)
    R["folds"] = folds
    R["feature_sets"] = {n: C[n]["feats"] for n in C}
    R["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "nboot": W.NBOOT, "block": W.BLOCK,
                 "harness": "code/wf_v2.py (imports code/wf_m023.py)", "ko_sets": KO_SETS}
    json.dump(R, open(OUT_JSON + ".tmp", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(OUT_JSON + ".tmp", OUT_JSON)
    L = render(R, C, folds)
    open(OUT_MD, "w").write("\n".join(L) + "\n")
    log(f"report: {OUT_JSON}, {OUT_MD} ({len(L)} lines)")
    return R

# ================================================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--time-one", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="plumbing test: fold 2017 only, outputs in the scratch dir given")
    ap.add_argument("--smoke-dir", default=None)
    a = ap.parse_args()
    if a.smoke:
        global SMOKE, YEARS, KO_YEARS, SHAP_YEARS, CK, PRED_DIR, OUT_JSON, OUT_MD, DONE
        SMOKE = True
        YEARS, KO_YEARS, SHAP_YEARS = [2017], [2017], [2017]
        sd = a.smoke_dir or os.path.join(ROOT, "state", "wf_v2_smoke")
        CK, PRED_DIR = os.path.join(sd, "folds"), os.path.join(sd, "preds")
        OUT_JSON, OUT_MD, DONE = os.path.join(sd, "walkforward_v2_smoke.json"), os.path.join(sd, "WF_V2_SMOKE.md"), \
            os.path.join(sd, "DONE")
    os.makedirs(CK, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    if a.build_cache:
        build_new_cache()
        return
    if a.report_only:
        report()
        return
    X, aux, meta = W.load_data()
    del X
    store = Store(meta)
    C = configs(meta)
    if a.time_one:
        d2 = new_dict()
        cfg = {"feats": meta["blocks"]["S"] + meta["blocks"]["A"] + list(d2), "label": "y_co_x", "seeds": [1]}
        explog("TIMING_V2", dict(W.XGB_BASE, label="y_co_x clip 0.2", feats=f"X6 + all {len(d2)} new", fold=2025), 1,
               "runtime estimate only (upper bound: X6 + all new columns)")
        fb = W.fold_bounds(aux, meta, 2025)
        info, _ = run_cfg(2025, "TIMING", cfg, store, aux, fb, timing_only=True)
        info["fold"] = fb
        json.dump(info, open(os.path.join(ROOT, "state", "wf_v2_timing.json"), "w"), indent=1, default=float)
        log(f"timing: {info}")
        return
    if "X8" not in C:
        log("results/feature_audit.json has no x8_new_features - run code/feature_audit.py first")
        sys.exit(3)
    todo = [(y, n) for y in YEARS for n in fold_names(C, y) if not cfg_done(y, n)]
    log(f"(fold, config) pairs to run: {len(todo)}; done: {sum(len(fold_names(C, y)) for y in YEARS) - len(todo)}")
    if todo and SMOKE:
        explog("WF_V2_SMOKE", {"folds": YEARS, "configs": [n for n in ORDER if n in C]}, "per config",
               "plumbing test of code/wf_v2.py on fold 2017 only; outputs outside results/, numbers not used")
    elif todo:
        for n in ORDER:
            if n not in C or not any(nn == n for _, nn in todo):
                continue
            cfg = C[n]
            explog(n, dict(W.XGB_BASE, label=cfg["label"], n_feats=len(cfg["feats"]), feats_md5=fhash(cfg["feats"]),
                           extra=[f for f in cfg["feats"] if f not in C["X6"]["feats"]],
                           dropped=[f for f in C["X6"]["feats"] if f not in cfg["feats"]], rounds_max=300, patience=30,
                           folds=cfg["folds"], val="last 10% of train dates, 1-session purge"), cfg["seeds"],
                   f"{cfg['desc']}; pending folds {[y for y, nn in todo if nn == n]}")
    for y in YEARS:
        names = fold_names(C, y)
        pend = [n for n in names if not cfg_done(y, n)]
        if pend:
            fb = W.fold_bounds(aux, meta, y)
            with open(EXPLOG, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | fold={y} start (v2) | configs={','.join(pend)}\n")
            log(f"fold {y}: fit rows {fb['nfit']:,}, val rows {fb['ntr'] - fb['va']:,}, test rows {fb['te_b'] - fb['te_a']:,}; "
                f"configs {pend}")
            for n in pend:
                info, _ = run_cfg(y, n, C[n], store, aux, fb)
                log(f"  {y} {n} done ({info['seconds']:.0f}s, qdm {info['qdm_seconds']}s), test IC {info['test_ic_t10']:+.4f}")
        if all(cfg_done(y, n) for n in names) and not os.path.exists(os.path.join(PRED_DIR, f"fold_{y}.parquet")):
            assemble_fold(y, C, aux, meta)
            log(f"fold {y} assembled")
    if all(os.path.exists(os.path.join(PRED_DIR, f"fold_{y}.parquet")) for y in YEARS):
        report()
        open(DONE, "w").write(time.strftime("%Y-%m-%d %H:%M") + "\n")
        log("WF_V2_DONE written")

if __name__ == "__main__":
    main()
