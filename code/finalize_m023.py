#!/usr/bin/env python3
"""M-023 finalize: train the FROZEN champion X6 (3 seeds) on every labelled t2 row of data/dataset_m023.parquet, for
SHADOW (paper) scoring only. VAL_M-023_v1 rated the model NOT FIT; VAL §7.1 permits shadow scoring with the frozen 3-seed
X6 and nothing else. No hyperparameter is chosen here: the configuration is the pre-registered X6 of SPEC §3 / wf_m023.py.

X6 = XGBoost regressor (tree_method hist, max_depth 4, eta 0.03, min_child_weight 200, subsample 0.8, colsample_bytree 0.8,
max_bin 64, <= 300 rounds, early stopping patience 30 on the last 10% of training dates with a 1-session purge between fit
and validation) on within-date percentile ranks (population = all t2 rows of the date; NaN stays NaN; pandas
rank(method="average", pct=True)) of the 53 S + A features; target y_co_x clipped to +-0.2.

Outputs: models/x6_s{1,2,3}.json (boosters sliced to best_iteration + 1 trees), models/hist_offset.json (training-panel
history length vs the production source, used by score_shadow.py for the hist_days feature), models/manifest.json.
The run is logged in experiments.log BEFORE any data is read.

Usage: OMP_NUM_THREADS=6 python3 code/finalize_m023.py            (~10 min, peak RSS ~3-4 GB)
"""
import gc, hashlib, json, os, platform, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TV = os.path.dirname(ROOT)
DS = os.path.join(ROOT, "data", "dataset_m023.parquet")
DS_META = os.path.join(ROOT, "results", "dataset_meta.json")
DICTF = os.path.join(ROOT, "results", "feature_dictionary.json")
MODELS = os.path.join(ROOT, "models")
EXPLOG = os.path.join(ROOT, "experiments.log")
OHLCV = os.path.join(TV, "sp500-dashboard", "data", "ohlcv.parquet")
PARAMS = {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "max_depth": 4, "eta": 0.03,
          "min_child_weight": 200, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 64, "nthread": 6}
ROUNDS, PATIENCE, CLIP, SEEDS = 300, 30, 0.2, (1, 2, 3)
T0 = time.time()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.1f}s] {m}", flush=True)


def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9      # macOS: bytes


def md5_file(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def feature_list():
    """X6 inputs in model order: block S then block A (dataset_meta order == feature_dictionary order, asserted)."""
    blocks = json.load(open(DS_META))["model_feature_blocks"]
    feats = blocks["S"] + blocks["A"]
    fd = json.load(open(DICTF))
    alt = [k for k, v in fd.items() if v.get("block") == "S"] + [k for k, v in fd.items() if v.get("block") == "A"]
    assert feats == alt, "dataset_meta and feature_dictionary disagree on the S+A list"
    assert len(feats) == 53, len(feats)
    return feats


def daily_ic(di, x, y, min_names=20):
    """Mean daily Spearman IC (ranks within date; dates with < min_names pairs skipped)."""
    m = np.isfinite(x) & np.isfinite(y)
    d = di[m]
    rx = pd.Series(x[m]).groupby(d).rank(method="average").to_numpy()
    ry = pd.Series(y[m]).groupby(d).rank(method="average").to_numpy()
    nd = int(d.max()) + 1
    n = np.bincount(d, minlength=nd).astype(float)
    sx, sy = np.bincount(d, rx, nd), np.bincount(d, ry, nd)
    sxx, syy, sxy = np.bincount(d, rx * rx, nd), np.bincount(d, ry * ry, nd), np.bincount(d, rx * ry, nd)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
    ic[(n < min_names) | ~np.isfinite(ic)] = np.nan
    return float(np.nanmean(ic)), int(np.isfinite(ic).sum())


def hist_offsets(cutoff):
    """delta(sym) = training hist_days at the symbol's last dataset row - bars of the production source (ohlcv.parquet,
    valid OHLC) up to that date. score_shadow.py sets hist_days = production bar count + delta, so the feature keeps the
    training panel's meaning (the growth-model panel holds ~2,300 more pre-2016 bars per name than ohlcv.parquet)."""
    import duckdb
    last = pq.read_table(DS, columns=["date", "symbol", "hist_days"]).to_pandas()     # date-sorted (asserted in main)
    last = last.groupby("symbol", sort=False, observed=True).tail(1).copy()
    last["symbol"] = last.symbol.astype(str)
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    con.register("lastrows", last[["symbol", "date"]])
    q = (f"SELECT o.symbol, count(*) AS n FROM read_parquet('{OHLCV}') o JOIN lastrows l ON o.symbol = l.symbol "
         f"WHERE o.date <= l.date AND o.open > 0 AND o.high > 0 AND o.low > 0 AND o.close > 0 GROUP BY 1")
    n = con.execute(q).df()
    con.close()
    m = last.merge(n, on="symbol", how="inner")
    m = m[m.date >= pd.Timestamp(cutoff) - pd.Timedelta(days=45)]       # live names only (production never sees the rest)
    delta = (m.hist_days.round().astype(np.int64) - m.n.astype(np.int64))
    return {"cutoff": str(pd.Timestamp(cutoff).date()), "n_symbols": int(len(m)),
            "delta_median": float(np.median(delta)) if len(delta) else None,
            "method": "hist_days(score) = count of valid ohlcv.parquet bars <= t + delta[symbol]; symbols absent here "
                      "use the production count alone",
            "delta": dict(zip(m.symbol.tolist(), delta.astype(int).tolist()))}


def main():
    import xgboost as xgb
    feats = feature_list()
    os.makedirs(MODELS, exist_ok=True)
    cmd = "OMP_NUM_THREADS=6 python3 code/finalize_m023.py " + " ".join(sys.argv[1:])
    with open(EXPLOG, "a") as f:            # logged before any data is read (SPEC §1)
        for s in SEEDS:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | config=X6_FINAL | params="
                    f"{json.dumps(dict(PARAMS, rounds=ROUNDS, patience=PATIENCE, label='y_co_x clip 0.2', blocks='SA'), sort_keys=True)}"
                    f" | seed={s} | cmd={cmd.strip()} | frozen X6 refit on ALL labelled t2 rows 2016-01-04..2026-09-03 for "
                    f"SHADOW scoring only (VAL_M-023_v1 §7.1, NOT FIT); val = last 10% of train dates, 1-session purge\n")
    log(f"X6 finalize: {len(feats)} features, seeds {SEEDS}; logged in experiments.log")

    t = pq.read_table(DS, columns=["date", "t2", "t10", "y_co", "y_co_x"])
    dates = t.column("date").to_numpy()
    assert (np.diff(dates.astype("int64")) >= 0).all(), "dataset not date-sorted"
    t2 = t.column("t2").to_numpy() == 1
    pop = np.flatnonzero(t2)                                    # ranking population: every t2 row of the date
    udates, di_pop = np.unique(dates[pop], return_inverse=True)
    y_pop = t.column("y_co_x").to_numpy()[pop]
    keep = np.isfinite(y_pop)                                   # training rows: label present
    di = di_pop[keep].astype(np.int64)
    y = y_pop[keep].astype(np.float32)
    t10 = (t.column("t10").to_numpy()[pop] == 1)[keep]
    yco = t.column("y_co").to_numpy()[pop][keep].astype(np.float64)
    n_unlab = int((~keep).sum())
    del t, y_pop
    N, F = int(keep.sum()), len(feats)
    log(f"t2 rows {len(pop):,} ({len(udates)} dates {str(udates[0])[:10]}..{str(udates[-1])[:10]}); labelled {N:,}; "
        f"unlabelled (ranked, not trained) {n_unlab:,}")

    X = np.empty((N, F), np.float32)
    pf = pq.ParquetFile(DS)
    for j, c in enumerate(feats):
        v = pf.read(columns=[c]).column(0).to_numpy()[pop]
        r = pd.Series(v).groupby(di_pop, sort=False).rank(method="average", pct=True).to_numpy(np.float32)
        X[:, j] = r[keep]
        if j % 10 == 0:
            log(f"  ranked {j + 1}/{F} ({c}); rss peak {rss_gb():.2f} GB")
    del v, r, di_pop, pop
    gc.collect()

    trd = np.unique(di)
    nval = int(round(0.1 * len(trd)))
    val_first, fit_last = trd[len(trd) - nval], trd[len(trd) - nval - 2]       # 1-session purge
    nfit = int(np.searchsorted(di, fit_last, side="right"))
    va = int(np.searchsorted(di, val_first, side="left"))
    assert di[nfit - 1] < di[va] and va > nfit
    win = {"train_first": str(udates[trd[0]])[:10], "train_last": str(udates[trd[-1]])[:10],
           "fit_last": str(udates[fit_last])[:10], "val_first": str(udates[val_first])[:10],
           "val_last": str(udates[trd[-1]])[:10], "train_dates": int(len(trd)), "val_dates": nval,
           "purged_date": str(udates[trd[len(trd) - nval - 1]])[:10],
           "fit_rows": nfit, "val_rows": N - va, "purged_rows": va - nfit, "labelled_rows": N}
    log(f"window {win}")
    ycl = np.clip(y, -CLIP, CLIP).astype(np.float32)
    dfit = xgb.QuantileDMatrix(X[:nfit], label=ycl[:nfit], max_bin=64, nthread=6, feature_names=feats)
    dval = xgb.QuantileDMatrix(X[va:], label=ycl[va:], ref=dfit, max_bin=64, nthread=6, feature_names=feats)
    log(f"QuantileDMatrix built; rss peak {rss_gb():.2f} GB")

    seeds, preds, imps = {}, [], []
    Xv = X[va:]
    for s in SEEDS:
        t1 = time.time()
        bst = xgb.train(dict(PARAMS, seed=s), dfit, num_boost_round=ROUNDS, evals=[(dval, "val")],
                        early_stopping_rounds=PATIENCE, verbose_eval=False)
        bi = int(bst.best_iteration)
        sliced = bst[: bi + 1]
        path = os.path.join(MODELS, f"x6_s{s}.json")
        sliced.save_model(path + ".tmp.json")
        os.replace(path + ".tmp.json", path)
        chk = xgb.Booster()
        chk.load_model(path)
        p_full = bst.inplace_predict(Xv[:200_000], iteration_range=(0, bi + 1))
        p_load = chk.inplace_predict(Xv[:200_000])
        dmax = float(np.max(np.abs(p_full - p_load)))
        assert chk.num_boosted_rounds() == bi + 1 and dmax < 1e-6, (chk.num_boosted_rounds(), bi, dmax)
        pv = chk.inplace_predict(Xv).astype(np.float64)
        preds.append(pv)
        ic, nic = daily_ic(di[va:], pv, np.where(t10[va:], yco[va:], np.nan))
        g = chk.get_score(importance_type="total_gain")
        tot = sum(g.values()) or 1.0
        imps.append({k: v / tot for k, v in g.items()})
        seeds[s] = {"file": os.path.basename(path), "md5": md5_file(path), "best_iteration": bi,
                    "best_score_val_rmse": float(bst.best_score), "rounds_trained": int(bst.num_boosted_rounds()),
                    "trees_saved": int(chk.num_boosted_rounds()), "cap_binding": bi >= ROUNDS - 1,
                    "fit_seconds": round(time.time() - t1, 1), "val_ic_t10_y_co": ic, "val_ic_days": nic,
                    "reload_max_abs_diff": dmax}
        log(f"seed {s}: best it {bi} (trained {bst.num_boosted_rounds()}), val rmse {bst.best_score:.6f}, "
            f"val IC t10 {ic:+.4f}, {time.time() - t1:.0f}s, rss peak {rss_gb():.2f} GB")
        del bst, sliced, chk
        gc.collect()
    del dfit, dval
    ens = np.mean(preds, axis=0)
    ic_e, _ = daily_ic(di[va:], ens, np.where(t10[va:], yco[va:], np.nan))
    rho = {}
    for a in range(3):
        for b in range(a + 1, 3):
            rho[f"s{SEEDS[a]}~s{SEEDS[b]}"] = float(pd.Series(preds[a]).corr(pd.Series(preds[b]), method="spearman"))
    imp = {k: float(np.mean([d.get(k, 0.0) for d in imps])) for k in feats}
    log(f"ensemble val IC t10 {ic_e:+.4f}; seed rank rho {rho}")

    log("hist_days offsets vs the production source (ohlcv.parquet)")
    ho = hist_offsets(udates[-1])
    hpath = os.path.join(MODELS, "hist_offset.json")
    json.dump(ho, open(hpath + ".tmp", "w"))
    os.replace(hpath + ".tmp", hpath)
    log(f"hist_offset: {ho['n_symbols']} symbols, median delta {ho['delta_median']}")

    log("dataset md5 ...")
    man = {
        "model": "M-023 X6 (next-day upside ranker; S+A ranks -> XGBoost regressor on y_co_x)",
        "status": "SHADOW ONLY - VAL_M-023_v1 rating NOT FIT (Use A and Use B); no orders, no capital",
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "features": feats, "n_features": F,
        "transform": "within-date percentile rank over all t2 rows of the date: pandas rank(method='average', pct=True), "
                     "NaN stays NaN (XGBoost missing); production: same, over the decision-time t2 universe of day t",
        "label": "y_co_x = open[t+1]/close[t] - 1 minus its t2 within-date mean; clipped to +-0.2 for fitting",
        "params": PARAMS, "num_boost_round_cap": ROUNDS, "early_stopping_patience": PATIENCE, "seeds": list(SEEDS),
        "ensemble": "mean of the 3 seed predictions (raw score; top-N by raw score per date)",
        "training_window": win, "rows": {"t2_labelled": N, "t2_unlabelled_ranked_only": n_unlab},
        "seed_models": {f"s{k}": v for k, v in seeds.items()},
        "ensemble_val_ic_t10_y_co": ic_e, "seed_rank_rho_val": rho,
        "val_note": "validation = the early-stopping window (last 10% of dates) - in-sample for the stopping rule; "
                    "informational only, not a performance claim",
        "importance_total_gain_share_mean": dict(sorted(imp.items(), key=lambda kv: -kv[1])),
        "hist_offset": {"file": "hist_offset.json", "md5": md5_file(hpath), "cutoff": ho["cutoff"],
                        "n_symbols": ho["n_symbols"], "delta_median": ho["delta_median"]},
        "dataset": {"path": "data/dataset_m023.parquet", "md5": md5_file(DS), "bytes": os.path.getsize(DS),
                    "meta_builder_md5": json.load(open(DS_META)).get("builder_md5")},
        "code_md5": md5_file(os.path.abspath(__file__)),
        "versions": {"python": platform.python_version(), "xgboost": xgb.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "frozen_config_source": "SPEC.md §3 (pre-registered 2026-10-06 17:00 SGT) / code/wf_m023.py CONFIGS['X6'] "
                                "(1 seed in the walk-forward; 3 seeds pre-registered and used here, as in VAL §5)",
        "runtime_s": round(time.time() - T0, 1), "peak_rss_gb": round(rss_gb(), 2),
    }
    mpath = os.path.join(MODELS, "manifest.json")
    json.dump(man, open(mpath + ".tmp", "w"), indent=1)
    os.replace(mpath + ".tmp", mpath)
    log(f"manifest -> {mpath}; done in {time.time() - T0:.0f}s, peak rss {rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
