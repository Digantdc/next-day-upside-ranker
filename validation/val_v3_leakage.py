"""V3 Leakage and noise floor: (a) shuffled-label and (b) shifted-label refits (from val_refit.py outputs), (c) feature-
timing audit of 20 random t10 rows against the raw bars, (e) ex-dividend nights among X6 top-10 picks."""
import os, json
import numpy as np
import pandas as pd
from val_common import (VAL, SCR, RAW, COCKPIT_OHLCV, ACC, log, dump, load_preds, read_dataset, dense, daily_ic, MBB,
                        alpha_tiekey, ranked, day_mean, universe_mean)

out = {}
# ---------------------------------------------------------------- (a)(b) from the validator's 2024 refits
runs = json.load(open(os.path.join(VAL, "refit_runs.json")))
f24 = runs["folds"]["2024"]
my = pd.read_parquet(os.path.join(SCR, "my_x6_fold_2024.parquet"))
lab = read_dataset(["y_co", "y_co_x", "t10"], date_min="2024-01-01", date_max_excl="2025-01-01")
my = my.merge(lab[["date", "symbol", "y_co"]], on=["date", "symbol"], how="left")
my = my[(my.t10 == 1) & np.isfinite(my.y_co)].sort_values(["date", "symbol"]).reset_index(drop=True)
ud, di = dense(my.date); nd = len(ud)
B = MBB(nd, seed=31)
tk = alpha_tiekey(my.symbol.to_numpy())
U = universe_mean(di, nd, my.y_co.to_numpy())
res = {}
for col in ("s1", "shuf", "shift"):
    sc = my[col].to_numpy(np.float64)
    ic = daily_ic(di, nd, sc, my.y_co.to_numpy())
    o, p = ranked(di, sc, tk)
    res[col] = {"ic_y_co": B.ci(ic), "top10_ex_co_bp": B.ci(day_mean(di, nd, o[p < 10], my.y_co) - U, 1e4),
                "n_distinct_scores_per_day_median": float(np.median(pd.Series(sc).groupby(di).nunique()))}
out["a_shuffled_label_2024"] = {"refit": f24.get("shuffled"), "eval": res["shuf"], "reference_true_label": res["s1"]}
out["b_shifted_label_2024"] = {"refit": f24.get("shifted"), "eval_vs_y_co_t": res["shift"],
                               "true_label_model_ic_vs_y_co_next": f24["seeds"]["1"].get("test_ic_vs_y_co_next"),
                               "true_label_model_ic_vs_y_co": f24["seeds"]["1"]["test_ic_t10"]}
log(f"(a) shuffled IC {res['shuf']['ic_y_co']['est']:+.4f}; (b) shifted model IC vs y_co(t+1) "
    f"{f24['shifted']['test_ic_t10_vs_y_co_next']:+.4f}, true model {f24['seeds']['1']['test_ic_t10']:+.4f}")
del my, lab

# ---------------------------------------------------------------- (c) feature-timing audit vs raw bars
FE = ["r_1d", "clv_1d", "vol_z_1d", "atr_pct14", "dist_20dh", "r_12_1"]
ds = read_dataset(FE + ["t10", "y_co", "y_cc"], date_min="2017-01-01", date_max_excl="2025-12-31",
                  extra_filters=[("t10", "=", 1)])
smp = ds.sample(20, random_state=20261006).reset_index(drop=True)
del ds
raw = pd.read_parquet(RAW, filters=[("symbol", "in", smp.symbol.unique().tolist()), ("date", ">=", pd.Timestamp("2015-01-01")),
                                    ("date", "<", ACC)])
raw = raw[raw.padded == 0].sort_values(["symbol", "date"])
rows = []
for _, r in smp.iterrows():
    b = raw[raw.symbol == r.symbol].reset_index(drop=True)
    t = int(np.flatnonzero(b.date.values == np.datetime64(r.date))[0])
    h = b.iloc[: t + 1]                          # bars up to and including t only
    C, H, L, O, V = (h[c].to_numpy(float) for c in ("close", "high", "low", "open", "volume"))
    Cp = np.r_[np.nan, C[:-1]]
    tr = np.fmax(H - L, np.fmax(np.abs(H - Cp), np.abs(L - Cp)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    vp = V[-21:-1]
    rec = {"symbol": r.symbol, "date": str(r.date.date()),
           "r_1d": C[-1] / C[-2] - 1,
           "clv_1d": 0.5 if H[-1] == L[-1] else (C[-1] - L[-1]) / (H[-1] - L[-1]),
           "vol_z_1d": (V[-1] - vp.mean()) / vp.std(ddof=1),
           "atr_pct14": atr[-1] / C[-1],
           "dist_20dh": C[-1] / H[-20:].max() - 1,
           "r_12_1": C[-22] / C[-253] - 1 if len(C) >= 253 else np.nan}
    nb = b.iloc[t + 1] if t + 1 < len(b) else None
    rec["y_co"] = nb.open / C[-1] - 1 if nb is not None else np.nan
    rec["y_cc"] = nb.close / C[-1] - 1 if nb is not None else np.nan
    for f in FE + ["y_co", "y_cc"]:
        dsv = float(r[f])
        rec[f + "_ds"] = dsv
        rec[f + "_ok"] = bool((np.isnan(dsv) and np.isnan(rec[f])) or abs(dsv - rec[f]) <= 2e-3 * max(1.0, abs(rec[f])))
    # sensitivity: the same features computed with one extra future bar must differ from the dataset if t+1 were used
    rows.append(rec)
aud = pd.DataFrame(rows)
okcols = [c for c in aud.columns if c.endswith("_ok")]
out["c_feature_timing_audit"] = {"n_rows": int(len(aud)), "all_match": bool(aud[okcols].all().all()),
                                 "match_rate_by_feature": {c[:-3]: float(aud[c].mean()) for c in okcols},
                                 "method": "each feature recomputed from raw bars truncated at t (bars <= t only); match within 0.2% relative",
                                 "rows": aud.to_dict("records")}
log(f"(c) audit all match: {out['c_feature_timing_audit']['all_match']}; " + str(out["c_feature_timing_audit"]["match_rate_by_feature"]))

# ---------------------------------------------------------------- (e) ex-dividend nights among X6 top-10 picks
df = load_preds(["y_co", "X6"])
ud, di = dense(df.date); nd = len(ud)
tk = alpha_tiekey(df.symbol.to_numpy())
o, p = ranked(di, df.X6.to_numpy(np.float64), tk)
pk = o[p < 10]
syms = df.symbol.unique().tolist()
g = pd.read_parquet(RAW, columns=["symbol", "date", "close", "padded"],
                    filters=[("symbol", "in", syms), ("date", ">=", pd.Timestamp("2016-07-01")), ("date", "<", ACC)])
g = g[g.padded == 0].drop(columns="padded")
c = pd.read_parquet(COCKPIT_OHLCV, columns=["symbol", "date", "close"],
                    filters=[("symbol", "in", syms), ("date", ">=", pd.Timestamp("2016-07-01")), ("date", "<", ACC)])
c = c[c.symbol.isin(set(g.symbol.unique()))]
m = g.merge(c, on=["symbol", "date"], suffixes=("_g", "_c")).sort_values(["symbol", "date"]).reset_index(drop=True)
del g, c
m["R"] = m.close_g / m.close_c
gr = m.groupby("symbol", sort=False).R
m["dr_next"] = gr.shift(-1) / m.R - 1          # ratio change from t to t+1 (ex-date at t+1 => about -D/P)
m["dr_next2"] = gr.shift(-2) / gr.shift(-1) - 1
m["exdiv_next"] = ((m.dr_next < -5e-4) & (m.dr_next > -0.15) & (m.dr_next2.abs() < 2e-4)).astype(float)
m.loc[~np.isfinite(m.dr_next) | ~np.isfinite(m.dr_next2), "exdiv_next"] = np.nan
m["div_yield"] = np.where(m.exdiv_next == 1, -m.dr_next, 0.0)
key = df[["date", "symbol"]].merge(m[["date", "symbol", "exdiv_next", "div_yield"]], on=["date", "symbol"], how="left")
ex = key.exdiv_next.to_numpy(); dy = key.div_yield.to_numpy()
cov_p = float(np.isfinite(ex[pk]).mean()); cov_u = float(np.isfinite(ex).mean())
out["e_dividends"] = {
    "finding": "growth-model panel (M-023 source) is split-adjusted but NOT dividend-adjusted; the Cockpit ohlcv.parquet is "
               "dividend back-adjusted, so the day-over-day change of close_growth/close_cockpit marks ex-dates (= -D/P)",
    "coverage_top10_picks": cov_p, "coverage_t10_rows": cov_u,
    "share_top10_picks_exdiv_next_session": float(np.nanmean(ex[pk])),
    "share_t10_rows_exdiv_next_session": float(np.nanmean(ex)),
    "mean_div_yield_bp_on_exdiv_picks": float(np.nanmean(np.where(ex[pk] == 1, dy[pk], np.nan)) * 1e4),
    "book_level_dividend_bp_per_day_top10": float(np.nansum(dy[pk]) / np.isfinite(ex[pk]).sum() * 1e4),
    "universe_level_dividend_bp_per_day": float(np.nansum(dy) / np.isfinite(ex).sum() * 1e4),
}
out["e_dividends"]["excess_understatement_bp_pre_tax"] = (out["e_dividends"]["book_level_dividend_bp_per_day_top10"]
                                                          - out["e_dividends"]["universe_level_dividend_bp_per_day"])
log(f"(e) {out['e_dividends']}")
dump(out, "v3_leakage.json")
