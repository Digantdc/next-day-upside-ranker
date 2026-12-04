"""V6 Survivorship: X6 top-10 picks of names that delist within 60/250 sessions; survivor-only re-selection; last-bar rows
that could have been picked (validator refits); source of the recovered names (TradingView vs owner-approved Yahoo)."""
import os
import numpy as np
import pandas as pd
from val_common import (SCR, RAW, YEARS, log, dump, load_preds, dense, MBB, alpha_tiekey, ranked, day_mean, universe_mean)

GM = os.path.expanduser("~/Trading View/growth-model/data")
df = load_preds(["y_co", "y_cc", "X6", "delisted"])
ud, di = dense(df.date); nd = len(ud)
B = MBB(nd, seed=61)
tk = alpha_tiekey(df.symbol.to_numpy())
U = universe_mean(di, nd, df.y_co.to_numpy())
# last bar date per symbol (dates only) and the session calendar from the raw panel
rawd = pd.read_parquet(RAW, columns=["symbol", "date", "padded"], filters=[("date", ">=", pd.Timestamp("2016-01-01"))])
rawd = rawd[rawd.padded == 0]
cal = np.unique(rawd.date.to_numpy())
last = rawd.groupby("symbol").date.max()
del rawd
df["base"] = df.symbol.str.split("~D").str[0]
lastd = df.symbol.map(last)
miss = lastd.isna()
lastd[miss] = df.loc[miss, "base"].map(last)
ci_t = np.searchsorted(cal, df.date.to_numpy())
ci_l = np.searchsorted(cal, lastd.to_numpy().astype("datetime64[ns]"))
sess_to_last = ci_l - ci_t
dl = df.delisted.to_numpy() == 1
w60 = dl & (sess_to_last <= 60)
w250 = dl & (sess_to_last <= 250)
yfs = set(pd.read_parquet(os.path.join(GM, "ohlcv_delisted_yf.parquet"), columns=["symbol"]).symbol.unique())
tvs = set(pd.read_parquet(os.path.join(GM, "ohlcv_delisted.parquet"), columns=["symbol"]).symbol.unique())
src = np.where(~dl, "live", np.where(df.base.isin(yfs), "yahoo", np.where(df.base.isin(tvs), "tradingview", "unknown")))
sc = df.X6.to_numpy(np.float64)
o, p = ranked(di, sc, tk)
pk = o[p < 10]


def pickstats(rows, name):
    d = di[rows]
    v = df.y_co.to_numpy()[rows] - U[d]
    ok = np.isfinite(v)
    s = np.bincount(d[ok], v[ok], nd); c = np.bincount(d[ok], minlength=nd).astype(float)
    r = {"segment": name, "n_picks": int(len(rows)), "share_of_picks": float(len(rows) / len(pk))}
    if c.sum() >= 20:
        q = B.ratio(s, c)
        r["ex_co_bp"] = {"est": q["est"] * 1e4, "lo": q["lo"] * 1e4, "hi": q["hi"] * 1e4}
        r["mean_raw_y_co_bp"] = float(np.nanmean(df.y_co.to_numpy()[rows]) * 1e4)
    return r


out = {"t10_rows_share_delisted_flag": float(dl.mean()), "t10_rows_share_delist_within_250": float(w250.mean()),
       "picks": [pickstats(pk[w60[pk]], "delists within 60 sessions"), pickstats(pk[w250[pk]], "delists within 250 sessions"),
                 pickstats(pk[dl[pk]], "delisted flag (any time)"), pickstats(pk[~dl[pk]], "survivors"),
                 pickstats(pk[src[pk] == "yahoo"], "recovered via Yahoo (owner-approved exception)"),
                 pickstats(pk[src[pk] == "tradingview"], "recovered via TradingView")]}
base_ex = day_mean(di, nd, pk, df.y_co) - U
out["book_top10_all"] = B.ci(base_ex, 1e4)
for nm, excl in (("excl_delist_within_250", w250), ("excl_all_delisted", dl)):
    o2, p2 = ranked(di, sc, tk, eligible=~excl)
    U2 = universe_mean(di, nd, df.y_co.to_numpy(), eligible=~excl)
    e2 = day_mean(di, nd, o2[p2 < 10], df.y_co) - U2
    e2b = day_mean(di, nd, o2[p2 < 10], df.y_co) - U
    out[f"book_top10_{nm}"] = {"vs_restricted_universe": B.ci(e2, 1e4), "vs_full_t10_mean": B.ci(e2b, 1e4),
                               "paired_minus_full": B.ci(e2b - base_ex, 1e4)}
log(f"picks: {[(r['segment'], r['n_picks'], round(r.get('ex_co_bp', {}).get('est', float('nan')), 1)) for r in out['picks']]}")
log(f"survivor-only books: {out['book_top10_excl_all_delisted']['vs_restricted_universe']}")

# last-bar rows (no next bar, label NaN; excluded from the developer's caches) that the validator's s1 would have picked
fr = []
for y in YEARS:
    d = pd.read_parquet(os.path.join(SCR, f"my_x6_fold_{y}.parquet"), columns=["date", "symbol", "t10", "has_label", "is_last_bar", "s1"])
    fr.append(d[d.t10 == 1])
my = pd.concat(fr, ignore_index=True)
ud3, d3 = dense(my.date); n3 = len(ud3)
o3, p3 = ranked(d3, my.s1.to_numpy(np.float64), alpha_tiekey(my.symbol.astype(str).to_numpy()))
p10 = o3[p3 < 10]
lb = my.is_last_bar.to_numpy()[p10] == 1
nolab = my.has_label.to_numpy()[p10] == 0
out["last_bar_rows"] = {"t10_rows_without_label": int((my.has_label == 0).sum()), "t10_last_bar_rows": int(my.is_last_bar.sum()),
                        "top10_picks_total": int(len(p10)), "top10_picks_without_label": int(nolab.sum()),
                        "top10_picks_last_bar": int(lb.sum()),
                        "impact_bp_per_day_if_minus30pct": float(-0.30 * lb.sum() / len(p10) * 1e4),
                        "impact_bp_per_day_if_minus100pct": float(-1.0 * lb.sum() / len(p10) * 1e4),
                        "symbols": sorted(set(my.symbol.astype(str).to_numpy()[p10][lb]))[:30]}
log(f"last-bar rows: {out['last_bar_rows']}")
out["not_measurable"] = ("Names delisted 2016-2025 that neither TradingView nor the owner-approved Yahoo pull could recover are absent "
                         "from the panel; with no CRSP-style complete listing/delisting-return source the size of that set and their "
                         "returns are unknown, so the haircut on the ML book cannot be measured (only bounded by the recovered subset).")
dump(out, "v6_survivorship.json")
