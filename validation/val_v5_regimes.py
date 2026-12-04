"""V5 Regime and segments for the X6 top-10 book (net 20 bp; developer's X6 preds, validator's code)."""
import numpy as np
import pandas as pd
from val_common import (UNIVERSE, YEARS, log, dump, load_preds, read_dataset, attach, dense, MBB, alpha_tiekey, ranked,
                        day_mean, universe_mean, max_drawdown, longest_losing_streak)

df = load_preds(["y_co", "y_cc", "X6", "delisted"])
cols = ["vix_lag1", "ew_r_21d", "ew_r_1d", "dow", "f202_1d", "exp_days_to_202", "earn_covered", "sector"]
ds = read_dataset(cols, date_min="2017-01-01", extra_filters=[("t10", "=", 1)])
ds["sector"] = ds.sector.astype(str)
df = attach(df, ds, cols)
del ds
uni = pd.read_csv(UNIVERSE, usecols=["symbol", "sector", "region"])
uni = uni[uni.region.astype(str) == "US"]
smap = dict(zip(uni.symbol.astype(str), uni.sector.astype(str)))
df["sector_u"] = df.symbol.map(smap).fillna("Unknown (not in universe.csv)")
ud, di = dense(df.date); nd = len(ud)
tk = alpha_tiekey(df.symbol.to_numpy())
U = universe_mean(di, nd, df.y_co.to_numpy())
Ucc = universe_mean(di, nd, df.y_cc.to_numpy())
o, p = ranked(di, df.X6.to_numpy(np.float64), tk)
pk = o[p < 10]
raw = day_mean(di, nd, pk, df.y_co)
ex = raw - U
net = ex - 0.002
rawnet = raw - 0.002
# date-level covariates (first row of each date)
first = np.r_[0, np.flatnonzero(np.diff(di)) + 1]
vix = df.vix_lag1.to_numpy()[first]; ew21 = df.ew_r_21d.to_numpy()[first]; dow = df.dow.to_numpy()[first]
ew1 = df.ew_r_1d.to_numpy()[first]


def seg(mask, name):
    x = np.where(mask, net, np.nan)
    xs = net[mask & np.isfinite(net)]
    if len(xs) < 10:
        return {"segment": name, "days": int(len(xs))}
    b = MBB(len(xs), seed=51)
    return {"segment": name, "days": int(len(xs)), "net20_ex_co": b.ci(xs, 1e4), "raw_net20": float(np.nanmean(rawnet[mask]) * 1e4),
            "hit_day_pos": float((xs > 0).mean())}


out = {"by_year": [seg(ud.year == y, str(y)) for y in YEARS]}
vt = np.nanquantile(vix, [1 / 3, 2 / 3])
out["vix_terciles_cut"] = vt.tolist()
out["by_vix_tercile"] = [seg(vix <= vt[0], f"VIX<= {vt[0]:.1f}"), seg((vix > vt[0]) & (vix <= vt[1]), f"VIX {vt[0]:.1f}-{vt[1]:.1f}"),
                         seg(vix > vt[1], f"VIX> {vt[1]:.1f}"), seg(~np.isfinite(vix), "VIX missing")]
out["by_ew_r_21d_sign"] = [seg(ew21 >= 0, "ew_r_21d >= 0"), seg(ew21 < 0, "ew_r_21d < 0"), seg(ew21 < -0.05, "ew_r_21d < -5%")]
out["by_dow"] = [seg(dow == k, ["Mon", "Tue", "Wed", "Thu", "Fri"][k]) for k in range(5)]


def pickseg(mask_rows, name):
    rows = mask_rows
    d = di[rows]
    v = df.y_co.to_numpy()[rows] - U[d]
    ok = np.isfinite(v)
    s = np.bincount(d[ok], v[ok], nd); c = np.bincount(d[ok], minlength=nd).astype(float)
    if c.sum() < 30:
        return {"segment": name, "n_picks": int(c.sum())}
    r = MBB(nd, seed=52).ratio(s, c)
    return {"segment": name, "n_picks": int(c.sum()), "share": float(c.sum() / len(pk)),
            "ex_co_bp": {"est": r["est"] * 1e4, "lo": r["lo"] * 1e4, "hi": r["hi"] * 1e4},
            "net20_bp": r["est"] * 1e4 - 20}


sec = df.sector_u.to_numpy()[pk]
out["by_sector"] = sorted([pickseg(pk[sec == s], s) for s in np.unique(sec)], key=lambda r: -r.get("n_picks", 0))
cov = df.earn_covered.to_numpy()[pk] == 1
win = cov & ((df.f202_1d.to_numpy()[pk] == 1) | (df.exp_days_to_202.to_numpy()[pk] <= 1))
out["by_earnings_window"] = [pickseg(pk[win], "covered, earnings window (f202_1d or exp_days_to_202 <= 1)"),
                             pickseg(pk[cov & ~win], "covered, no earnings window"), pickseg(pk[~cov], "not covered by 8-K data")]
dl = df.delisted.to_numpy()[pk] == 1
out["by_delisted_flag"] = [pickseg(pk[dl], "delisted later"), pickseg(pk[~dl], "survivor")]
# worst 20 days
w = np.argsort(np.where(np.isfinite(rawnet), rawnet, np.inf))[:20]
out["worst20"] = [{"date": str(ud[i].date()), "book_raw_net20_bp": float(rawnet[i] * 1e4), "book_ex_co_bp": float(ex[i] * 1e4),
                   "t10_ew_y_co_bp": float(U[i] * 1e4), "t10_ew_y_cc_bp": float(Ucc[i] * 1e4), "ew_r_1d_day_t_pct": float(ew1[i] * 100),
                   "vix_lag1": float(vix[i]) if np.isfinite(vix[i]) else None} for i in w]
for nm, x in (("raw_net20", rawnet), ("ex_net20", net)):
    mdd, a, b = max_drawdown(x)
    out[f"drawdown_{nm}"] = {"max_dd": mdd, "peak": str(ud[a].date()), "trough": str(ud[b].date()),
                             "longest_losing_streak_days": longest_losing_streak(x), "share_losing_days": float(np.nanmean(x < 0))}
# challenger regime gate (past-only threshold): skip when vix_lag1 > expanding 80th pct (through t-1) or ew_r_21d < -5%
vs = pd.Series(vix)
thr = vs.expanding(min_periods=60).quantile(0.8).shift(1).to_numpy()
skip = ((np.isfinite(thr) & (vix > thr)) | (ew21 < -0.05))
gated = np.where(skip, 0.0, rawnet)
gated_ex = np.where(skip, 0.0, net)
B = MBB(nd, seed=53)
out["gate_challenger"] = {"rule": "skip day if vix_lag1 > expanding 80th percentile of vix_lag1 through t-1 (min 60 days) or ew_r_21d < -5%",
                          "days_skipped": int(skip.sum()), "share_skipped": float(skip.mean()),
                          "ungated_raw_net20": B.ci(rawnet, 1e4), "gated_raw_net20": B.ci(gated, 1e4),
                          "ungated_ex_net20": B.ci(net, 1e4), "gated_ex_net20": B.ci(gated_ex, 1e4),
                          "skipped_days_ex_net20": B.ci(np.where(skip, net, np.nan), 1e4),
                          "gated_minus_ungated_raw": B.ci(gated - rawnet, 1e4),
                          "maxdd_gated_raw": max_drawdown(gated)[0], "maxdd_ungated_raw": max_drawdown(rawnet)[0]}
log(f"gate: {out['gate_challenger']['share_skipped']:.2f} skipped; gated raw {out['gate_challenger']['gated_raw_net20']['est']:+.1f} vs "
    f"{out['gate_challenger']['ungated_raw_net20']['est']:+.1f}")
log("years: " + ", ".join(f"{r['segment']} {r['net20_ex_co']['est']:+.1f}" for r in out["by_year"]))
log("vix: " + ", ".join(f"{r['segment']} {r.get('net20_ex_co', {}).get('est', float('nan')):+.1f} ({r['days']})" for r in out["by_vix_tercile"]))
log(f"dd: {out['drawdown_raw_net20']}")
dump(out, "v5_regimes.json")
