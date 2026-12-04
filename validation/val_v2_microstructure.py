"""V2 Bounce / microstructure: where X6's top-10 overnight excess comes from (developer's X6 preds, validator's code)."""
import numpy as np
import pandas as pd
from val_common import (VAL, RAW, ACC, NS, log, dump, load_preds, read_dataset, attach, dense, MBB, alpha_tiekey,
                        ranked, day_mean, universe_mean, daily_ic)

df = load_preds(["y_co", "y_cc", "y_oc", "y_oo", "X6", "atr_pct14"])
ds = read_dataset(["dv20", "close", "clv_1d", "oc_1d", "r_1d", "vol_z_1d", "range_pct_1d"], date_min="2017-01-01",
                  extra_filters=[("t10", "=", 1)])
df = attach(df, ds, ["dv20", "close", "clv_1d", "oc_1d", "r_1d", "vol_z_1d", "range_pct_1d"])
del ds
assert df.dv20.notna().mean() > 0.999
ud, di = dense(df.date)
nd = len(ud)
B = MBB(nd, seed=21)
tk = alpha_tiekey(df.symbol.to_numpy())
U = {k: universe_mean(di, nd, df[k].to_numpy()) for k in ("y_co", "y_cc", "y_oc", "y_oo")}
sc = df.X6.to_numpy(np.float64)
order, pos = ranked(di, sc, tk)
pk = order[pos < 10]
log(f"top-10 picks {len(pk):,}")

# next-session bar (raw panel, dates < 2026) for the open==high diagnostic
raw = pd.read_parquet(RAW, columns=["symbol", "date", "open", "high", "low", "close", "padded"],
                      filters=[("date", ">=", pd.Timestamp("2016-12-01")), ("date", "<", ACC)])
raw = raw[raw.padded == 0].drop(columns="padded").sort_values(["symbol", "date"]).reset_index(drop=True)
raw["symbol"] = raw.symbol.astype(str)
g = raw.groupby("symbol", sort=False)
for c in ("open", "high", "low"):
    raw["n_" + c] = g[c].shift(-1)
pkdf = df.iloc[pk][["date", "symbol"]].copy()
m = pkdf.merge(raw[["symbol", "date", "n_open", "n_high", "n_low", "close"]], on=["date", "symbol"], how="left")
del raw
open_is_high = np.full(len(df), np.nan)
open_is_high[pk] = np.where(np.isfinite(m.n_open), (np.abs(m.n_open - m.n_high) <= 1e-9 * np.maximum(1, m.n_high)).astype(float), np.nan)
log(f"open==high share among picks {np.nanmean(open_is_high[pk]):.3f}")


def bucket_stats(mask_rows, label):
    """Pick-weighted excess (bp) over the t10 EW mean for picks in mask_rows; date-block CI."""
    rows = mask_rows
    d = di[rows]
    res = {"label": label, "n_picks": int(len(rows)), "share_picks": float(len(rows) / len(pk)),
           "n_days": int(len(np.unique(d)))}
    cnt = np.bincount(d, minlength=nd).astype(float)
    for k in ("y_co", "y_cc", "y_oc", "y_oo"):
        v = df[k].to_numpy(np.float64)[rows] - U[k][d]
        ok = np.isfinite(v)
        s = np.bincount(d[ok], v[ok], nd)
        c = np.bincount(d[ok], minlength=nd).astype(float)
        if c.sum() < 30:
            res[k] = None
            continue
        r = B.ratio(s, c)
        res[k] = {"est": r["est"] * 1e4, "lo": r["lo"] * 1e4, "hi": r["hi"] * 1e4}
    if res["y_co"] is not None:
        res["net20_co"] = {k: (v - 20.0 if k in ("est", "lo", "hi") else v) for k, v in res["y_co"].items()}
        res["contribution_bp_to_top10"] = res["y_co"]["est"] * res["share_picks"]
    return res


out = {"n_top10_picks": int(len(pk)), "dates": nd, "buckets": {}}
P_ = {k: df[k].to_numpy(np.float64) for k in ("dv20", "close", "clv_1d", "oc_1d", "r_1d", "atr_pct14", "vol_z_1d")}
dv, px = P_["dv20"][pk], P_["close"][pk]
defs = {
    "a_dv20": [("$10-25M", (dv >= 10e6) & (dv < 25e6)), ("$25-100M", (dv >= 25e6) & (dv < 100e6)),
               ("$100-500M", (dv >= 100e6) & (dv < 500e6)), (">$500M", dv >= 500e6)],
    "b_price": [("<$10", px < 10), ("$10-30", (px >= 10) & (px < 30)), ("$30-100", (px >= 30) & (px < 100)), (">$100", px >= 100)],
}
# (c) ATR quartile: within the day's t10 universe, and pooled over picks
from val_common import rank_within
ap = rank_within(di, P_["atr_pct14"], pct=True)
uq = np.clip(np.ceil(ap[pk] * 4) - 1, 0, 3)
qs = np.nanquantile(P_["atr_pct14"][pk], [0.25, 0.5, 0.75])
pq_ = np.searchsorted(qs, P_["atr_pct14"][pk], side="right")
defs["c_atr_universe_quartile"] = [(f"U-Q{i + 1}", uq == i) for i in range(4)]
defs["c_atr_pick_quartile"] = [(f"P-Q{i + 1} (atr {('<' + format(qs[0], '.3f')) if i == 0 else (format(qs[i - 1], '.3f') + '-' + (format(qs[i], '.3f') if i < 3 else 'max'))})", pq_ == i) for i in range(4)]
clv, oc, r1 = P_["clv_1d"][pk], P_["oc_1d"][pk], P_["r_1d"][pk]
defs["d_clv"] = [("clv<=0.10 (bottom 10% of range)", clv <= 0.10), ("clv>0.10", clv > 0.10)]
bp_ = (clv <= 1e-9) | (oc < -0.03)
defs["e_bounce_prone"] = [("close==low or open-to-close < -3%", bp_), ("other", ~bp_)]
defs["f_r_1d"] = [("r_1d < -3%", r1 < -0.03), ("-3%..0", (r1 >= -0.03) & (r1 < 0)), ("0..+3%", (r1 >= 0) & (r1 < 0.03)),
                  ("+3..+10%", (r1 >= 0.03) & (r1 < 0.10)), (">= +10%", r1 >= 0.10)]
oih = open_is_high[pk]
defs["g_next_open_is_high"] = [("next open == next high", oih == 1), ("next open < next high", oih == 0)]
for name, lst in defs.items():
    out["buckets"][name] = [bucket_stats(pk[msk], lab) for lab, msk in lst]
    for r in out["buckets"][name]:
        if r.get("y_co"):
            log(f"{name} {r['label']}: share {r['share_picks']:.2f}, ex co {r['y_co']['est']:+.1f} [{r['y_co']['lo']:+.1f},{r['y_co']['hi']:+.1f}], "
                f"cc {r['y_cc']['est']:+.1f}, oc {r['y_oc']['est']:+.1f}, oo {r['y_oo']['est']:+.1f}")
out["all_top10"] = bucket_stats(pk, "all top-10")
out["pick_profile"] = {"median_close": float(np.nanmedian(px)), "share_close_lt10": float(np.mean(px < 10)),
                       "median_dv20_musd": float(np.nanmedian(dv) / 1e6), "share_dv20_lt25m": float(np.mean(dv < 25e6)),
                       "median_r_1d": float(np.nanmedian(r1)), "share_clv_le_0.1": float(np.mean(clv <= 0.1)),
                       "share_open_is_high_next": float(np.nanmean(oih)),
                       "universe_share_open_is_high_next": None}

# restricted universes: re-select top-N inside the restricted universe; excess vs the restricted universe mean
restr = {"dv20>=50M": P_["dv20"] >= 50e6, "dv20>=200M": P_["dv20"] >= 200e6, "close>=20": P_["close"] >= 20,
         "dv20>=50M & close>=20": (P_["dv20"] >= 50e6) & (P_["close"] >= 20)}
out["restricted"] = {}
for nm, el in restr.items():
    Ur = {k: universe_mean(di, nd, df[k].to_numpy(), eligible=el) for k in ("y_co", "y_cc", "y_oc", "y_oo")}
    o2, p2 = ranked(di, sc, tk, eligible=el)
    ic = daily_ic(di, nd, np.where(el, sc, np.nan), df.y_co.to_numpy())
    rr = {"universe_names_per_day_median": float(np.median(np.bincount(di[el], minlength=nd))),
          "ic_y_co": B.ci(ic), "books": {}}
    for N in NS:
        p_ = o2[p2 < N]
        bk = {}
        for k in ("y_co", "y_cc", "y_oc", "y_oo"):
            ex = day_mean(di, nd, p_, df[k]) - Ur[k]
            bk[k] = B.ci(ex, 1e4)
        bk["net20_co"] = B.ci(day_mean(di, nd, p_, df.y_co) - Ur["y_co"] - 0.002, 1e4)
        bk["ex_co_vs_t10_mean"] = B.ci(day_mean(di, nd, p_, df.y_co) - U["y_co"], 1e4)
        rr["books"][N] = bk
    out["restricted"][nm] = rr
    log(f"restricted {nm}: names/day {rr['universe_names_per_day_median']:.0f}, IC {rr['ic_y_co']['est']:+.4f}, "
        f"top10 ex co {rr['books'][10]['y_co']['est']:+.1f} [{rr['books'][10]['y_co']['lo']:+.1f},{rr['books'][10]['y_co']['hi']:+.1f}], "
        f"cc {rr['books'][10]['y_cc']['est']:+.1f}, oo {rr['books'][10]['y_oo']['est']:+.1f}, net20 {rr['books'][10]['net20_co']['est']:+.1f}")
# lagged list: yesterday's X6 score picks today's book (how much of the signal is born on day t)
sym = df.symbol.to_numpy()
key = pd.Series(np.arange(len(df)), index=pd.MultiIndex.from_arrays([di, sym]))
prev_idx = key.reindex(pd.MultiIndex.from_arrays([di - 1, sym])).to_numpy()
lag_sc = np.where(np.isfinite(prev_idx), sc[np.nan_to_num(prev_idx, nan=0).astype(int)], np.nan)
ic_lag = daily_ic(di, nd, lag_sc, df.y_co.to_numpy())
ic_now = daily_ic(di, nd, sc, df.y_co.to_numpy())
ol, pl = ranked(di, lag_sc, tk)
out["lagged_score"] = {"ic_y_co_today_score": B.ci(ic_now), "ic_y_co_yesterday_score": B.ci(ic_lag),
                       "top10_ex_co_yesterday_score": B.ci(day_mean(di, nd, ol[pl < 10], df.y_co) - U["y_co"], 1e4),
                       "top10_ex_co_today_score": B.ci(day_mean(di, nd, pk, df.y_co) - U["y_co"], 1e4),
                       "score_rank_rho_vs_prev_session": float(np.nanmean(daily_ic(di, nd, sc, lag_sc)))}
log(f"lagged score: IC {out['lagged_score']['ic_y_co_yesterday_score']['est']:+.4f} vs today {out['lagged_score']['ic_y_co_today_score']['est']:+.4f}; "
    f"top10 {out['lagged_score']['top10_ex_co_yesterday_score']['est']:+.1f} vs {out['lagged_score']['top10_ex_co_today_score']['est']:+.1f}")
dump(out, "v2_microstructure.json")
