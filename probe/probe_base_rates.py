#!/usr/bin/env python3
"""M-023 next-day upside ranker -- feasibility probe (base rates, return legs, conditionals, rank IC, top-N books).

Question: is "pick N liquid US stocks each day that rise 3-10% over the next session" a usable target, which
leg (overnight / intraday / close-to-close) carries the return, and is there any 1-day cross-sectional signal?

Inputs (read-only, TradingView/IBKR bars, split+dividend adjusted):
  sp500-dashboard/data/ohlcv.parquet          US rows = symbols without a '.' suffix, date >= 2015-06-01
  edge-lab/data/panel_2000_2026_v2clean.parquet  624 US names, used only for the 2000-2015 reversal IC check
Outputs (next to this script): probe_results.json (every table) and PROBE_RESULTS.md (rendered from the JSON).

Conventions: features at the close of day t from data up to t; targets on t+1 (next session of the same symbol;
a missing next bar = no target). r_cc = C[t+1]/C[t]-1, r_oc = C[t+1]/O[t+1]-1, r_co = O[t+1]/C[t]-1.
Statistics are clustered by date: pooled rates/means are ratio estimators (sum over symbol-days / count) with
21-session moving-block bootstrap 95% CIs over dates (1,000 resamples); rank ICs are averaged daily Spearman
correlations with Newey-West (lag 5) t-stats.

Run:  python3 probe_base_rates.py                 full run (~3.5 min, peak RAM ~3.7 GB)
      python3 probe_base_rates.py --quick         1/8 of symbols (smoke test; results not meaningful)
      python3 probe_base_rates.py --render-only   re-render PROBE_RESULTS.md from probe_results.json
"""
import argparse
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path("~/Trading View").expanduser()
OHLCV = ROOT / "sp500-dashboard" / "data" / "ohlcv.parquet"
PANEL = ROOT / "edge-lab" / "data" / "panel_2000_2026_v2clean.parquet"
HERE = Path(__file__).resolve().parent
JSON_OUT = HERE / "probe_results.json"
MD_OUT = HERE / "PROBE_RESULTS.md"

LOAD_FROM, START, END = "2015-06-01", "2016-01-01", "2026-09-30"   # END = last feature date t
PANEL_FROM, PANEL_START, PANEL_END = "1999-06-01", "2000-01-01", "2026-12-31"   # 2016+ = same-panel comparison
NBOOT, BLOCK, NW_LAG, SEED = 1000, 21, 5, 20261006
COST_RT = 0.0020             # 20 bp round trip per position per day
MIN_T10_NAMES = 200          # a date enters the sample only if its T10 universe has >= this many names
MIN_IC_NAMES = 100           # a date's IC needs >= this many names with the feature
EVENT_GAP, EVENT_VZ = 0.08, 3.0
NS = (3, 5, 10, 20)
HI, LO_HIT = 0.03, 0.10      # label band 3%..10%

FEATURES = [  # (display name, column, sign) -- the IC/book score is sign * column
    ("-r_1d", "r_1d", -1), ("-r_2d", "r_2d", -1), ("-r_5d", "r_5d", -1), ("-r_21d", "r_21d", -1),
    ("r_12_1", "r_12_1", 1), ("atr_pct14", "atr_pct14", 1), ("vol_z_1d", "vol_z_1d", 1),
    ("clv_1d", "clv_1d", 1), ("gap_1d", "gap_1d", 1), ("range_pct_1d", "range_pct_1d", 1),
    ("dist_20dh", "dist_20dh", 1), ("dd_63", "dd_63", 1), ("rvol_21", "rvol_21", 1),
    ("log_dv20", "log_dv20", 1)]
COMPOSITES = {"compA=rank(-r_1d,vol_z,-clv)": [("r_1d", -1), ("vol_z_1d", 1), ("clv_1d", -1)],
              "compB=rank(-r_5d,atr)": [("r_5d", -1), ("atr_pct14", 1)]}
FEAT_COLS = ["r_1d", "r_2d", "r_5d", "r_21d", "r_12_1", "atr_pct14", "vol_z_1d", "clv_1d", "gap_1d",
             "range_pct_1d", "dist_20dh", "dd_63", "rvol_21", "log_dv20", "sma200"]
LONG_FEATS = [("-r_1d", "r_1d", -1), ("-r_2d", "r_2d", -1), ("-r_5d", "r_5d", -1), ("atr_pct14", "atr_pct14", 1)]

T0 = time.time()


def log(msg):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # macOS reports bytes
    print(f"[{time.time() - T0:7.1f}s | peak {rss:4.1f} GB] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- loading / grid
def load_bars(path, us_only, d0, d1, quick=False):
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    conds = [f"date >= TIMESTAMP '{d0}'", f"date <= TIMESTAMP '{d1}'"]
    if us_only:
        conds.append("position('.' in symbol) = 0")
    if quick:
        conds.append("hash(symbol) % 8 = 0")
    where = " AND ".join(conds)
    src = f"read_parquet('{path}')"
    syms = [r[0] for r in con.execute(f"SELECT DISTINCT symbol FROM {src} WHERE {where} ORDER BY symbol").fetchall()]
    df = con.execute("SELECT (dense_rank() OVER (ORDER BY symbol) - 1)::INTEGER AS sid, date, open, high, low, "
                     f"close, volume FROM {src} WHERE {where} ORDER BY sid, date").df()
    con.close()
    return syms, df


def build_grid(df, min_names_per_date=5):
    """Place every symbol on the session calendar between its first and last bar (missing sessions = NaN rows),
    so a shift of k rows within a symbol is exactly k sessions."""
    d = df["date"].to_numpy()
    ud, inv, cnt = np.unique(d, return_inverse=True, return_counts=True)
    keepd = cnt >= min_names_per_date
    cal = ud[keepd]
    remap = np.cumsum(keepd) - 1
    rk = keepd[inv]
    sid = df["sid"].to_numpy()[rk]
    ci = remap[inv][rk].astype(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(sid)) + 1]
    sizes = np.diff(np.r_[starts, len(sid)])
    first, last = ci[starts], ci[starts + sizes - 1]
    lengths = last - first + 1
    offs = np.r_[0, np.cumsum(lengths)[:-1]]
    n = int(lengths.sum())
    pos = np.arange(n) - np.repeat(offs, lengths)
    G = {"sid": np.repeat(sid[starts], lengths).astype(np.int32), "pos": pos.astype(np.int32),
         "ci": (np.repeat(first, lengths) + pos).astype(np.int32)}
    grp = np.repeat(np.arange(len(starts)), sizes)
    loc = offs[grp] + (ci - first[grp])
    for c in ("open", "high", "low", "close", "volume"):
        a = np.full(n, np.nan)
        a[loc] = df[c].to_numpy(np.float64)[rk]
        G[c] = a
    present = np.zeros(n, bool)
    present[loc] = True
    info = {"dates_dropped_thin": int((~keepd).sum()), "grid_rows": n,
            "rows_inserted_for_missing_sessions": n - int(rk.sum()),
            "symbol_first_ci": first, "symbol_last_ci": last, "symbol_sid": sid[starts]}
    return cal, G, present, info


def clean_ohlc(G, present):
    O, H, L, C, V = (G[k] for k in ("open", "high", "low", "close", "volume"))
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C)
              & (O > 0) & (H > 0) & (L > 0) & (C > 0))
        incons = ok & ((H < np.maximum(O, C) * (1 - 1e-3)) | (L > np.minimum(O, C) * (1 + 1e-3)))
    for a in (O, H, L, C, V):
        a[~ok] = np.nan
    return {"rows_missing_or_zero_ohlc": int((present & ~ok).sum()),
            "rows_high_low_inconsistent_gt_0.1pct": int(incons.sum())}


def lag(x, k, pos):
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    out[pos < k] = np.nan
    return out


def lead(x, k, sid):
    out = np.full_like(x, np.nan)
    out[:-k] = x[k:]
    same = np.zeros(len(x), bool)
    same[:-k] = sid[k:] == sid[:-k]
    out[~same] = np.nan
    return out


def roll(x, w, fn, pos, minp=None):
    r = getattr(pd.Series(x, copy=False).rolling(w, min_periods=minp or w), fn)().to_numpy()
    r[pos < w - 1] = np.nan          # window would cross into the previous symbol
    return r


def compute_features(G, full=True):
    sid, pos = G["sid"], G["pos"]
    O, H, L, C, V = (G[k] for k in ("open", "high", "low", "close", "volume"))
    F = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        Cp = lag(C, 1, pos)
        F["r_1d"] = C / Cp - 1
        F["r_2d"] = C / lag(C, 2, pos) - 1
        F["r_5d"] = C / lag(C, 5, pos) - 1
        tr = np.fmax(H - L, np.fmax(np.abs(H - Cp), np.abs(L - Cp)))       # Wilder ATR, as pipeline/common.py
        atr = pd.Series(tr).groupby(sid, sort=False).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        F["atr_pct14"] = atr.droplevel(0).sort_index().to_numpy() / C
        del atr, tr
        F["dv20"] = roll(C * V, 20, "median", pos, minp=15)
        scale = pd.Series(V).groupby(sid, sort=False).transform("mean").to_numpy()
        vs = V / np.where(scale > 0, scale, 1.0)        # per-symbol scaling keeps rolling std numerically stable
        m20p, s20p = lag(roll(vs, 20, "mean", pos), 1, pos), lag(roll(vs, 20, "std", pos), 1, pos)
        vz = (vs - m20p) / s20p                          # today's volume vs the PRIOR 20 sessions
        vz[~np.isfinite(vz)] = np.nan
        F["vol_z_1d"] = vz
        F["vol_ratio_diag"] = vs / m20p
        if full:
            F["r_21d"] = C / lag(C, 21, pos) - 1
            F["r_12_1"] = lag(C, 21, pos) / lag(C, 252, pos) - 1
            F["gap_1d"] = O / Cp - 1
            rng = H - L
            F["clv_1d"] = np.where(rng > 0, (C - L) / rng, np.nan)
            F["range_pct_1d"] = rng / C
            F["dist_20dh"] = C / roll(H, 20, "max", pos) - 1
            F["dd_63"] = C / roll(C, 63, "max", pos) - 1
            F["rvol_21"] = roll(F["r_1d"], 21, "std", pos)
            F["sma200"] = roll(C, 200, "mean", pos)
            F["log_dv20"] = np.where(F["dv20"] > 0, np.log(F["dv20"]), np.nan)
        Cn, On = lead(C, 1, sid), lead(O, 1, sid)
        T = {"r_cc": Cn / C - 1, "r_oc": Cn / On - 1, "r_co": On / C - 1, "vz_next": lead(vz, 1, sid)}
    return F, T


def build_analysis(cal, G, F, T, start, end, feat_cols, min_t10):
    """Rows = T2 symbol-days with a valid next-session target, sorted by (date, symbol)."""
    ci, C = G["ci"], G["close"]
    c0 = np.searchsorted(cal, np.datetime64(start))
    c1 = np.searchsorted(cal, np.datetime64(end), side="right") - 1
    inp = (ci >= c0) & (ci <= c1)
    dv20 = F["dv20"]
    rcc, roc, rco = T["r_cc"], T["r_oc"], T["r_co"]
    with np.errstate(invalid="ignore"):
        tiers = {"T10": (dv20 >= 10e6) & (C >= 5.0), "T2": (dv20 >= 2e6) & (C >= 1.0)}
        valid = np.isfinite(rcc) & np.isfinite(roc) & np.isfinite(rco)
        err = valid & (np.abs(rcc) > 1.0)
        legx = valid & ~err & ((np.abs(roc) > 1.0) | (np.abs(rco) > 1.0))
    info = {}
    for tn, tm in tiers.items():
        b = inp & tm
        info[tn] = {"symbol_days_in_tier": int(b.sum()), "no_next_session_bar": int((b & ~valid).sum()),
                    "dropped_abs_r_cc_gt_100pct": int((b & err).sum()),
                    "dropped_abs_leg_gt_100pct": int((b & legx).sum())}
    keep = inp & tiers["T2"] & valid & ~err & ~legx
    n10 = np.bincount(ci[keep & tiers["T10"]], minlength=len(cal))
    good = n10 >= min_t10
    dropped_dates = np.flatnonzero((np.bincount(ci[keep], minlength=len(cal)) > 0) & ~good)
    info["dates_dropped_thin_T10"] = int(len(dropped_dates))
    info["dates_dropped_range"] = ([str(cal[dropped_dates[0]])[:10], str(cal[dropped_dates[-1]])[:10]]
                                   if len(dropped_dates) else None)
    for tn, tm in tiers.items():
        info[tn]["dropped_on_thin_dates"] = int((keep & tm & ~good[ci]).sum())
    keep &= good[ci]
    idx = np.flatnonzero(keep)
    idx = idx[np.lexsort((G["sid"][idx], ci[idx]))]
    kept_ci = np.unique(ci[idx])
    di_map = np.full(len(cal), -1, np.int64)
    di_map[kept_ci] = np.arange(len(kept_ci))
    A = {"di": di_map[ci[idx]].astype(np.int32), "sid": G["sid"][idx].copy(), "t10": tiers["T10"][idx]}
    for k in feat_cols:
        if k in F:
            A[k] = F[k][idx].astype(np.float32)
    A["close"] = C[idx].astype(np.float32)
    for k in ("r_cc", "r_oc", "r_co"):
        A[k] = T[k][idx].astype(np.float32)
    with np.errstate(invalid="ignore"):
        A["event"] = (np.abs(rco[idx]) > EVENT_GAP) & (T["vz_next"][idx] > EVENT_VZ)
    return A, cal[kept_ci], info


# ----------------------------------------------------------------------------------------------- statistics
class BlockBoot:
    """Moving-block bootstrap over dates (block = 21 sessions)."""

    def __init__(self, n, seed, nboot=NBOOT, block=BLOCK):
        rng = np.random.default_rng(seed)
        b = max(1, min(block, n))
        nb = -(-n // b)
        st = rng.integers(0, n - b + 1, size=(nboot, nb))
        self.idx = (st[:, :, None] + np.arange(b)).reshape(nboot, -1)[:, :n]

    def ratio(self, S, N):
        tot = N.sum()
        est = S.sum() / tot if tot > 0 else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = S[self.idx].sum(1) / N[self.idx].sum(1)
        bs = bs[np.isfinite(bs)]
        if len(bs) < 50:
            return [float(est), None, None]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return [float(est), float(lo), float(hi)]

    def mean(self, x):
        ok = np.isfinite(x)
        return self.ratio(np.where(ok, x, 0.0), ok.astype(np.float64))


def nw_mean_t(x, L=NW_LAG):
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 20:
        return [float(x.mean()) if T else None, None, T]
    m = x.mean()
    e = x - m
    lrv = e @ e / T
    for l in range(1, L + 1):
        lrv += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T
    return [float(m), float(m / math.sqrt(lrv / T)), T]


def rank_in_date(di, v):
    return pd.Series(v).groupby(di, sort=False).rank(method="average").to_numpy(np.float64)


def daily_ic(di, nd, x, targets, base_ranks):
    m = np.isfinite(x)
    if m.all():
        dsub, rx, rys = di, rank_in_date(di, x), base_ranks
    else:
        dsub = di[m]
        rx = rank_in_date(dsub, x[m])
        rys = {k: rank_in_date(dsub, v[m]) for k, v in targets.items()}
    n = np.bincount(dsub, minlength=nd).astype(np.float64)
    sx, sxx = np.bincount(dsub, rx, nd), np.bincount(dsub, rx * rx, nd)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = sxx - sx * sx / n
        for k, ry in rys.items():
            sy, syy, sxy = np.bincount(dsub, ry, nd), np.bincount(dsub, ry * ry, nd), np.bincount(dsub, rx * ry, nd)
            ic = (sxy - sx * sy / n) / np.sqrt(vx * (syy - sy * sy / n))
            ic[(n < MIN_IC_NAMES) | ~np.isfinite(ic)] = np.nan
            out[k] = ic
    return out


def year_slices(dates):
    yrs = pd.DatetimeIndex(dates).year.to_numpy()
    out = {}
    for y in np.unique(yrs):
        w = np.flatnonzero(yrs == y)
        out[int(y)] = slice(int(w[0]), int(w[-1]) + 1)
    return out, yrs


def ic_summary(series, ysl):
    pooled = nw_mean_t(series)
    by = {y: nw_mean_t(series[s]) for y, s in ysl.items()}
    yrs = [v[0] for v in by.values() if v[0] is not None and v[2] >= 20]
    return {"mean_ic": pooled[0], "t_nw5": pooled[1], "dates": pooled[2],
            "pct_years_ic_gt0": (100.0 * sum(1 for v in yrs if v > 0) / len(yrs)) if yrs else None,
            "years": len(yrs), "by_year": {y: {"mean_ic": v[0], "t_nw5": v[1], "dates": v[2]} for y, v in by.items()}}


# ----------------------------------------------------------------------------------------------- sections
LEG_METRICS = [("p_ge3", lambda r: r >= HI), ("p_3_10", lambda r: (r >= HI) & (r <= LO_HIT)),
               ("p_gt10", lambda r: r > LO_HIT), ("p_le_m3", lambda r: r <= -HI), ("mean", lambda r: r)]


def daily_sums(A, di, nd, mask):
    dm = di[mask]
    S = {"_n": np.bincount(dm, minlength=nd).astype(np.float64)}
    for leg in ("cc", "oc", "co"):
        r = A["r_" + leg][mask].astype(np.float64)
        for name, f in LEG_METRICS:
            S[f"{name}_{leg}"] = np.bincount(dm, weights=f(r).astype(np.float64), minlength=nd)
    r = A["r_cc"][mask]
    h = (r >= HI) & (r <= LO_HIT)
    ev = A["event"][mask]
    S["_h"] = np.bincount(dm, weights=h.astype(np.float64), minlength=nd)
    S["_hev"] = np.bincount(dm, weights=(h & ev).astype(np.float64), minlength=nd)
    S["_ev"] = np.bincount(dm, weights=ev.astype(np.float64), minlength=nd)
    g = r > LO_HIT
    S["_g"] = np.bincount(dm, weights=g.astype(np.float64), minlength=nd)
    S["_gev"] = np.bincount(dm, weights=(g & ev).astype(np.float64), minlength=nd)
    return S


def summarize(S, sl, boot):
    N = S["_n"][sl]
    out = {"n": int(N.sum()), "dates": int((N > 0).sum())}
    for k, v in S.items():
        if not k.startswith("_"):
            out[k] = boot.ratio(v[sl], N)
    out["event_rate"] = boot.ratio(S["_ev"][sl], N)
    out["event_share_of_3_10"] = boot.ratio(S["_hev"][sl], S["_h"][sl])
    out["event_share_of_gt10"] = boot.ratio(S["_gev"][sl], S["_g"][sl])
    return out


def section1(A, dates, nd, boots, ysl, yrs_row):
    di = A["di"]
    out = {"pooled": [], "deciles": {}, "by_year": {}}
    for tier in ("T10", "T2"):
        tm = A["t10"] if tier == "T10" else np.ones(len(di), bool)
        tm = tm & np.isfinite(A["atr_pct14"])
        for sub, m in (("all", tm), ("ex_event", tm & ~A["event"]), ("event_only", tm & A["event"])):
            S = daily_sums(A, di, nd, m)
            row = {"tier": tier, "subset": sub, **summarize(S, slice(0, nd), boots["all"]),
                   "median_cc": float(np.median(A["r_cc"][m])),
                   "period": f"{str(dates[0])[:10]}..{str(dates[-1])[:10]}"}
            out["pooled"].append(row)
            if sub in ("all", "ex_event"):
                med = pd.Series(A["r_cc"][m]).groupby(yrs_row[m]).median()
                out["by_year"].setdefault(tier, {})[sub] = [
                    {"year": y, **summarize(S, s, boots[y]), "median_cc": float(med.get(y, np.nan))}
                    for y, s in ysl.items()]
        # within-date ATR deciles of the tier universe
        dec = np.full(len(di), -1, np.int8)
        p = pd.Series(A["atr_pct14"][tm]).groupby(di[tm], sort=False).rank(pct=True).to_numpy()
        dec[tm] = np.clip(np.ceil(p * 10) - 1, 0, 9).astype(np.int8)
        A["dec_" + tier] = dec
        rows = []
        for d in range(10):
            m = dec == d
            S = daily_sums(A, di, nd, m)
            r = {"decile": d + 1, **summarize(S, slice(0, nd), boots["all"]),
                 "median_atr_pct": float(np.median(A["atr_pct14"][m])), "median_cc": float(np.median(A["r_cc"][m]))}
            r["asym_cc"] = boots["all"].ratio(S["p_ge3_cc"] - S["p_le_m3_cc"], S["_n"])
            Sx = daily_sums(A, di, nd, m & ~A["event"])
            r["ex_event"] = {k: v for k, v in summarize(Sx, slice(0, nd), boots["all"]).items()
                             if k in ("n", "p_ge3_cc", "p_3_10_cc", "mean_cc", "mean_oc", "mean_co")}
            rows.append(r)
        out["deciles"][tier] = rows
        log(f"section 1 done for {tier}")
    return out


def matched_arrays(A10, nd):
    """Per row: same-day, same-ATR-decile universe hit rate and mean (the ATR-matched benchmark)."""
    di, dec = A10["di"].astype(np.int64), A10["dec"].astype(np.int64)
    key = di * 10 + dec
    cnt = np.bincount(key, minlength=nd * 10).astype(np.float64)
    M = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for leg in ("cc", "oc", "co"):
            r = A10["r_" + leg].astype(np.float64)
            M["hit_" + leg] = (np.bincount(key, (r >= HI).astype(np.float64), nd * 10) / cnt)[key]
            M["mean_" + leg] = (np.bincount(key, r, nd * 10) / cnt)[key]
    return M


def section3(A10, nd, boot, M):
    di = A10["di"]
    r1, r2, vz, clv = A10["r_1d"], A10["r_2d"], A10["vol_z_1d"], A10["clv_1d"]
    with np.errstate(invalid="ignore"):
        conds = [("unconditional (T10)", np.ones(len(di), bool)),
                 ("r_1d >= +3%", r1 >= 0.03), ("r_1d <= -3%", r1 <= -0.03),
                 ("r_2d <= -5% & close > SMA200", (r2 <= -0.05) & (A10["close"] > A10["sma200"])),
                 ("vol_z_1d > 3", vz > 3), ("clv_1d > 0.8", clv > 0.8), ("clv_1d < 0.2", clv < 0.2),
                 ("dist_20dh >= -1% (at 20d highs)", A10["dist_20dh"] >= -0.01)]
    rows = []
    r = A10["r_cc"].astype(np.float64)
    hit = (r >= HI).astype(np.float64)
    for name, m in conds:
        dm = di[m]
        N = np.bincount(dm, minlength=nd).astype(np.float64)
        s = lambda w: np.bincount(dm, weights=w[m], minlength=nd)
        Sh, Smh, Sr, Smr = s(hit), s(M["hit_cc"]), s(r), s(M["mean_cc"])
        rows.append({"condition": name, "n": int(N.sum()), "dates": int((N > 0).sum()),
                     "p_ge3": boot.ratio(Sh, N), "p_ge3_atr_matched": boot.ratio(Smh, N),
                     "uplift_vs_matched": boot.ratio(Sh - Smh, N), "mean_cc": boot.ratio(Sr, N),
                     "mean_cc_atr_matched": boot.ratio(Smr, N), "excess_vs_matched": boot.ratio(Sr - Smr, N),
                     "p_le_m3": boot.ratio(s((r <= -HI).astype(np.float64)), N),
                     "p_3_10": boot.ratio(s(((r >= HI) & (r <= LO_HIT)).astype(np.float64)), N)})
    return rows


def composite_scores(A10):
    out = {}
    di = A10["di"]
    for name, parts in COMPOSITES.items():
        m = np.ones(len(di), bool)
        for col, _ in parts:
            m &= np.isfinite(A10[col])
        acc = np.zeros(int(m.sum()))
        for col, sgn in parts:
            acc += pd.Series(sgn * A10[col][m]).groupby(di[m], sort=False).rank(pct=True).to_numpy()
        sc = np.full(len(di), np.nan)
        sc[m] = acc / len(parts)
        out[name] = sc
    return out


def section4(A10, nd, ysl, comps):
    di = A10["di"]
    targets = {"r_cc": A10["r_cc"], "r_oc": A10["r_oc"], "r_co": A10["r_co"],
               "hit": (A10["r_cc"] >= HI).astype(np.float32)}
    base = {k: rank_in_date(di, v) for k, v in targets.items()}
    res, daily = {}, {}
    items = [(n, s * A10[c].astype(np.float64)) for n, c, s in FEATURES] + list(comps.items())
    for name, x in items:
        ics = daily_ic(di, nd, x, targets, base)
        daily[name] = ics
        res[name] = {k: ic_summary(v, ysl) for k, v in ics.items()}
        log(f"IC {name}: r_cc {res[name]['r_cc']['mean_ic']:+.4f} (t {res[name]['r_cc']['t_nw5']:+.1f})")
    return res


def section4_long(quick):
    syms, df = load_bars(PANEL, False, PANEL_FROM, PANEL_END, quick)
    cal, G, present, ginfo = build_grid(df)
    del df
    cinfo = clean_ohlc(G, present)
    F, T = compute_features(G, full=False)
    A, dates, ainfo = build_analysis(cal, G, F, T, PANEL_START, PANEL_END, ["r_1d", "r_2d", "r_5d", "atr_pct14"],
                                     min_t10=MIN_IC_NAMES)
    del G, F, T
    gc.collect()
    m = A["t10"] & np.isfinite(A["atr_pct14"])
    A10 = {k: v[m] for k, v in A.items()}
    nd = len(dates)
    ysl, yrs = year_slices(dates)
    cut = int(np.searchsorted(yrs, 2016))          # dates are sorted: [0, cut) = 2000-2015, [cut, nd) = 2016+
    ysl_pre = {y: s for y, s in ysl.items() if y <= 2015}
    targets = {"r_cc": A10["r_cc"], "r_oc": A10["r_oc"], "r_co": A10["r_co"],
               "hit": (A10["r_cc"] >= HI).astype(np.float32)}
    base = {k: rank_in_date(A10["di"], v) for k, v in targets.items()}
    res, post = {}, {}
    for name, c, s in LONG_FEATS:
        ics = daily_ic(A10["di"], nd, s * A10[c].astype(np.float64), targets, base)
        res[name] = {k: ic_summary(v[:cut], ysl_pre) for k, v in ics.items()}
        post[name] = {k: dict(zip(("mean_ic", "t_nw5", "dates"), nw_mean_t(v[cut:]))) for k, v in ics.items()}
    names_per_day = np.bincount(A10["di"], minlength=nd)
    pre_rows = int((A10["di"] < cut).sum())
    return {"symbols": int(len(np.unique(A10["sid"][A10["di"] < cut]))), "symbols_in_file": len(syms),
            "symbol_days": pre_rows, "dates": cut,
            "period": f"{str(dates[0])[:10]}..{str(dates[cut - 1])[:10]}",
            "names_per_day_median": float(np.median(names_per_day[:cut])),
            "drops": {"T10": ainfo["T10"], **cinfo}, "ic": res,
            "same_panel_2016_on": {"period": f"{str(dates[cut])[:10]}..{str(dates[-1])[:10]}", "dates": nd - cut,
                                   "names_per_day_median": float(np.median(names_per_day[cut:])), "ic": post}}


def book_stats(score, A10, nd, boots, ysl, U, M, rule):
    di, sid = A10["di"], A10["sid"]
    idx = np.flatnonzero(np.isfinite(score))
    # ties (e.g. many names with clv = 0) are broken by a fixed pseudo-random key, not by symbol order
    x = sid[idx].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + di[idx].astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(29)
    order = idx[np.lexsort((x, -score[idx], di[idx]))]
    ds = di[order]
    gs = np.r_[0, np.flatnonzero(np.diff(ds)) + 1]
    rank = np.arange(len(order)) - np.repeat(gs, np.diff(np.r_[gs, len(order)]))
    rows = []
    for N in NS:
        pk = order[rank < N]
        dd = di[pk]
        cnt = np.bincount(dd, minlength=nd).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            dmean = lambda v: np.bincount(dd, weights=np.asarray(v, np.float64)[pk], minlength=nd) / np.where(
                cnt > 0, cnt, np.nan)
            raw = {leg: dmean(A10["r_" + leg]) for leg in ("cc", "oc", "co")}
            hit = {leg: dmean(A10["r_" + leg] >= HI) for leg in ("cc", "oc", "co")}
            mh = {leg: dmean(M["hit_" + leg]) for leg in ("cc", "oc", "co")}
            mm = {leg: dmean(M["mean_" + leg]) for leg in ("cc", "oc", "co")}
            p310 = dmean((A10["r_cc"] >= HI) & (A10["r_cc"] <= LO_HIT))
        key = sid[pk].astype(np.int64) * (nd + 1) + dd
        stay = np.isin(key - 1, key)                  # same name was also picked the previous session
        first_day = dd == dd.min()
        turnover = 1.0 - stay[~first_day].mean() if (~first_day).any() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            new_share = 1.0 - np.bincount(dd, weights=stay.astype(np.float64), minlength=nd) / np.where(cnt > 0, cnt, np.nan)
        series = {}
        for leg in ("cc", "oc", "co"):
            series[f"raw_{leg}"] = raw[leg]
            series[f"excess_{leg}"] = raw[leg] - U["mean_" + leg]
            series[f"excess_vs_atr_matched_{leg}"] = raw[leg] - mm[leg]
            series[f"hit_{leg}"] = hit[leg]
            series[f"hit_atr_matched_{leg}"] = mh[leg]
            series[f"net_raw_{leg}"] = raw[leg] - COST_RT
            series[f"net_excess_{leg}"] = raw[leg] - U["mean_" + leg] - COST_RT
        series["p_3_10_cc"] = p310
        series["net_raw_cc_turnover_adj"] = raw["cc"] - COST_RT * new_share   # held names pay no new round trip
        row = {"rule": rule, "N": N, "picks": int(cnt.sum()), "days": int((cnt > 0).sum()),
               "turnover_new_names_per_day": float(turnover)}
        row.update({k: boots["all"].mean(v) for k, v in series.items()})
        row["by_year"] = [{"year": y, "days": int((cnt[s] > 0).sum()),
                           **{k: boots[y].mean(v[s]) for k, v in series.items()
                              if k in ("raw_cc", "excess_cc", "excess_vs_atr_matched_cc", "hit_cc",
                                       "hit_atr_matched_cc", "net_raw_cc", "net_raw_cc_turnover_adj", "raw_oc",
                                       "excess_oc", "net_raw_oc", "raw_co", "excess_co", "net_raw_co")}}
                          for y, s in ysl.items()]
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- main
def run(args):
    R = {"meta": {"script": "probe_base_rates.py", "run_started": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "quick_mode": bool(args.quick), "source": str(OHLCV), "load_from": LOAD_FROM,
                  "period_feature_dates": f"{START}..{END}", "bootstrap": f"{NBOOT} x {BLOCK}-session moving blocks",
                  "ic_t": f"Newey-West lag {NW_LAG}", "cost_round_trip": COST_RT,
                  "min_T10_names_per_date": MIN_T10_NAMES, "event_proxy": f"|r_co|>{EVENT_GAP} & vol_z(t+1)>{EVENT_VZ}"}}
    syms, df = load_bars(OHLCV, True, LOAD_FROM, "2026-12-31", args.quick)
    log(f"loaded {len(df):,} US rows, {len(syms):,} symbols")
    R["meta"]["us_rows_loaded"], R["meta"]["us_symbols"] = len(df), len(syms)
    cal, G, present, ginfo = build_grid(df)
    del df
    gc.collect()
    cinfo = clean_ohlc(G, present)
    del present
    last_ci = ginfo["symbol_last_ci"]
    sep1 = np.searchsorted(cal, np.datetime64("2026-09-01"))
    yrs_cal = pd.DatetimeIndex(cal).year.to_numpy()
    R["data"] = {"grid": {k: v for k, v in ginfo.items() if not k.startswith("symbol_")}, "cleaning": cinfo,
                 "latest_date": str(cal[-1])[:10],
                 "symbols_last_bar_before_2026_09_01": int((last_ci < sep1).sum()),
                 "symbols_last_bar_before_2026_01_01": int((last_ci < np.searchsorted(cal, np.datetime64("2026-01-01"))).sum()),
                 "symbols_first_bar_by_year": {int(y): int(c) for y, c in zip(*np.unique(
                     yrs_cal[ginfo["symbol_first_ci"]], return_counts=True))}}
    log("grid built; computing features")
    F, T = compute_features(G, full=True)
    # partial-bar diagnostic: latest date's volume vs prior-20-session mean, against the previous 20 dates
    vr, ci = F.pop("vol_ratio_diag"), G["ci"]
    lastc = len(cal) - 1
    ref = [float(np.nanmedian(vr[ci == c])) for c in range(lastc - 20, lastc)]
    R["data"]["latest_date_check"] = {"date": str(cal[lastc])[:10], "symbols": int(np.isfinite(G["close"][ci == lastc]).sum()),
                                      "median_volume_vs_prior20_mean": float(np.nanmedian(vr[ci == lastc])),
                                      "same_ratio_previous_20_dates_median": float(np.median(ref))}
    log("features done; building analysis frame")
    A, dates, ainfo = build_analysis(cal, G, F, T, START, END, FEAT_COLS, MIN_T10_NAMES)
    del G, F, T, vr, ci
    gc.collect()
    nd = len(dates)
    ysl, yrs_date = year_slices(dates)
    yrs_row = yrs_date[A["di"]]
    boots = {"all": BlockBoot(nd, SEED)}
    boots.update({y: BlockBoot(s.stop - s.start, SEED + y) for y, s in ysl.items()})
    n10 = np.bincount(A["di"][A["t10"]], minlength=nd)
    n2 = np.bincount(A["di"], minlength=nd)
    R["data"]["sample"] = {**ainfo, "dates": nd, "first_date": str(dates[0])[:10], "last_date": str(dates[-1])[:10],
                           "T10_names_per_day": {"median": float(np.median(n10)), "min": int(n10.min()), "max": int(n10.max())},
                           "T2_names_per_day": {"median": float(np.median(n2)), "min": int(n2.min()), "max": int(n2.max())},
                           "T10_names_per_day_by_year": {y: float(n10[s].mean()) for y, s in ysl.items()}}
    log(f"analysis frame: {len(A['di']):,} T2 symbol-days ({int(A['t10'].sum()):,} T10) over {nd} dates")
    write_json(R)

    R["s1"] = section1(A, dates, nd, boots, ysl, yrs_row)
    write_json(R)

    m10 = A["t10"] & np.isfinite(A["atr_pct14"])
    A10 = {k: v[m10] for k, v in A.items() if k not in ("t10", "dec_T2")}
    A10["dec"] = A10.pop("dec_T10")
    del A, yrs_row
    gc.collect()
    di10 = A10["di"]
    U = {}
    cnt = np.bincount(di10, minlength=nd).astype(np.float64)
    for leg in ("cc", "oc", "co"):
        U["mean_" + leg] = np.bincount(di10, A10["r_" + leg].astype(np.float64), nd) / cnt
    M = matched_arrays(A10, nd)
    R["s3"] = section3(A10, nd, boots["all"], M)
    log("section 3 done")
    write_json(R)

    clv = A10["clv_1d"]
    z = np.bincount(di10, (clv == 0).astype(np.float64), nd)
    R["data"]["clv_ties"] = {"share_T10_rows_clv_eq_0": float(np.mean(clv == 0)),
                             "share_T10_rows_clv_eq_1": float(np.mean(clv == 1)),
                             "median_names_per_day_clv_eq_0": float(np.median(z))}
    comps = composite_scores(A10)
    R["s4"] = section4(A10, nd, ysl, comps)
    write_json(R)

    # Section 5: three best single features by |t| of mean IC vs r_cc (sign-adjusted), plus the composites
    singles = sorted(((abs(v["r_cc"]["t_nw5"] or 0), n) for n, v in R["s4"].items() if n not in comps), reverse=True)[:3]
    rules = []
    feat_lookup = {n: (c, s) for n, c, s in FEATURES}
    for _, n in singles:
        c, s = feat_lookup[n]
        flip = 1 if R["s4"][n]["r_cc"]["mean_ic"] >= 0 else -1
        rules.append((n if flip == 1 else f"-({n})", flip * s * A10[c].astype(np.float64)))
    rules += list(comps.items())
    R["s5"] = {"rules": [r for r, _ in rules], "books": []}
    for name, sc in rules:
        R["s5"]["books"] += book_stats(sc, A10, nd, boots, ysl, U, M, name)
        log(f"book {name} done")
    R["s5"]["universe_daily_mean_cc"] = boots["all"].mean(U["mean_cc"])
    R["s5"]["universe_daily_mean_oc"] = boots["all"].mean(U["mean_oc"])
    R["s5"]["universe_daily_mean_co"] = boots["all"].mean(U["mean_co"])
    write_json(R)
    del A10, M, comps
    gc.collect()

    if not args.no_long:
        try:
            R["s4_long"] = section4_long(args.quick)
            log("long-run panel IC done")
        except Exception as e:  # the long check is optional
            R["s4_long"] = {"error": repr(e)}
            log(f"long-run panel failed: {e!r}")
    R["meta"]["runtime_sec"] = round(time.time() - T0, 1)
    R["meta"]["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
    write_json(R)
    return R


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 8)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(R):
    tmp = JSON_OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean(R), indent=1))
    os.replace(tmp, JSON_OUT)


# ----------------------------------------------------------------------------------------------- markdown
def P(c, d=2):
    """probability triple -> 'x.xx [lo, hi]' in %"""
    if c is None or c[0] is None:
        return "n/a"
    if c[1] is None:
        return f"{100 * c[0]:.{d}f}"
    return f"{100 * c[0]:.{d}f} [{100 * c[1]:.{d}f}, {100 * c[2]:.{d}f}]"


def p(c, d=2):
    return "n/a" if c is None or c[0] is None else f"{100 * c[0]:.{d}f}"


def B(c, d=1):
    """return triple -> basis points with CI"""
    if c is None or c[0] is None:
        return "n/a"
    if c[1] is None:
        return f"{1e4 * c[0]:+.{d}f}"
    return f"{1e4 * c[0]:+.{d}f} [{1e4 * c[1]:+.{d}f}, {1e4 * c[2]:+.{d}f}]"


def b(x, d=1):
    v = x[0] if isinstance(x, list) else x
    return "n/a" if v is None else f"{1e4 * v:+.{d}f}"


def tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def icf(s, key="mean_ic"):
    if s is None or s.get(key) is None:
        return "n/a"
    t = s.get("t_nw5")
    return f"{s[key]:+.3f} ({t:+.1f})" if t is not None else f"{s[key]:+.3f}"


def best_book(R, N=10):
    rows = [r for r in R["s5"]["books"] if r["N"] == N]
    return max(rows, key=lambda r: r["excess_cc"][0])


def render(R):
    m, d, smp = R["meta"], R["data"], R["data"]["sample"]
    s1, s4, s5 = R["s1"], R["s4"], R["s5"]
    t10 = next(r for r in s1["pooled"] if r["tier"] == "T10" and r["subset"] == "all")
    t2 = next(r for r in s1["pooled"] if r["tier"] == "T2" and r["subset"] == "all")
    L = ["# M-023 next-day upside ranker: feasibility probe", "", headline(R), "",
         f"Run {m['run_started']} ({m.get('runtime_sec', '?')} s, peak RAM {m.get('peak_rss_gb', '?')} GB) by "
         "`probe/probe_base_rates.py`; every table (plus T2 deciles, ex-event by year, all IC by year) is in "
         "`probe_results.json`." + (" **QUICK MODE (1/8 of symbols): numbers are not meaningful.**"
                                    if m.get("quick_mode") else ""),
         f"Data: {m['us_symbols']:,} US symbols, TradingView/IBKR daily bars (split+dividend adjusted). Feature dates "
         f"t = {smp['first_date']}..{smp['last_date']}, {smp['dates']:,} sessions ({smp['dates_dropped_thin_T10']} "
         f"sessions {smp['dates_dropped_range'][0] if smp['dates_dropped_range'] else ''}.."
         f"{smp['dates_dropped_range'][1] if smp['dates_dropped_range'] else ''} dropped: < {MIN_T10_NAMES} T10 names "
         f"because most symbols' history starts 2016-03-30). T10 = median 20d $ volume >= $10M and close >= $5 "
         f"(median {smp['T10_names_per_day']['median']:.0f} names/day); T2 = >= $2M and >= $1 "
         f"({smp['T2_names_per_day']['median']:.0f}/day).",
         f"Dropped as data errors: |r_cc| > 100%: T10 {smp['T10']['dropped_abs_r_cc_gt_100pct']}, T2 "
         f"{smp['T2']['dropped_abs_r_cc_gt_100pct']} symbol-days; |r_oc| or |r_co| > 100% (bad open print): T10 "
         f"{smp['T10']['dropped_abs_leg_gt_100pct']}, T2 {smp['T2']['dropped_abs_leg_gt_100pct']}; missing/zero "
         f"OHLC bars: {d['cleaning']['rows_missing_or_zero_ohlc']}.",
         "Stats: rates and means pool symbol-days (sum/count); [CI] = 95% moving-block bootstrap over dates (21 "
         "sessions, 1,000 resamples). Returns in bp (1 bp = 0.01%), probabilities in %, n = symbol-days. Event "
         "proxy = label day with |overnight gap| > 8% and volume z > 3 (the file has no earnings dates).", ""]
    # ---- Section 1
    L += ["## 1. Base rates of the label (next session)", ""]
    rows = []
    for r in s1["pooled"]:
        if r["tier"] == "T2" and r["subset"] == "event_only":
            continue
        rows.append([f"{r['tier']} {r['subset']}", "r_cc", f"{r['n']:,}", r["dates"], P(r["p_ge3_cc"]),
                     P(r["p_3_10_cc"]), p(r["p_gt10_cc"]), p(r["p_le_m3_cc"]), B(r["mean_cc"]), b(r["median_cc"])])
        if r["subset"] == "all" and r["tier"] == "T10":
            for leg in ("oc", "co"):
                rows.append([f"{r['tier']} all", f"r_{leg}", f"{r['n']:,}", r["dates"], P(r[f"p_ge3_{leg}"]),
                             P(r[f"p_3_10_{leg}"]), p(r[f"p_gt10_{leg}"]), p(r[f"p_le_m3_{leg}"]),
                             B(r[f"mean_{leg}"]), ""])
    L += tbl(["Universe", "leg", "n", "dates", "P(>=3%)", "P(3-10%)", "P(>10%)", "P(<=-3%)", "mean bp",
              "median bp"], rows)
    L += ["", f"Event-proxy days are {p(t10['event_rate'])}% of T10 symbol-days and hold "
              f"{P(t10['event_share_of_3_10'], 1)}% of its 3-10% hits (T2: {p(t2['event_rate'])}% / "
              f"{P(t2['event_share_of_3_10'], 1)}%). **By within-date ATR(14)% decile, T10** (10 = most volatile; "
              "asym = P(>=3%) - P(<=-3%) in pp; r_co/r_oc columns are Section 2):", ""]
    rows = []
    for r in s1["deciles"]["T10"]:
        rows.append([r["decile"], f"{100 * r['median_atr_pct']:.1f}", f"{r['n']:,}", P(r["p_ge3_cc"]),
                     p(r["p_3_10_cc"]), p(r["p_gt10_cc"]), p(r["p_le_m3_cc"]), P(r["asym_cc"]), B(r["mean_cc"]),
                     b(r["median_cc"]), B(r["mean_co"]), B(r["mean_oc"]), p(r["ex_event"]["p_3_10_cc"])])
    L += tbl(["Dec", "med ATR%", "n", "P(>=3%)", "P(3-10%)", "P(>10%)", "P(<=-3%)", "asym pp", "mean r_cc bp",
              "med bp", "mean r_co bp", "mean r_oc bp", "P(3-10%) ex-ev"], rows)
    L += ["", "**By year, T10** (year of feature date t; 2026 = Jan-Sep):", ""]
    rows = []
    for r in s1["by_year"]["T10"]["all"]:
        rows.append([r["year"], r["dates"], f"{r['n']:,}", P(r["p_ge3_cc"]), p(r["p_3_10_cc"]), p(r["p_gt10_cc"]),
                     p(r["p_le_m3_cc"]), B(r["mean_cc"]), b(r["median_cc"]), B(r["mean_oc"]),
                     p(r["event_share_of_3_10"], 1)])
    L += tbl(["Year", "dates", "n", "P(>=3%)", "P(3-10%)", "P(>10%)", "P(<=-3%)", "mean r_cc bp", "med bp",
              "mean r_oc bp", "event % of hits"], rows)
    # ---- Section 2
    L += ["", "## 2. Which leg carries the return (T10; per-decile numbers are the r_co / r_oc columns above)"]
    L += verdict_s2(R) + [""]
    # ---- Section 3
    L += ["## 3. Conditional base rates (T10). ATR-matched = same-day universe rate of each row's ATR decile, "
          "averaged over the condition's rows (what volatility alone predicts)", ""]
    rows = []
    for r in R["s3"]:
        rows.append([r["condition"], f"{r['n']:,}", r["dates"], P(r["p_ge3"]), p(r["p_ge3_atr_matched"]),
                     P(r["uplift_vs_matched"]), p(r["p_le_m3"]), B(r["mean_cc"]), b(r["mean_cc_atr_matched"]),
                     B(r["excess_vs_matched"])])
    L += tbl(["Condition at close t", "n", "dates", "P(r_cc>=3%)", "ATR-matched", "uplift pp", "P(<=-3%)",
              "mean r_cc bp", "ATR-matched bp", "mean - matched bp"], rows)
    # ---- Section 4
    years = sorted({int(y) for v in s4.values() for y in v["r_cc"]["by_year"]})
    nd_ic = max(v["r_cc"]["dates"] or 0 for v in s4.values())
    L += ["", f"## 4. Daily cross-sectional rank IC (T10, Spearman within date, mean over up to {nd_ic:,} dates, "
              "NW-5 t in brackets; % yrs = share of years with mean IC > 0; year columns = IC x 100 vs r_cc)", ""]
    rows = []
    for n, v in s4.items():
        py = lambda t: "n/a" if v[t]["pct_years_ic_gt0"] is None else f"{v[t]['pct_years_ic_gt0']:.0f}"
        by = v["r_cc"]["by_year"]
        yc = [("" if by.get(str(y), {}).get("mean_ic") is None else f"{100 * by[str(y)]['mean_ic']:+.1f}")
              for y in years]
        rows.append([n, icf(v["r_cc"]), py("r_cc"), icf(v["r_oc"]), py("r_oc"), icf(v["r_co"]), icf(v["hit"]),
                     py("hit")] + yc)
    L += tbl(["Feature", "IC r_cc (t)", "%yrs", "IC r_oc (t)", "%yrs", "IC r_co (t)", "IC hit>=3% (t)", "%yrs"]
             + [f"'{str(y)[2:]}" for y in years], rows)
    lg = R.get("s4_long")
    if lg and "ic" in lg:
        ly = sorted({int(y) for v in lg["ic"].values() for y in v["r_cc"]["by_year"]})
        post = lg["same_panel_2016_on"]
        L += ["", f"**2000-2015 check** (edge-lab panel: {lg['symbols']} large US names that survive to 2026, "
                  f"split-repaired, T10 filter, median {lg['names_per_day_median']:.0f} names/day, "
                  f"{lg['symbol_days']:,} symbol-days, {lg['dates']:,} dates); year columns = IC x 100 vs r_cc; last "
                  f"column = the same panel {post['period']} ({post['names_per_day_median']:.0f} names/day):", ""]
        rows = []
        for n, v in lg["ic"].items():
            by = v["r_cc"]["by_year"]
            rows.append([n, icf(v["r_cc"]), icf(v["r_oc"]), icf(v["r_co"])]
                        + [("" if by.get(str(y), {}).get("mean_ic") is None else f"{100 * by[str(y)]['mean_ic']:+.1f}")
                           for y in ly] + [icf(post["ic"][n]["r_cc"])])
        L += tbl(["Feature", "IC r_cc (t)", "IC r_oc (t)", "IC r_co (t)"] + [f"'{str(y)[2:]}" for y in ly]
                 + ["2016+ r_cc (t)"], rows)
    # ---- Section 5
    L += ["", "## 5. Top-N daily books (T10; buy close t, sell close t+1, equal weight)",
          f"Rules: the three single features with the largest |t| vs r_cc, plus two composites. Excess = picks minus "
          f"the T10 equal-weight mean that day ({B(s5['universe_daily_mean_cc'])} bp/day). Net = raw - 20 bp (a full "
          "round trip every day); turnover = share of picks not held the day before; picks = days x N.", ""]
    rows = []
    for r in s5["books"]:
        rows.append([r["rule"], r["N"], f"{r['picks']:,}", B(r["raw_cc"]), B(r["excess_cc"]),
                     B(r["excess_vs_atr_matched_cc"]), p(r["hit_cc"], 1), p(r["hit_atr_matched_cc"], 1),
                     B(r["net_raw_cc"]), b(r["net_raw_cc_turnover_adj"]), f"{100 * r['turnover_new_names_per_day']:.0f}%"])
    L += tbl(["Rule", "N", "picks", "raw bp/day", "excess bp", "vs ATR-matched bp", "hit %", "ATR-match hit %",
              "net raw bp", "net at actual turnover", "turnover"], rows)
    comp_rows = [r for r in s5["books"] if r["rule"].startswith("comp")]
    bc = max((r for r in comp_rows if r["N"] == 10), key=lambda r: r["excess_cc"][0])["rule"]
    L += ["", f"**Other legs for the best composite by top-10 r_cc excess = {bc}**: buy next open / sell next close "
              f"(r_oc; universe {b(s5['universe_daily_mean_oc'])} bp/day) and buy close / sell next open (r_co; universe "
              f"{b(s5['universe_daily_mean_co'])} bp/day); both pay the 20 bp round trip every day:", ""]
    rows = []
    for r in comp_rows:
        if r["rule"] == bc:
            rows.append([r["N"], B(r["raw_oc"]), B(r["excess_oc"]), B(r["excess_vs_atr_matched_oc"]),
                         p(r["hit_oc"], 1), p(r["hit_atr_matched_oc"], 1), b(r["net_raw_oc"]), B(r["raw_co"]),
                         B(r["excess_co"]), B(r["net_raw_co"])])
    L += tbl(["N", "raw r_oc bp", "excess r_oc", "vs ATR-matched", "hit(r_oc>=3%) %", "ATR-match %", "net r_oc",
              "raw r_co bp", "excess r_co", "net r_co"], rows)
    bb10 = best_book(R, 10)
    bb5 = next(r for r in s5["books"] if r["rule"] == bb10["rule"] and r["N"] == 5)
    L += ["", f"**By year, best rule by pooled top-10 r_cc excess = {bb10['rule']}:**", ""]
    rows = []
    for y5, y10 in zip(bb5["by_year"], bb10["by_year"]):
        rows.append([y5["year"], y5["days"], B(y5["excess_cc"]), b(y5["net_raw_cc"]), p(y5["hit_cc"], 1),
                     B(y10["excess_cc"]), b(y10["net_raw_cc"]), b(y10["net_raw_cc_turnover_adj"]), p(y10["hit_cc"], 1),
                     b(y10["excess_oc"]), b(y10["excess_co"])])
    L += tbl(["Year", "days", "top-5 excess bp", "top-5 net raw", "top-5 hit %", "top-10 excess bp",
              "top-10 net raw", "top-10 net at actual t/o", "top-10 hit %", "top-10 r_oc excess", "top-10 r_co excess"],
             rows)
    # ---- Section 6
    L += ["", "## 6. Verdict"] + verdict(R)
    text = "\n".join(L) + "\n"
    MD_OUT.write_text(text)
    return text.count("\n")


def verdict_s2(R):
    t10 = next(r for r in R["s1"]["pooled"] if r["tier"] == "T10" and r["subset"] == "all")
    dec = R["s1"]["deciles"]["T10"]
    co_pos = sum(1 for r in dec if r["mean_co"][1] is not None and r["mean_co"][1] > 0)
    oc_pos = sum(1 for r in dec if r["mean_oc"][1] is not None and r["mean_oc"][1] > 0)
    oc_neg = sum(1 for r in dec if r["mean_oc"][2] is not None and r["mean_oc"][2] < 0)
    return [f"Pooled T10: overnight r_co {B(t10['mean_co'])} bp vs intraday r_oc {B(t10['mean_oc'])} bp per symbol-day. "
            f"Overnight is positive with the CI above zero in {co_pos} of 10 ATR deciles and grows with volatility "
            f"({b(dec[0]['mean_co'])} to {b(dec[-1]['mean_co'])} bp); intraday's CI "
            + ("includes zero in all 10 deciles" if oc_pos == 0 and oc_neg == 0 else
               f"is above zero in {oc_pos} and below zero in {oc_neg} of 10 deciles")
            + f" and its mean slides to {b(dec[-1]['mean_oc'])} bp in the most volatile decile.",
            "**Verdict:** a model that scores after the close and buys at the next open captures r_oc, and that leg is "
            "not positive at all before costs (about zero for calm names, negative for volatile ones). The return accrues "
            "overnight, so only an entry in the closing auction (scores computed minutes before the close) collects it."]


def headline(R):
    s4, books = R["s4"], R["s5"]["books"]
    best_cc = max(abs(v["r_cc"]["mean_ic"]) for v in s4.values())
    net_cc = any(r["net_raw_cc"][1] is not None and r["net_raw_cc"][1] > 0 for r in books)
    net_co = any(r["net_raw_co"][1] is not None and r["net_raw_co"][1] > 0 for r in books)
    t10 = next(r for r in R["s1"]["pooled"] if r["tier"] == "T10" and r["subset"] == "all")
    return ("**Headline:** as framed (names that rise 3-10% tomorrow) the label mostly selects volatile stocks, whose odds "
            f"of falling 3% rise just as fast; the measurable 1-day edge is small (largest |IC| vs r_cc {best_cc:.3f}) and sits "
            f"in the overnight leg ({b(t10['mean_co'])} bp/day overnight vs {b(t10['mean_oc'])} intraday); "
            + ("no simple top-N rule clears a 20 bp daily round trip with confidence. "
               if not (net_cc or net_co) else "some simple rules clear 20 bp costs (Section 5). ")
            + "Worth building only as a closing-auction model with a volatility-adjusted target, judged against the "
              "Section 5 books. Details in Section 6.")


def _signed(n, v):
    """Present a feature in its profitable direction: flip the name, IC and % of positive years when IC < 0."""
    if v["mean_ic"] is not None and v["mean_ic"] < 0:
        pct = None if v["pct_years_ic_gt0"] is None else 100 - v["pct_years_ic_gt0"]
        return (n[1:] if n.startswith("-") else f"-{n}"), -v["mean_ic"], -v["t_nw5"], pct
    return n, v["mean_ic"], v["t_nw5"], v["pct_years_ic_gt0"]


def verdict(R):
    s1, s4, s5, d = R["s1"], R["s4"], R["s5"], R["data"]
    dec = s1["deciles"]["T10"]
    d1, d10 = dec[0], dec[-1]
    t10 = next(r for r in s1["pooled"] if r["tier"] == "T10" and r["subset"] == "all")
    asym_max = max(abs(r["asym_cc"][0]) for r in dec)
    asym_sig = sum(1 for r in dec if r["asym_cc"][1] is not None and (r["asym_cc"][1] > 0 or r["asym_cc"][2] < 0))
    atr = s4["atr_pct14"]
    meets = lambda v: (v["mean_ic"] is not None and v["t_nw5"] is not None and abs(v["mean_ic"]) >= 0.02
                       and abs(v["t_nw5"]) >= 3)
    cc_ok = [n for n, v in s4.items() if meets(v["r_cc"])]
    co_ok = sorted(((abs(v["r_co"]["t_nw5"]), n) for n, v in s4.items() if meets(v["r_co"])), reverse=True)
    oc_ok = [n for n, v in s4.items() if meets(v["r_oc"])]
    top_cc = sorted(s4.items(), key=lambda kv: -abs(kv[1]["r_cc"]["t_nw5"] or 0))[:4]
    fmt = []
    for n, v in top_cc:
        nn, ic, t, pct = _signed(n, v["r_cc"])
        fmt.append(f"{nn} {ic:+.3f} (t {t:.1f}, positive in {pct:.0f}% of years)")
    co_txt = ", ".join(f"{_signed(n, s4[n]['r_co'])[0]} {_signed(n, s4[n]['r_co'])[1]:+.3f} "
                       f"(t {_signed(n, s4[n]['r_co'])[2]:.1f})" for _, n in co_ok[:4])
    max_co = max(abs(v["r_co"]["mean_ic"]) for v in s4.values())
    max_oc = max(abs(v["r_oc"]["mean_ic"]) for v in s4.values())
    lg = R.get("s4_long", {}).get("ic", {})
    long_txt = ""
    if "-r_1d" in lg:
        post = R["s4_long"]["same_panel_2016_on"]["ic"]
        parts = [f"{n} {lg[n]['r_cc']['mean_ic']:+.3f} (t {lg[n]['r_cc']['t_nw5']:.1f}) then "
                 f"{post[n]['r_cc']['mean_ic']:+.3f} (t {post[n]['r_cc']['t_nw5']:.1f})" for n in ("-r_1d", "-r_2d", "-r_5d")]
        dec_pct = [100 * (1 - post[n]["r_cc"]["mean_ic"] / lg[n]["r_cc"]["mean_ic"]) for n in ("-r_1d", "-r_2d", "-r_5d")]
        long_txt = (" On the same 2000-2026 large-cap survivor panel, reversal vs r_cc went from 2000-2015 to 2016+: "
                    + "; ".join(parts) + f", i.e. {min(dec_pct):.0f}-{max(dec_pct):.0f}% weaker, not gone.")
    books = s5["books"]
    bb10 = best_book(R, 10)
    bb5 = next(r for r in books if r["rule"] == bb10["rule"] and r["N"] == 5)
    comp10 = max((r for r in books if r["rule"].startswith("comp") and r["N"] == 10), key=lambda r: r["excess_cc"][0])
    sig = [r for r in books if r["N"] in (5, 10) and r["excess_cc"][1] is not None and r["excess_cc"][1] > 0]
    sig_txt = "; ".join(f"{r['rule']} top-{r['N']} {B(r['excess_cc'])}" for r in sig) or "none"
    netpos = [r for r in books if r["net_raw_cc"][1] is not None and r["net_raw_cc"][1] > 0]
    lowto = min((r for r in books if r["N"] == 10), key=lambda r: r["turnover_new_names_per_day"])
    best_excess = max(r["excess_cc"][0] for r in books if r["N"] in (5, 10))
    ld = d["latest_date_check"]
    co_sig = sum(1 for r in books if r["excess_co"][1] is not None and r["excess_co"][1] > 0)
    co_best = max(books, key=lambda r: r["excess_co"][0])
    co_net = max(books, key=lambda r: r["net_raw_co"][0])
    univ = s5["universe_daily_mean_cc"][0]
    out = [
        f"- **(a) The 3-10% label is mostly a volatility selection.** P(r_cc >= 3%) rises from {p(d1['p_ge3_cc'], 1)}% in "
        f"the calmest ATR decile to {p(d10['p_ge3_cc'], 1)}% in the most volatile, but P(r_cc <= -3%) rises in lockstep "
        f"({p(d1['p_le_m3_cc'], 1)}% to {p(d10['p_le_m3_cc'], 1)}%): the up-minus-down gap never exceeds {100 * asym_max:.1f} pp "
        f"(CI clear of zero in {asym_sig} of 10 deciles) and the median next-day return falls from {b(d1['median_cc'])} to "
        f"{b(d10['median_cc'])} bp. ATR alone has IC {atr['hit']['mean_ic']:+.3f} (t {atr['hit']['t_nw5']:.0f}) with the "
        f"3% hit flag but {atr['r_cc']['mean_ic']:+.3f} with the return. Event-proxy days ({p(t10['event_rate'])}% of rows) "
        f"hold only {p(t10['event_share_of_3_10'], 1)}% of 3-10% hits (but {p(t10['event_share_of_gt10'], 0)}% of >10% "
        "moves), so the band is not event-driven. Use it only volatility-adjusted (r_cc / ATR, or hit minus loss) and "
        "always judge precision against the ATR-matched hit rate.",
        f"- **(b) Target the overnight leg: enter in the closing auction (close-to-close or close-to-open), never at the "
        f"next open.** Overnight carries the mean ({b(t10['mean_co'])} vs {b(t10['mean_oc'])} bp/day) and most of the "
        f"cross-sectional signal (largest |IC| {max_co:.3f} vs r_co, {max_oc:.3f} vs r_oc). {comp10['rule']} top-10: bought "
        f"at the next open {b(comp10['raw_oc'])} bp gross / {b(comp10['net_raw_oc'])} net; close-to-open "
        f"{b(comp10['raw_co'])} / {b(comp10['net_raw_co'])}; close-to-close {b(comp10['raw_cc'])} / "
        f"{b(comp10['net_raw_cc'])}. Close-to-open excess has a CI above zero in {co_sig} of {len(books)} rule x N books "
        f"(best {co_best['rule']} top-{co_best['N']} {B(co_best['excess_co'])}), but no book clears the 20 bp cost with "
        f"confidence (best net {co_net['rule']} top-{co_net['N']} {B(co_net['net_raw_co'])}); part of a volatile "
        "loser's close-to-open gain is likely bid-ask bounce in the closing print, and real closing/opening-auction costs "
        "for such names can exceed 20 bp.",
        f"- **(c) No 1-day feature reaches |IC| >= 0.02 with t >= 3 against r_cc**"
        + (f" except {', '.join(cc_ok)}" if cc_ok else "") + f" (2016-2026). Strongest: {'; '.join(fmt)}. "
        f"Persistent but small. Against the overnight leg {len(co_ok)} clear the bar: {co_txt}"
        + (f"; against r_oc: {', '.join(oc_ok)}" if oc_ok else "; against r_oc none") + "." + long_txt,
        f"- **(d) Benchmark for the ML model.** Best simple rule by top-10 excess, {bb10['rule']}: top-5 "
        f"{b(bb5['raw_cc'])} bp/day gross, {B(bb5['excess_cc'])} over the universe, {b(bb5['net_raw_cc'])} net of a 20 bp "
        f"daily round trip; top-10 {b(bb10['raw_cc'])} gross, {B(bb10['excess_cc'])} excess, {b(bb10['net_raw_cc'])} net. "
        f"Excess with a CI clear of zero at N = 5/10: {sig_txt}. "
        + (f"Net-positive with CI above zero: {', '.join(r['rule'] + ' top-' + str(r['N']) for r in netpos)}. "
           if netpos else "No rule is net-positive with confidence at a full daily round trip. ")
        + f"At actual turnover the lowest-churn rule ({lowto['rule']}, {100 * lowto['turnover_new_names_per_day']:.0f}% "
        f"new names/day) nets {b(lowto['net_raw_cc_turnover_adj'])} bp/day, but its excess over the universe "
        f"({B(lowto['excess_cc'])}) is not significant; the rest is the market's own {1e4 * univ:+.1f} bp/day. Bar for M-023: more than ~{1e4 * best_excess:.0f} bp/day of excess at top-5/10 with "
        "a CI above zero, at a turnover that leaves it positive after costs.",
        f"- **(e) Data caveats.** Survivorship: no US symbol's last bar is before 2026-01-01 and only "
        f"{d['symbols_last_bar_before_2026_09_01']} end before 2026-09-01, so names delisted in 2016-2025 are missing "
        f"(symbols with history grow from {d['symbols_first_bar_by_year'].get('2015', 0) + d['symbols_first_bar_by_year'].get('2016', 0):,} "
        f"in 2016 to {R['meta']['us_symbols']:,}); this flatters buying losers and volatile names. Prices are split+dividend "
        "back-adjusted (overnight includes dividends; the $5 floor uses adjusted closes). The latest bar "
        f"({ld['date']}) looks complete (median volume {ld['median_volume_vs_prior20_mean']:.2f}x its prior-20 mean vs "
        f"{ld['same_ratio_previous_20_dates_median']:.2f}x on the previous 20 dates) and lies outside the label window. "
        f"clv = 0 (close at the low) for {100 * d['clv_ties']['share_T10_rows_clv_eq_0']:.1f}% of T10 rows, so the "
        "-clv book picks among ties by a fixed pseudo-random key. No earnings dates: the event proxy is a gap/volume heuristic."]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-long", action="store_true", help="skip the 2000-2015 edge-lab panel check")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.quick:  # 1/8 of the symbols: scale the per-date name floors down accordingly
        global MIN_T10_NAMES, MIN_IC_NAMES
        MIN_T10_NAMES, MIN_IC_NAMES = MIN_T10_NAMES // 8, MIN_IC_NAMES // 8
    if args.render_only:
        R = json.loads(JSON_OUT.read_text())
    else:
        R = json.loads(json.dumps(_clean(run(args))))
    # Section 2 as its own JSON table (a view of the decile legs already computed in s1) + the rendered verdict
    R["s2"] = [{"decile": "all", **{k: next(r for r in R["s1"]["pooled"] if r["tier"] == "T10" and r["subset"] == "all")[k]
                                    for k in ("n", "dates", "mean_co", "mean_oc", "mean_cc")}}] + [
        {"decile": r["decile"], "n": r["n"], "dates": r["dates"], "mean_co": r["mean_co"], "mean_oc": r["mean_oc"],
         "mean_cc": r["mean_cc"], "ex_event_mean_co": r["ex_event"]["mean_co"], "ex_event_mean_oc": r["ex_event"]["mean_oc"]}
        for r in R["s1"]["deciles"]["T10"]]
    R["s6_verdict"] = {"headline": headline(R), "section2": verdict_s2(R), "points": verdict(R)}
    write_json(R)
    n = render(R)
    log(f"wrote {MD_OUT.name} ({n} lines) and {JSON_OUT.name}")


if __name__ == "__main__":
    main()
