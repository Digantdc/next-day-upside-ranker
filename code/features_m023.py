#!/usr/bin/env python3
"""M-023 feature construction for blocks S and A as importable functions (the 53 X6 inputs).

Refactored from code/build_dataset_m023.py, which is NOT changed and stays the training-data builder. Every formula below
is a line-for-line copy of the builder's S and A sections (definitions: results/feature_dictionary.json); only the
packaging differs: the functions take a date x symbol panel ending at day t and return the day-t row per symbol.
Equivalence with data/dataset_m023.parquet is proven by code/check_features_m023.py
(results/shadow/feature_equivalence.json).

  panel = make_panel(long_df, sector_map, hist_base)      # long bars -> calendar (stray dates dropped), wide matrices
  rows  = compute_sa(panel)                               # DataFrame: one row per symbol with a valid day-t bar

Window: >= 253 sessions are needed (r_252d / r_12_1 read close[t-252]; ATR's Wilder ewm forgets its start after
~300 sessions, (13/14)^300 ~ 2e-10); score_shadow.py passes 320 sessions + the day-t bar.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_PRIOR = 120                     # >= 120 prior sessions (hist_days >= 121 incl. day t), as the builder
S_FEATS = ["r_1d", "r_2d", "r_3d", "r_5d", "r_10d", "r_21d", "gap_1d", "oc_1d", "clv_1d", "clv_mean_5", "range_pct_1d",
           "range_pct_5", "vol_z_1d", "vol_z_5", "dv_ratio_5_60", "dist_20dh", "dist_20dl", "dist_52wh", "dd_63", "streak",
           "n_down_5", "r_1d_vs_sec", "r_5d_vs_sec", "r_1d_vs_mkt", "r_5d_vs_mkt", "overnight_21", "intraday_21",
           "rng52w_pos"]
A_FEATS = ["r_63d", "r_126d", "r_252d", "r_12_1", "px_sma20", "px_sma50", "px_sma200", "sma50_slope", "atr_pct14",
           "rvol_21", "rvol_63", "park_vol_21", "beta_63", "idio_vol_63", "skew_63", "amihud_21", "log_dv20", "log_price",
           "days_since_52wh", "max_ret_21", "min_ret_21", "up_share_21", "updown_vol_20", "obv_slope_20", "hist_days"]
SA_FEATS = S_FEATS + A_FEATS
FLAG_COLS = ["present", "hist", "dv20", "close", "t2", "t10"]


@dataclass
class Panel:
    cal: np.ndarray          # (nd,) datetime64[ns] session calendar, ascending (stray dates dropped)
    syms: np.ndarray         # (ns,) symbol names (str)
    O: np.ndarray            # (nd, ns) float64; bad bars (missing / non-positive OHLC) are NaN in all five matrices
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    hist_base: np.ndarray    # (ns,) bars of history BEFORE cal[0] (the builder's pre-load count)
    sector: np.ndarray       # (ns,) sector name per symbol ("Unknown" when not in universe.csv)


# ------------------------------------------------------------------------------------------------ panel helpers
def stray_keep(counts):
    """Builder rule: drop session dates with < 50% of the centred 21-date rolling median of names."""
    med = pd.Series(counts).rolling(21, center=True, min_periods=5).median().to_numpy()
    return counts >= 0.5 * med


def make_panel(df, sector_map=None, hist_base=None, drop_stray=True):
    """df: long bars [symbol, date, open, high, low, close, volume] (one universe, ETFs already removed).
    hist_base: {symbol: bars before the first loaded date} (default 0). Returns a Panel exactly as the builder lays out
    its matrices: duplicates keep the last row, stray dates are dropped, bad bars become NaN."""
    df = df[["symbol", "date", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(["symbol", "date"], keep="last")
    syms, sj = np.unique(df.symbol.to_numpy().astype(str), return_inverse=True)
    dates = df.date.to_numpy().astype("datetime64[ns]")
    ud, dcode, cnt = np.unique(dates, return_inverse=True, return_counts=True)
    keepd = stray_keep(cnt) if drop_stray else np.ones(len(ud), bool)
    cal = ud[keepd]
    remap = np.cumsum(keepd) - 1
    rk = keepd[dcode]
    DC, SC = remap[dcode][rk], sj[rk]
    nd, ns = len(cal), len(syms)

    def wide(col):
        a = np.full((nd, ns), np.nan)
        a[DC, SC] = df[col].to_numpy(np.float64)[rk]
        return a
    O, H, L, C, V = (wide(c) for c in ("open", "high", "low", "close", "volume"))
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (O > 0) & (H > 0) & (L > 0) & (C > 0)
    for a in (O, H, L, C, V):
        a[~ok] = np.nan
    hb = np.zeros(ns)
    if hist_base:
        hb = np.array([float(hist_base.get(s, 0)) for s in syms])
    sm = sector_map or {}
    sec = np.array([sm.get(s, "Unknown") for s in syms])
    return Panel(cal, syms, O, H, L, C, V, hb, sec)


def slice_panel(p, r0, r1):
    """Rows r0..r1-1 of a panel. hist_base becomes the builder's count before row r0 (pre-load bars + valid bars on
    calendar rows < r0), so hist_days of the slice equals the full panel's exactly."""
    hb = p.hist_base + np.isfinite(p.C[:r0]).sum(0)
    return Panel(p.cal[r0:r1], p.syms, p.O[r0:r1], p.H[r0:r1], p.L[r0:r1], p.C[r0:r1], p.V[r0:r1], hb, p.sector)


# ------------------------------------------------------------------------------------------------ builder primitives
def sh(a, k):
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def roll(a, w, fn, mp):
    return getattr(pd.DataFrame(a, copy=False).rolling(w, min_periods=mp), fn)().to_numpy()


def _f32(x):
    """The builder stores every feature as float32 (put/putv); the X6 ranks were taken on those values."""
    return np.asarray(x, np.float32)


# ------------------------------------------------------------------------------------------------ S + A features
def compute_sa(p, rows=None, t2_override=None, t10_override=None):
    """S + A features of the panel's rows `rows` (default: the last row = day t), one output row per (row, symbol)
    with a valid bar. Output columns: date, symbol, sector, FLAG_COLS, SA_FEATS (float32 values, as in the dataset).

    t2_override / t10_override: optional boolean (ns,) masks replacing the builder's T2W / T10W on the LAST panel row
    (production: decision-time universe with dv20 from completed sessions); earlier rows always use the builder rule,
    so the t2 equal-weight index history behind beta_63 / idio_vol_63 is the training one."""
    O, H, L, C, V = p.O, p.H, p.L, p.C, p.V
    nd, ns = C.shape
    rows = np.array([nd - 1] if rows is None else rows, dtype=np.int64)
    old = np.seterr(divide="ignore", invalid="ignore")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    try:
        present = np.isfinite(C)
        HIST = np.where(present, np.cumsum(present, axis=0) + p.hist_base[None, :], np.nan)
        Cp = sh(C, 1)
        R1 = C / Cp - 1
        DV = C * V
        DV20 = roll(DV, 20, "median", 15)
        T2W = (DV20 >= 2e6) & (C >= 1.0) & (HIST >= MIN_PRIOR + 1)
        T10W = (DV20 >= 10e6) & (C >= 5.0) & (HIST >= MIN_PRIOR + 1)
        if t2_override is not None:
            T2W[-1] = np.asarray(t2_override, bool) & present[-1]
        if t10_override is not None:
            T10W[-1] = np.asarray(t10_override, bool) & present[-1]

        def t2_mean(M, clip=None, cond=None):
            x = np.clip(M, -clip, clip) if clip else M
            m = T2W & np.isfinite(x) if cond is None else T2W & cond
            return np.where(m, x, 0.0).sum(1) / np.where(m.sum(1) > 0, m.sum(1), np.nan)

        EW1 = t2_mean(R1, 0.5)
        R5 = C / sh(C, 5) - 1
        F = {}                                   # name -> (len(rows), ns) row slice (full matrices are not kept)

        def put(name, M):                     # full (nd, ns) matrix -> requested rows
            F[name] = M[rows]

        def putr(name, Mr):                   # already (len(rows), ns)
            F[name] = Mr
        # ---------------------------------------------------------------- S block
        for n in (1, 2, 3, 5, 10, 21):
            put(f"r_{n}d", R1 if n == 1 else (R5 if n == 5 else C / sh(C, n) - 1))
        GAP = O / Cp - 1
        OC = C / O - 1
        put("gap_1d", GAP)
        put("oc_1d", OC)
        RNG = H - L
        CLV = np.where(RNG > 0, (C - L) / RNG, np.where(np.isfinite(RNG), 0.5, np.nan))
        put("clv_1d", CLV)
        put("clv_mean_5", roll(CLV, 5, "mean", 4))
        RP = RNG / C
        put("range_pct_1d", RP)
        put("range_pct_5", roll(RP, 5, "mean", 4))
        scale = np.nanmean(V, axis=0)
        VS = V / np.where(scale > 0, scale, 1.0)[None, :]
        M20 = sh(roll(VS, 20, "mean", 20), 1)
        S20 = sh(roll(VS, 20, "std", 20), 1)
        VZ = (VS - M20) / S20
        VZ[~np.isfinite(VZ)] = np.nan
        put("vol_z_1d", VZ)
        put("vol_z_5", roll(VZ, 5, "mean", 4))
        del VS, M20, S20, VZ, scale
        put("dv_ratio_5_60", roll(DV, 5, "mean", 4) / roll(DV, 60, "mean", 40))
        put("dist_20dh", C / roll(H, 20, "max", 15) - 1)
        put("dist_20dl", C / roll(L, 20, "min", 15) - 1)
        H52 = roll(H, 252, "max", 126)
        L52 = roll(L, 252, "min", 126)
        put("dist_52wh", C / H52 - 1)
        put("dd_63", C / roll(C, 63, "max", 40) - 1)
        STK = np.full((nd, ns), np.nan)
        cur = np.zeros(ns)
        for i in range(nd):
            r = R1[i]
            cur = np.where(r > 0, np.where(cur > 0, cur + 1, 1), np.where(r < 0, np.where(cur < 0, cur - 1, -1), 0))
            STK[i] = np.where(np.isfinite(r), cur, np.nan)
        put("streak", STK)
        DN = np.where(np.isfinite(R1), (R1 < 0).astype(np.float64), np.nan)
        put("n_down_5", roll(DN, 5, "sum", 4))
        usec, seccode = np.unique(p.sector, return_inverse=True)

        def sector_median_rows(M):            # builder's sector_median, evaluated on the requested rows only
            Mm = np.where(T2W[rows], M[rows], np.nan)
            out = np.full((len(rows), len(usec)), np.nan)
            allmed = np.nanmedian(Mm, axis=1)
            for k, nm in enumerate(usec):
                out[:, k] = allmed if nm == "Unknown" else np.nanmedian(Mm[:, seccode == k], axis=1)
            return out
        SM1, SM5 = sector_median_rows(R1), sector_median_rows(R5)
        MK5 = t2_mean(R5, 1.0)
        # the builder subtracts from the float32-stored r_1d / r_5d (putv on OUTC["r_1d"]): reproduce that rounding
        putr("r_1d_vs_sec", _f32(R1[rows]).astype(np.float64) - SM1[:, seccode])
        putr("r_5d_vs_sec", _f32(R5[rows]).astype(np.float64) - SM5[:, seccode])
        putr("r_1d_vs_mkt", _f32(R1[rows]).astype(np.float64) - EW1[rows][:, None])
        putr("r_5d_vs_mkt", _f32(R5[rows]).astype(np.float64) - MK5[rows][:, None])
        put("overnight_21", roll(GAP, 21, "mean", 15))
        put("intraday_21", roll(OC, 21, "mean", 15))
        put("rng52w_pos", (C - L52) / (H52 - L52))
        del L52, GAP, OC, RNG, CLV, RP, STK, DN, SM1, SM5, MK5
        # ---------------------------------------------------------------- A block (M-022 A definitions)
        for n in (63, 126, 252):
            put(f"r_{n}d", C / sh(C, n) - 1)
        put("r_12_1", sh(C, 21) / sh(C, 252) - 1)
        SMA20, SMA50, SMA200 = roll(C, 20, "mean", 15), roll(C, 50, "mean", 40), roll(C, 200, "mean", 150)
        put("px_sma20", C / SMA20 - 1)
        put("px_sma50", C / SMA50 - 1)
        put("px_sma200", C / SMA200 - 1)
        put("sma50_slope", SMA50 / sh(SMA50, 10) - 1)
        del SMA20, SMA50, SMA200
        TR = np.fmax(H - L, np.fmax(np.abs(H - Cp), np.abs(L - Cp)))
        ATR = pd.DataFrame(TR, copy=False).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        put("atr_pct14", ATR / C)
        del TR, ATR
        LR = np.log(C / Cp)
        put("rvol_21", roll(LR, 21, "std", 14) * np.sqrt(252))
        put("rvol_63", roll(LR, 63, "std", 44) * np.sqrt(252))
        PK = np.log(H / L) ** 2
        put("park_vol_21", np.sqrt(roll(PK, 21, "mean", 15) / (4 * np.log(2))) * np.sqrt(252))
        del LR, PK
        EWW = np.where(np.isfinite(R1), EW1[:, None], np.nan)
        mR, mE = roll(R1, 63, "mean", 40), roll(EWW, 63, "mean", 40)
        cov = roll(R1 * EWW, 63, "mean", 40) - mR * mE
        var = roll(EWW * EWW, 63, "mean", 40) - mE * mE
        BETA = cov / var
        put("beta_63", BETA)
        RES = R1 - BETA * EWW
        put("idio_vol_63", roll(RES, 63, "std", 40) * np.sqrt(252))
        del EWW, mR, mE, cov, var, BETA, RES
        put("skew_63", roll(R1, 63, "skew", 40))
        put("amihud_21", roll(np.abs(R1) / np.where(DV > 0, DV, np.nan), 21, "mean", 15) * 1e6)
        put("log_dv20", np.log(np.clip(DV20, 1, None)))
        put("log_price", np.log(C))

        def ds52_rows():                       # builder: argmax over the reversed trailing-252 window of high
            Ht = np.where(np.isfinite(H), H, -np.inf)
            out = np.empty((len(rows), ns), np.float32)
            for k, i in enumerate(rows):
                w = Ht[max(0, i - 251):i + 1][::-1]
                if w.shape[0] < 252:
                    w = np.vstack([w, np.full((252 - w.shape[0], ns), -np.inf)])
                out[k] = np.argmax(w, axis=0)
            out[~np.isfinite(H52[rows])] = np.nan
            return out
        putr("days_since_52wh", ds52_rows())
        put("max_ret_21", roll(R1, 21, "max", 15))
        put("min_ret_21", roll(R1, 21, "min", 15))
        UPm = np.where(np.isfinite(R1), (R1 > 0).astype(np.float64), np.nan)
        put("up_share_21", roll(UPm, 21, "mean", 15))
        del UPm
        Vz = np.nan_to_num(V)
        upv = np.where(R1 > 0, Vz, 0.0)
        dnv = np.where(R1 < 0, Vz, 0.0)
        dsum = roll(dnv, 20, "sum", 15)
        put("updown_vol_20", roll(upv, 20, "sum", 15) / np.where(dsum > 0, dsum, np.nan))
        vsum = roll(Vz, 20, "sum", 15)
        put("obv_slope_20", roll(np.sign(np.nan_to_num(R1)) * Vz, 20, "sum", 15) / np.where(vsum > 0, vsum, np.nan))
        put("hist_days", HIST)

        # ---------------------------------------------------------------- extract (row, symbol) pairs with a bar
        ri, sj = np.nonzero(present[rows])
        out = {"date": p.cal[rows][ri], "symbol": p.syms[sj], "sector": p.sector[sj],
               "present": np.ones(len(ri), bool), "hist": HIST[rows][ri, sj], "dv20": _f32(DV20[rows][ri, sj]),
               "close": _f32(C[rows][ri, sj]), "t2": T2W[rows][ri, sj], "t10": T10W[rows][ri, sj]}
        for name in SA_FEATS:
            out[name] = _f32(F[name][ri, sj])
        return pd.DataFrame(out)
    finally:
        np.seterr(**old)


def rank_within_date(df, feats=SA_FEATS, pop_col="t2"):
    """X6 input transform: within-date percentile ranks over the t2 population (pandas rank average, pct; NaN stays
    NaN) of the float32 feature values. Returns a float32 matrix aligned to df rows; non-population rows get NaN."""
    X = np.full((len(df), len(feats)), np.nan, np.float32)
    pop = df[pop_col].to_numpy(bool)
    di = pd.factorize(df["date"])[0][pop]
    for j, c in enumerate(feats):
        v = df[c].to_numpy(np.float32)[pop]
        X[pop, j] = pd.Series(v).groupby(di, sort=False).rank(method="average", pct=True).to_numpy(np.float32)
    return X
