#!/usr/bin/env python3
"""M-023 next-day upside ranker: dataset builder (blocks S, A, R, E + next-session labels).

Wide-matrix style (date x symbol float matrices, no per-symbol Python loops), as in
swing-excess-ranker/code/build_dataset_m022.py; every feature uses bars <= t; events use EDGAR acceptance
timestamps converted to America/New_York with a 15:40 ET decision time on day t.

Input : growth-model/data/ohlcv_repaired.parquet (3,351 US names incl. recovered delistings; padded rows dropped)
        growth-model/data/edgar_8k_events.parquet (8-K acceptance timestamps + items)
        sp500-dashboard/data/universe.csv (ETF exclusion, sector), sp500-dashboard/data/macro_history.parquet (CBOE:VIX)
Output: data/dataset_m023.parquet (row groups never straddle a calendar year), results/feature_dictionary.json,
        results/dataset_meta.json, marker state/DATASET_DONE (only when every check passes).
Usage : python3 code/build_dataset_m023.py [--smoke]     (--smoke = rows 2023-2024 only, *_smoke outputs, no marker)
"""
import argparse, gc, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TV = os.path.dirname(ROOT)
PANEL = os.path.join(TV, "growth-model", "data", "ohlcv_repaired.parquet")
EVENTS = os.path.join(TV, "growth-model", "data", "edgar_8k_events.parquet")
UNIV = os.path.join(TV, "sp500-dashboard", "data", "universe.csv")
VIXF = os.path.join(TV, "sp500-dashboard", "data", "macro_history.parquet")
PROBE_JSON = os.path.join(ROOT, "probe", "probe_results.json")

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
LOAD_START = "2022-01-01" if SMOKE else "2015-01-01"
ROW_START = "2023-01-03" if SMOKE else "2016-01-04"
ROW_END = "2024-12-31" if SMOKE else "2099-12-31"
SUF = "_smoke" if SMOKE else ""
OUT = os.path.join(ROOT, "data", f"dataset_m023{SUF}.parquet")
META = os.path.join(ROOT, "results", f"dataset_meta{SUF}.json")
DICTF = os.path.join(ROOT, "results", f"feature_dictionary{SUF}.json")
DECISION_SEC = 15 * 3600 + 40 * 60          # 15:40:00 ET decision time on day t
MIN_PRIOR = 120                              # >= 120 prior sessions (hist_days >= 121 incl. day t)

t0 = time.time()
def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

def rss_gb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes
    except Exception:
        return float("nan")

# ------------------------------------------------------------------------------------------------ universe
uni = pd.read_csv(UNIV)
us = uni[uni.region == "US"]
etf = set(us[(us.sector == "ETF") | us.lists.fillna("").str.contains("ETF", case=False)].symbol)
sector_map = dict(zip(us.symbol, us.sector.fillna("Unknown")))

# ------------------------------------------------------------------------------------------------ bars
con = duckdb.connect()
con.execute("SET threads TO 4")
src = f"read_parquet('{PANEL}')"
excl = sorted(etf)
con.execute("CREATE TEMP TABLE excl(symbol VARCHAR)")
if excl:
    con.executemany("INSERT INTO excl VALUES (?)", [(s,) for s in excl])
base_where = f"padded = 0 AND symbol NOT IN (SELECT symbol FROM excl) AND left(symbol, 1) <> '^'"
syms = np.array([r[0] for r in con.execute(
    f"SELECT DISTINCT symbol FROM {src} WHERE {base_where} AND date >= TIMESTAMP '{LOAD_START}' ORDER BY 1").fetchall()])
ns = len(syms)
n_excl_panel = int(con.execute(f"SELECT count(DISTINCT symbol) FROM {src} WHERE padded = 0 AND date >= TIMESTAMP '{LOAD_START}'").fetchone()[0]) - ns
df = con.execute(
    f"SELECT (dense_rank() OVER (ORDER BY symbol) - 1)::INTEGER AS sj, date, open, high, low, close, volume "
    f"FROM {src} WHERE {base_where} AND date >= TIMESTAMP '{LOAD_START}'").df()
pre = con.execute(f"SELECT symbol, count(*) AS n FROM {src} WHERE {base_where} AND date < TIMESTAMP '{LOAD_START}' "
                  f"GROUP BY 1").df()
last_bar = con.execute(f"SELECT symbol, max(date) AS d1 FROM {src} WHERE {base_where} GROUP BY 1").df()
panel_max = pd.Timestamp(con.execute(f"SELECT max(date) FROM {src} WHERE {base_where}").fetchone()[0])
n_padded = int(con.execute(f"SELECT count(*) FROM {src} WHERE padded <> 0 AND date >= TIMESTAMP '{LOAD_START}'").fetchone()[0])
con.close()
n_dup = int(df.duplicated(["sj", "date"]).sum())
if n_dup:
    df = df.drop_duplicates(["sj", "date"], keep="last")
log(f"bars {len(df):,} rows, {ns} symbols, {df.date.min().date()}..{df.date.max().date()} (dups dropped {n_dup}, "
    f"padded rows excluded {n_padded:,}, ETF/^ symbols excluded from the panel {n_excl_panel})")

# session calendar: drop stray dates with far fewer names than usual (as M-022)
ud, dcode, cnt = np.unique(df.date.to_numpy(), return_inverse=True, return_counts=True)
med = pd.Series(cnt).rolling(21, center=True, min_periods=5).median().to_numpy()
keepd = cnt >= 0.5 * med
n_stray = int((~keepd).sum())
cal = ud[keepd]
remap = np.cumsum(keepd) - 1
rk = keepd[dcode]
DCODE = remap[dcode][rk]
SCODE = df.sj.to_numpy()[rk]
nd = len(cal)
daynum = cal.astype("datetime64[D]").astype(np.int64)
log(f"calendar {nd} sessions ({str(cal[0])[:10]}..{str(cal[-1])[:10]}), stray dates dropped {n_stray}")

def wide_from(col):
    a = np.full((nd, ns), np.nan)
    a[DCODE, SCODE] = df[col].to_numpy(np.float64)[rk]
    return a

O, H, L, C, V = (wide_from(c) for c in ("open", "high", "low", "close", "volume"))
del df, dcode, rk
gc.collect()
present0 = np.isfinite(C)
with np.errstate(invalid="ignore"):
    ok = np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (O > 0) & (H > 0) & (L > 0) & (C > 0)
    incons = ok & ((H < np.maximum(O, C) * (1 - 1e-3)) | (L > np.minimum(O, C) * (1 + 1e-3)))
n_badbar = int((present0 & ~ok).sum())
for a in (O, H, L, C, V):
    a[~ok] = np.nan
present = ok
log(f"bad bars (missing/zero OHLC) set to missing: {n_badbar:,}; high/low inconsistent > 0.1%: {int(incons.sum()):,}")

pre_n = np.zeros(ns)
pmap = dict(zip(pre.symbol, pre.n))
for j, s in enumerate(syms):
    pre_n[j] = pmap.get(s, 0)
HIST = np.where(present, np.cumsum(present, axis=0) + pre_n[None, :], np.nan)

# ------------------------------------------------------------------------------------------------ rows
r0 = np.searchsorted(cal, np.datetime64(ROW_START))
r1 = np.searchsorted(cal, np.datetime64(ROW_END), side="right")
rowmask = np.zeros((nd, ns), bool)
rowmask[r0:r1] = present[r0:r1] & (HIST[r0:r1] >= MIN_PRIOR + 1)
DI, SJ = np.nonzero(rowmask)                      # row-major: sorted by date, then symbol
DI = DI.astype(np.int32)
SJ = SJ.astype(np.int32)
NR = len(DI)
del rowmask
log(f"rows (>= {MIN_PRIOR} prior sessions, {ROW_START}..): {NR:,}")

OUTC = {}                     # column name -> 1-D float32 array aligned to (DI, SJ)
DICT = {}

def put(name, M, block, definition, sign, lag="0 (bar close t)"):
    OUTC[name] = M[DI, SJ].astype(np.float32) if M.ndim == 2 else M[DI].astype(np.float32)
    DICT[name] = {"block": block, "definition": definition, "availability_lag": lag, "expected_sign": sign}

def putv(name, v, block, definition, sign, lag="0 (bar close t)"):
    OUTC[name] = np.asarray(v, np.float32)
    DICT[name] = {"block": block, "definition": definition, "availability_lag": lag, "expected_sign": sign}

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

np.seterr(divide="ignore", invalid="ignore")

# ------------------------------------------------------------------------------------------------ base series
Cp = sh(C, 1)
R1 = C / Cp - 1
DV = C * V
DV20 = roll(DV, 20, "median", 15)
T2W = (DV20 >= 2e6) & (C >= 1.0) & (HIST >= MIN_PRIOR + 1)
T10W = (DV20 >= 10e6) & (C >= 5.0) & (HIST >= MIN_PRIOR + 1)
log("base series done")

# date-level t2 aggregates (regime block + market-relative features); returns winsorised so one bad bar cannot move them
def t2_mean(M, clip=None, cond=None):
    x = np.clip(M, -clip, clip) if clip else M
    m = T2W & np.isfinite(x) if cond is None else T2W & cond
    return np.where(m, x, 0.0).sum(1) / np.where(m.sum(1) > 0, m.sum(1), np.nan)

EW1 = t2_mean(R1, 0.5)                                     # t2 equal-weight daily return
EWI = np.cumprod(1 + np.nan_to_num(EW1))
R5 = C / sh(C, 5) - 1

# ------------------------------------------------------------------------------------------------ S block
for n in (1, 2, 3, 5, 10, 21):
    M = R1 if n == 1 else (R5 if n == 5 else C / sh(C, n) - 1)
    sign = {1: "- (reversal; probe IC -r_1d vs r_co +0.009)", 2: "- (probe -r_2d vs r_co +0.008)",
            5: "- (probe -r_5d vs r_co +0.009)", 21: "- weak (probe -r_21d vs r_co +0.004)"}.get(n, "- (reversal)")
    put(f"r_{n}d", M, "S", f"close/close[-{n}] - 1", sign)
GAP = O / Cp - 1
OC = C / O - 1
put("gap_1d", GAP, "S", "open t / close t-1 - 1 (overnight leg into t; = co_1d, one name kept)", "? (probe vs r_co +0.003 n.s.)")
put("oc_1d", OC, "S", "close t / open t - 1 (intraday leg of t)", "?")
RNG = H - L
CLV = np.where(RNG > 0, (C - L) / RNG, np.where(np.isfinite(RNG), 0.5, np.nan))
put("clv_1d", CLV, "S", "(close-low)/(high-low) on bar t, 0.5 if high==low", "- (probe IC vs r_co -0.028, t -11.9)")
put("clv_mean_5", roll(CLV, 5, "mean", 4), "S", "mean clv_1d over 5 sessions", "-")
RP = RNG / C
put("range_pct_1d", RP, "S", "(high-low)/close on bar t", "+ weak (probe vs r_co +0.008)")
put("range_pct_5", roll(RP, 5, "mean", 4), "S", "mean range_pct_1d over 5 sessions", "?")
scale = np.nanmean(V, axis=0)
VS = V / np.where(scale > 0, scale, 1.0)[None, :]          # constant per-symbol scale: z-score unchanged, numerics stable
M20 = sh(roll(VS, 20, "mean", 20), 1)
S20 = sh(roll(VS, 20, "std", 20), 1)
VZ = (VS - M20) / S20
VZ[~np.isfinite(VZ)] = np.nan
del M20, S20
put("vol_z_1d", VZ, "S", "(volume t - mean of the PRIOR 20 sessions)/std of the prior 20 (probe definition)",
    "+ (probe vs r_co +0.009, t 7.4)")
put("vol_z_5", roll(VZ, 5, "mean", 4), "S", "mean vol_z_1d over 5 sessions", "?")
put("dv_ratio_5_60", roll(DV, 5, "mean", 4) / roll(DV, 60, "mean", 40), "S", "5-day / 60-day mean dollar volume", "?")
put("dist_20dh", C / roll(H, 20, "max", 15) - 1, "S", "close / max(high, 20 sessions) - 1", "- (probe vs r_co -0.017)")
put("dist_20dl", C / roll(L, 20, "min", 15) - 1, "S", "close / min(low, 20 sessions) - 1", "?")
H52 = roll(H, 252, "max", 126)
L52 = roll(L, 252, "min", 126)
put("dist_52wh", C / H52 - 1, "S", "close / max(high, 252 sessions, >=126 bars) - 1", "?")
put("dd_63", C / roll(C, 63, "max", 40) - 1, "S", "close / max(close, 63 sessions) - 1", "? (probe vs r_co -0.004 n.s.)")
STK = np.full((nd, ns), np.nan)
cur = np.zeros(ns)
for i in range(nd):
    r = R1[i]
    cur = np.where(r > 0, np.where(cur > 0, cur + 1, 1), np.where(r < 0, np.where(cur < 0, cur - 1, -1), 0))
    STK[i] = np.where(np.isfinite(r), cur, np.nan)
put("streak", STK, "S", "signed count of consecutive up (+) / down (-) closes; a flat or missing day resets", "- (reversal)")
del STK
DN = np.where(np.isfinite(R1), (R1 < 0).astype(np.float64), np.nan)
put("n_down_5", roll(DN, 5, "sum", 4), "S", "number of down closes in the last 5 sessions", "+ (reversal)")
del DN
# market- and sector-relative (t2 universe of the date; unknown sector -> market median, so sector cannot flag delistings)
sec_names = np.array([sector_map.get(s, "Unknown") for s in syms])
usec, seccode = np.unique(sec_names, return_inverse=True)
def sector_median(M):
    out = np.full((nd, len(usec)), np.nan)
    Mm = np.where(T2W, M, np.nan)
    allmed = np.nanmedian(Mm, axis=1)
    for k, nm in enumerate(usec):
        out[:, k] = allmed if nm == "Unknown" else np.nanmedian(Mm[:, seccode == k], axis=1)
    return out
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
SM1 = sector_median(R1)
SM5 = sector_median(R5)
putv("r_1d_vs_sec", OUTC["r_1d"] - SM1[DI, seccode[SJ]], "S", "r_1d minus the t2 median r_1d of the name's sector that day "
     "(sector from universe.csv; names not in it use the t2 market median)", "-")
putv("r_5d_vs_sec", OUTC["r_5d"] - SM5[DI, seccode[SJ]], "S", "r_5d minus the t2 sector median r_5d that day", "-")
MK5 = t2_mean(R5, 1.0)
putv("r_1d_vs_mkt", OUTC["r_1d"] - EW1[DI], "S", "r_1d minus the t2 equal-weight mean r_1d (winsorised +-50%)", "-")
putv("r_5d_vs_mkt", OUTC["r_5d"] - MK5[DI], "S", "r_5d minus the t2 equal-weight mean r_5d (winsorised +-100%)", "-")
put("overnight_21", roll(GAP, 21, "mean", 15), "S", "mean overnight return (open/prev close - 1) over 21 sessions",
    "+ (overnight persistence, Lou-Polk-Skouras)")
put("intraday_21", roll(OC, 21, "mean", 15), "S", "mean intraday return (close/open - 1) over 21 sessions", "?")
put("rng52w_pos", (C - L52) / (H52 - L52), "S", "position of the close inside the 252-session high-low range (0..1)", "?")
log(f"S block done ({len(OUTC)} cols, peak rss {rss_gb():.1f} GB)")

# ------------------------------------------------------------------------------------------------ A block (M-022 A definitions)
for n in (63, 126, 252):
    put(f"r_{n}d", C / sh(C, n) - 1, "A", f"close/close[-{n}] - 1", "+ (momentum)")
put("r_12_1", sh(C, 21) / sh(C, 252) - 1, "A", "close[-21]/close[-252] - 1 (12-1 momentum)", "+ (probe vs r_co +0.036, t 9.0)")
SMA20, SMA50, SMA200 = roll(C, 20, "mean", 15), roll(C, 50, "mean", 40), roll(C, 200, "mean", 150)
put("px_sma20", C / SMA20 - 1, "A", "close vs 20-day SMA", "?")
put("px_sma50", C / SMA50 - 1, "A", "close vs 50-day SMA", "?")
put("px_sma200", C / SMA200 - 1, "A", "close vs 200-day SMA", "?")
put("sma50_slope", SMA50 / sh(SMA50, 10) - 1, "A", "10-session slope of SMA50", "?")
del SMA20
TR = np.fmax(H - L, np.fmax(np.abs(H - Cp), np.abs(L - Cp)))      # Wilder ATR as the probe (fmax: first bar = H-L)
ATR = pd.DataFrame(TR, copy=False).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
put("atr_pct14", ATR / C, "A", "ATR(14, Wilder ewm alpha 1/14) / close (probe definition)",
    "+ vs r_co (probe +0.013), - vs r_cc; +0.204 vs the 3% hit flag (volatility selection)")
del TR, ATR
LR = np.log(C / Cp)
put("rvol_21", roll(LR, 21, "std", 14) * np.sqrt(252), "A", "annualised std of log returns, 21 sessions", "+ vs r_co (probe +0.010)")
put("rvol_63", roll(LR, 63, "std", 44) * np.sqrt(252), "A", "annualised std of log returns, 63 sessions", "?")
PK = np.log(H / L) ** 2
put("park_vol_21", np.sqrt(roll(PK, 21, "mean", 15) / (4 * np.log(2))) * np.sqrt(252), "A",
    "Parkinson high-low vol, 21 sessions, annualised", "?")
del PK, LR
EWW = np.where(np.isfinite(R1), EW1[:, None], np.nan)              # EW return aligned to the name's valid days
mR, mE = roll(R1, 63, "mean", 40), roll(EWW, 63, "mean", 40)
cov = roll(R1 * EWW, 63, "mean", 40) - mR * mE
var = roll(EWW * EWW, 63, "mean", 40) - mE * mE
BETA = cov / var
put("beta_63", BETA, "A", "beta vs the t2 equal-weight index, 63 sessions", "?")
del cov, var, mR, mE
RES = R1 - BETA * EWW
put("idio_vol_63", roll(RES, 63, "std", 40) * np.sqrt(252), "A", "annualised std of residuals to the EW index, 63 sessions", "?")
del RES, EWW, BETA
put("skew_63", roll(R1, 63, "skew", 40), "A", "skew of daily returns, 63 sessions", "- (lottery)")
put("amihud_21", roll(np.abs(R1) / np.where(DV > 0, DV, np.nan), 21, "mean", 15) * 1e6, "A",
    "Amihud illiquidity mean(|r|/$vol) x1e6, 21 sessions", "?")
put("log_dv20", np.log(np.clip(DV20, 1, None)), "A", "log of the 20-session median dollar volume", "+ weak (probe vs r_co +0.006)")
put("log_price", np.log(C), "A", "log close (split/dividend-adjusted)", "?")
# days since the 52-week high: exact position of the most recent bar holding the trailing-252 maximum
Ht = np.where(np.isfinite(H), H, -np.inf).T.copy()                 # (ns, nd) contiguous along time
pad = np.full((ns, 251), -np.inf)
win = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, Ht], axis=1), 252, axis=1)   # (ns, nd, 252)
DS52 = np.empty((ns, nd), np.float32)
for a0 in range(0, ns, 256):
    DS52[a0:a0 + 256] = np.argmax(win[a0:a0 + 256, :, ::-1], axis=2)
DS52 = DS52.T
DS52[~np.isfinite(H52)] = np.nan
put("days_since_52wh", DS52, "A", "sessions since the bar that holds the trailing-252 high (0 = today; NaN < 126 bars)", "?")
del Ht, pad, win, DS52
put("max_ret_21", roll(R1, 21, "max", 15), "A", "max daily return in 21 sessions", "- (MAX effect)")
put("min_ret_21", roll(R1, 21, "min", 15), "A", "min daily return in 21 sessions", "?")
UPm = np.where(np.isfinite(R1), (R1 > 0).astype(np.float64), np.nan)
put("up_share_21", roll(UPm, 21, "mean", 15), "A", "share of up days, 21 sessions", "?")
del UPm
Vz = np.nan_to_num(V)
upv = np.where(R1 > 0, Vz, 0.0)
dnv = np.where(R1 < 0, Vz, 0.0)
dsum = roll(dnv, 20, "sum", 15)
put("updown_vol_20", roll(upv, 20, "sum", 15) / np.where(dsum > 0, dsum, np.nan), "A", "up-day volume / down-day volume, 20 sessions", "?")
vsum = roll(Vz, 20, "sum", 15)
put("obv_slope_20", roll(np.sign(np.nan_to_num(R1)) * Vz, 20, "sum", 15) / np.where(vsum > 0, vsum, np.nan), "A",
    "OBV change over 20 sessions / 20-session volume", "?")
del upv, dnv, dsum, vsum, Vz
put("hist_days", HIST, "A", "bars of history up to t (full panel, incl. pre-2015)", "?")
log(f"A block done ({len(OUTC)} cols, peak rss {rss_gb():.1f} GB)")

# ------------------------------------------------------------------------------------------------ R block (date level, t2 universe)
breadth_50 = t2_mean((C > SMA50).astype(np.float64), cond=np.isfinite(SMA50))
breadth_200 = t2_mean((C > SMA200).astype(np.float64), cond=np.isfinite(SMA200))
newhigh = t2_mean((C >= 0.99 * H52).astype(np.float64), cond=np.isfinite(H52))
share_up = t2_mean((R1 > 0).astype(np.float64), cond=np.isfinite(R1))
Rc = np.clip(R1, -0.5, 0.5)
m = T2W & np.isfinite(Rc)
nn = m.sum(1)
mu = np.where(m, Rc, 0).sum(1) / np.where(nn > 0, nn, np.nan)
disp = np.sqrt(np.where(m, (Rc - mu[:, None]) ** 2, 0).sum(1) / np.where(nn > 0, nn, np.nan))
del Rc, m, SMA50, SMA200
RLAG = "0 (date level, t2 universe at t)"
put("ew_r_1d", EW1, "R", "t2 equal-weight mean daily return (winsorised +-50%)", "?", RLAG)
put("ew_r_5d", EWI / sh(EWI, 5) - 1, "R", "5-session return of the t2 equal-weight index", "?", RLAG)
put("ew_r_21d", EWI / sh(EWI, 21) - 1, "R", "21-session return of the t2 equal-weight index", "?", RLAG)
put("breadth_50", breadth_50, "R", "share of t2 names above their 50-day SMA", "?", RLAG)
put("breadth_200", breadth_200, "R", "share of t2 names above their 200-day SMA", "?", RLAG)
put("disp_1d", disp, "R", "cross-sectional std of r_1d over t2 (winsorised +-50%)", "?", RLAG)
put("share_up_1d", share_up, "R", "share of t2 names with r_1d > 0", "?", RLAG)
put("newhigh_share", newhigh, "R", "share of t2 names with close >= 99% of the 252-session high", "?", RLAG)
dates_idx = pd.DatetimeIndex(cal)
put("dow", dates_idx.dayofweek.to_numpy().astype(np.float64), "R", "day of week of t (0 = Monday)", "?", RLAG)
put("month", dates_idx.month.to_numpy().astype(np.float64), "R", "calendar month of t", "?", RLAG)
vix_note = None
try:
    mh = pd.read_parquet(VIXF)
    vx = mh[mh.symbol == "CBOE:VIX"].drop_duplicates("date").set_index("date").close.sort_index()
    vx.index = pd.DatetimeIndex(vx.index).normalize()
    vxa = vx.reindex(dates_idx).ffill(limit=3).to_numpy(np.float64)
    put("vix_lag1", np.r_[np.nan, vxa[:-1]], "R", "CBOE VIX close of t-1 (sp500-dashboard macro_history CBOE:VIX; TradingView). "
        "Lagged one session because the VIX close (16:15 ET) falls after the 16:00 close entry; NaN before 2016-06-24",
        "?", "1 session (close t-1)")
    vix_note = (f"CBOE:VIX from macro_history.parquet (first {str(vx.index.min().date())}), used as vix_lag1 = close of t-1 "
                "because the 16:15 ET VIX close is after the 16:00 entry; NaN before")
except Exception as e:                       # noqa: BLE001
    vix_note = f"VIX unavailable: {e}"
log(f"R block done ({vix_note})")

# ------------------------------------------------------------------------------------------------ E block (EDGAR 8-K, 15:40 ET decision time)
ev = pd.read_parquet(EVENTS, columns=["symbol", "form", "accepted", "items"])
ev = ev[(ev.form == "8-K") & ev.symbol.isin(set(syms))].copy()
acc = pd.to_datetime(ev.accepted, utc=True).dt.tz_convert("America/New_York")   # as build_blocks_m022.py line 30
eday = acc.dt.normalize().dt.tz_localize(None).to_numpy().astype("datetime64[D]").astype(np.int64)
tod = (acc.dt.hour * 3600 + acc.dt.minute * 60 + acc.dt.second).to_numpy()
esj = np.searchsorted(syms, ev.symbol.to_numpy()).astype(np.int64)
items = ev["items"].astype(str).to_numpy()
del ev, acc
i0 = np.searchsorted(daynum, eday, side="left")                        # first session >= acceptance day
on_sess = (i0 < nd) & (daynum[np.minimum(i0, nd - 1)] == eday)
late = tod > DECISION_SEC
sidx = np.where(on_sess & late, i0 + 1, i0)                            # session whose 15:40 ET window holds the filing
in_cal = (eday >= daynum[0]) & (sidx < nd)
eff2 = 2 * eday + (late | ~on_sess).astype(np.int64)                   # available at a session T iff eff2 <= 2T
log(f"8-K filings for panel names: {len(eday):,} ({int(in_cal.sum()):,} inside the calendar); symbols "
    f"{len(np.unique(esj))}")

def item_flag(code):
    return np.char.find(items.astype("U"), code) >= 0

N8 = np.zeros((nd, ns), np.float32)
np.add.at(N8, (sidx[in_cal], esj[in_cal]), 1.0)
flags = {}
for code in ("2.02", "1.01", "5.02", "7.01", "8.01"):
    has = item_flag(code)
    Fm = np.zeros((nd, ns), np.float32)
    sel = in_cal & has
    Fm[sidx[sel], esj[sel]] = 1.0
    flags[code] = (Fm, has)
cs = np.cumsum(N8, axis=0, dtype=np.float64)
N85 = cs - sh(cs, 5)
N85[:5] = cs[:5]
cs2 = np.cumsum(flags["2.02"][0], axis=0, dtype=np.float64)
F2025 = cs2 - sh(cs2, 5)
F2025[:5] = cs2[:5]
F2025 = (F2025 > 0).astype(np.float32)
del cs, cs2
# point-in-time coverage: the name has at least one 8-K available at t (any year)
first_eff2 = np.full(ns, np.iinfo(np.int64).max)
np.minimum.at(first_eff2, esj, eff2)
T = daynum[DI]
cov_row = first_eff2[SJ] <= 2 * T
# 2.02 lookups on sorted (symbol, eff2) keys: last available 2.02, anniversary of the 2.02 four quarters back
is202 = flags["2.02"][1]
K = 1 << 20
key = np.sort(esj[is202] * K + eff2[is202])
q = SJ.astype(np.int64) * K + 2 * T
ix = np.searchsorted(key, q, side="right") - 1
okk = (ix >= 0) & (key[np.maximum(ix, 0)] // K == SJ)
E1 = np.where(okk, (key[np.maximum(ix, 0)] % K) // 2, -10**9)
days_since_202 = np.where(okk, np.minimum(T - E1, 400), np.nan).astype(np.float32)
Lb = np.maximum(T - 364, E1 - 318)                       # a 2.02 filed >= 319 days before the latest one was already followed
q2 = SJ.astype(np.int64) * K + 2 * Lb
ix2 = np.searchsorted(key, q2, side="left")
ix2c = np.minimum(ix2, len(key) - 1)
ok2 = okk & (ix2 < len(key)) & (key[ix2c] // K == SJ) & ((key[ix2c] % K) <= 2 * T)
fstar = (key[ix2c] % K) // 2
exp_days = np.where(ok2, np.minimum(fstar + 364 - T, 120), np.nan).astype(np.float32)
earn_tonight = np.where(np.isfinite(exp_days), (exp_days <= 1).astype(np.float32), 0.0).astype(np.float32)
# last earnings abnormal return: reaction session = the 15:40 window that holds the 2.02 filing; abn = r - t2 EW mean
sel = in_cal & is202 & (sidx >= 1)
rs, rj = sidx[sel], esj[sel]
abn = R1[rs, rj] - EW1[rs]
K2 = 1 << 13
ek = rj * K2 + rs
o = np.argsort(ek, kind="stable")
ek, abn_s, rs_s = ek[o], abn[o], rs[o]
ix3 = np.searchsorted(ek, SJ.astype(np.int64) * K2 + DI, side="right") - 1
ok3 = (ix3 >= 0) & (ek[np.maximum(ix3, 0)] // K2 == SJ)
dse = np.where(ok3, T - daynum[rs_s[np.maximum(ix3, 0)]], np.nan)
ok3 &= dse <= 120
ear_last = np.where(ok3, abn_s[np.maximum(ix3, 0)], np.nan).astype(np.float32)
days_since_ear = np.where(ok3, dse, np.nan).astype(np.float32)
ELAG = "EDGAR acceptance <= 15:40 ET of t (window: after 15:40 ET of t-1)"
def eput(name, vals, definition, sign, lag=ELAG):
    putv(name, np.where(cov_row, vals, np.nan), "E", definition, sign, lag)
putv("earn_covered", cov_row.astype(np.float32), "E", "1 if the name has any 8-K available at t in the EDGAR file "
     "(NOT a model feature: 0% of delisted names are covered, so it would encode survival)", "n/a (excluded)", ELAG)
eput("n_8k_1d", N8[DI, SJ], "number of 8-Ks accepted in (15:40 ET t-1, 15:40 ET t]; NaN if the name is not covered", "?")
eput("n_8k_5d", N85[DI, SJ], "number of 8-Ks in the last 5 session windows", "?")
for code, nm, sg in (("2.02", "f202_1d", "? (earnings: variance up)"), ("1.01", "f101_1d", "?"), ("5.02", "f502_1d", "-"),
                     ("7.01", "f701_1d", "?"), ("8.01", "f801_1d", "?")):
    eput(nm, flags[code][0][DI, SJ], f"1 if an 8-K with item {code} falls in the 1-session window", sg)
eput("f202_5d", F2025[DI, SJ], "1 if an item-2.02 8-K falls in the last 5 session windows", "?")
eput("days_since_202", days_since_202, "calendar days since the latest item-2.02 8-K available at t (cap 400; NaN never)", "?")
eput("exp_days_to_202", exp_days, "anniversary rule: 364 - days since the 2.02 four quarters back (earliest 2.02 within "
     "the last 364 days not already followed by a newer one), capped 120", "?", "derived from 2.02 history (point-in-time)")
eput("earn_tonight", earn_tonight, "1[exp_days_to_202 <= 1] (history: anniversary rule only; the live scorer adds "
     "universe.csv earnings_date == t or t+1)", "? (variance)", "derived (anniversary rule)")
eput("ear_last", ear_last, "abnormal return (r_1d minus t2 EW mean) on the reaction session of the latest 2.02 8-K "
     "(<= 120 days old)", "+ (PEAD)", "close of the reaction session (<= t)")
eput("days_since_ear", days_since_ear, "calendar days since the reaction session of ear_last", "?", "same")
del N8, N85, F2025, flags
log(f"E block done; coverage at rows {cov_row.mean():.3f}")

# ------------------------------------------------------------------------------------------------ labels
Cn, On, On2 = sh(C, -1), sh(O, -1), sh(O, -2)
lab = {"y_co": On / C - 1, "y_cc": Cn / C - 1, "y_oc": Cn / On - 1, "y_oo": On2 / On - 1}
LB = {k: v[DI, SJ].astype(np.float32) for k, v in lab.items()}
del lab, Cn, On, On2
t2 = T2W[DI, SJ]
t10 = T10W[DI, SJ]
dv20_row = DV20[DI, SJ].astype(np.float32)
close_row = C[DI, SJ].astype(np.float32)
with np.errstate(invalid="ignore"):
    bad = (np.abs(LB["y_cc"]) > 1) | (np.abs(LB["y_co"]) > 1) | (np.abs(LB["y_oc"]) > 1)
drop_info = {"rows_dropped_abs_label_gt_100pct": int(bad.sum()), "of_which_t2": int((bad & t2).sum()),
             "of_which_t10": int((bad & t10).sum()),
             "rows_without_next_bar_label_nan": int((~bad & ~np.isfinite(LB["y_co"])).sum())}
keep = ~bad
log(f"labels done; dropping {int(bad.sum())} rows with |label| > 100%")

# full-grid quantities needed later are copied out, then the wide matrices are released
sym_delisted = pd.Series(syms).map(dict(zip(last_bar.symbol, last_bar.d1))).lt(panel_max - pd.Timedelta(days=30)).to_numpy()
del O, H, L, V, DV, Cp, GAP, OC, CLV, RNG, RP, VS, VZ, H52, L52, HIST, T2W, T10W, DV20
gc.collect()

def kf(a):
    return a[keep]
DI, SJ = kf(DI), kf(SJ)
for k in list(OUTC):
    OUTC[k] = kf(OUTC[k])
for k in list(LB):
    LB[k] = kf(LB[k])
t2, t10, dv20_row, close_row, cov_row = kf(t2), kf(t10), kf(dv20_row), kf(close_row), kf(cov_row)
NR = len(DI)
# within-date demeaned labels over t2 rows
for k in ("y_co", "y_cc"):
    y = LB[k]
    m = t2 & np.isfinite(y)
    s = np.bincount(DI, weights=np.where(m, y, 0.0), minlength=nd)
    c = np.bincount(DI, weights=m.astype(np.float64), minlength=nd)
    mu = s / np.where(c > 0, c, np.nan)
    LB[k + "_x"] = (y - mu[DI]).astype(np.float32)
for k, src_ in (("hit3", "y_cc"), ("hit3_co", "y_co")):
    y = LB[src_]
    LB[k] = np.where(np.isfinite(y), (y >= 0.03).astype(np.float32), np.nan).astype(np.float32)
LDEF = {"y_co": "open[t+1]/close[t] - 1 (overnight; PRIMARY leg)", "y_cc": "close[t+1]/close[t] - 1",
        "y_oc": "close[t+1]/open[t+1] - 1", "y_oo": "open[t+2]/open[t+1] - 1 (lagged-entry sensitivity)",
        "y_co_x": "y_co minus its t2 within-date mean (PRIMARY training label)", "y_cc_x": "y_cc minus its t2 within-date mean",
        "hit3": "1[y_cc >= 3%]", "hit3_co": "1[y_co >= 3%]"}
log(f"rows after drops {NR:,}; peak rss {rss_gb():.1f} GB")

# ------------------------------------------------------------------------------------------------ write (row groups per year)
FEATS = list(OUTC)
sym_dict = pa.array(syms.tolist(), pa.string())
sec_dict = pa.array(usec.tolist(), pa.string())
years = pd.DatetimeIndex(cal).year.to_numpy()[DI]
schema = None
writer = None
for y in np.unique(years):
    w = np.flatnonzero(years == y)
    a, b = w[0], w[-1] + 1
    cols = {
        "date": pa.array(cal[DI[a:b]].astype("datetime64[ns]")),
        "symbol": pa.DictionaryArray.from_arrays(pa.array(SJ[a:b], pa.int32()), sym_dict),
        "sector": pa.DictionaryArray.from_arrays(pa.array(seccode[SJ[a:b]].astype(np.int32), pa.int32()), sec_dict),
        "t2": pa.array(t2[a:b].astype(np.int8)), "t10": pa.array(t10[a:b].astype(np.int8)),
        "delisted": pa.array(sym_delisted[SJ[a:b]].astype(np.int8)),
        "dv20": pa.array(dv20_row[a:b]), "close": pa.array(close_row[a:b]),
    }
    for k in FEATS:
        cols[k] = pa.array(OUTC[k][a:b])
    for k in LB:
        cols[k] = pa.array(LB[k][a:b])
    tbl = pa.table(cols)
    if writer is None:
        schema = tbl.schema
        writer = pq.ParquetWriter(OUT + ".tmp", schema, compression="zstd")
    writer.write_table(tbl, row_group_size=262144)
writer.close()
os.replace(OUT + ".tmp", OUT)
log(f"wrote {OUT} ({os.path.getsize(OUT) / 1e9:.2f} GB, {NR:,} rows x {len(schema)} cols)")

# ------------------------------------------------------------------------------------------------ checks
checks = {}
fail = []
# (1) no feature uses bars after t: recompute r_1d and clv_1d for 5 random t2 rows from the raw panel (bars <= t only)
rng = np.random.default_rng(23)
cand = np.flatnonzero(t2 & np.isfinite(OUTC["r_1d"]) & np.isfinite(OUTC["clv_1d"]))
pick = rng.choice(cand, 5, replace=False)
con = duckdb.connect()
rec = []
for i in pick:
    s, d = syms[SJ[i]], pd.Timestamp(cal[DI[i]])
    bars = con.execute(f"SELECT date, open, high, low, close FROM {src} WHERE symbol = ? AND padded = 0 AND date <= ? "
                       f"ORDER BY date DESC LIMIT 2", [s, d]).df()
    b0, b1 = bars.iloc[0], bars.iloc[1]
    r1 = b0.close / b1.close - 1
    clv = (b0.close - b0.low) / (b0.high - b0.low) if b0.high > b0.low else 0.5
    okr = bool(abs(r1 - OUTC["r_1d"][i]) <= 1e-5 * max(1.0, abs(r1)) and pd.Timestamp(b0.date) == d
               and pd.Timestamp(b1.date) == pd.Timestamp(cal[DI[i] - 1]))
    okc = bool(abs(clv - OUTC["clv_1d"][i]) <= 1e-5)
    rec.append({"symbol": s, "date": str(d.date()), "r_1d_raw": float(r1), "r_1d_ds": float(OUTC["r_1d"][i]),
                "clv_raw": float(clv), "clv_ds": float(OUTC["clv_1d"][i]), "ok": okr and okc})
checks["no_lookahead_recompute"] = rec
if not all(r["ok"] for r in rec):
    fail.append("r_1d/clv_1d recompute mismatch")
# (2) t10 label means vs the probe on overlapping full years (pooled symbol-days)
probe = json.load(open(PROBE_JSON))
pby = {r["year"]: r for r in probe["s1"]["by_year"]["T10"]["all"]}
yrs_cmp = [2023, 2024] if SMOKE else list(range(2017, 2026))
pn = sum(pby[y]["n"] for y in yrs_cmp)
yr_row = years[keep] if len(years) != NR else years
lm = {}
for k, pk in (("y_cc", "mean_cc"), ("y_co", "mean_co"), ("y_oc", "mean_oc")):
    ref = sum(pby[y][pk][0] * pby[y]["n"] for y in yrs_cmp) / pn
    m = t10 & np.isfinite(LB[k]) & np.isin(yr_row, yrs_cmp)
    mine = float(LB[k][m].astype(np.float64).mean())
    lm[k] = {"mine_bp": mine * 1e4, "probe_bp": ref * 1e4, "diff_bp": (mine - ref) * 1e4, "n_mine": int(m.sum()), "n_probe": pn}
    if abs(mine - ref) * 1e4 > 3.0:
        fail.append(f"t10 mean {k} off the probe by {(mine - ref) * 1e4:+.2f} bp")
checks["t10_label_means_vs_probe"] = {"years": yrs_cmp, **lm}
# (3) no column entirely NaN
allnan = [k for k in FEATS + list(LB) if not np.isfinite(OUTC.get(k, LB.get(k))).any()]
checks["all_nan_columns"] = allnan
if allnan:
    fail.append(f"all-NaN columns: {allnan}")
# hand-traced row: one liquid t10 symbol-day, recomputed from its raw bars
cand = np.flatnonzero(t10 & (yr_row == (2024 if SMOKE else 2021)) & np.isfinite(OUTC["vol_z_1d"]))
i = int(rng.choice(cand))
s, d = syms[SJ[i]], pd.Timestamp(cal[DI[i]])
bars = con.execute(f"SELECT date, open, high, low, close, volume FROM {src} WHERE symbol = ? AND padded = 0 AND date <= ? "
                   f"ORDER BY date DESC LIMIT 25", [s, d]).df().iloc[::-1].reset_index(drop=True)
nxt = con.execute(f"SELECT date, open, close FROM {src} WHERE symbol = ? AND padded = 0 AND date > ? ORDER BY date LIMIT 1",
                  [s, d]).df()
con.close()
b = bars
c_, o_, h_, l_, v_ = b.close.to_numpy(), b.open.to_numpy(), b.high.to_numpy(), b.low.to_numpy(), b.volume.to_numpy()
vprior = v_[-21:-1]
recomp = {"r_1d": c_[-1] / c_[-2] - 1, "r_5d": c_[-1] / c_[-6] - 1, "gap_1d": o_[-1] / c_[-2] - 1,
          "clv_1d": (c_[-1] - l_[-1]) / (h_[-1] - l_[-1]) if h_[-1] > l_[-1] else 0.5,
          "vol_z_1d": (v_[-1] - vprior.mean()) / vprior.std(ddof=1), "dist_20dh": c_[-1] / h_[-20:].max() - 1,
          "y_co": float(nxt.open.iloc[0] / c_[-1] - 1) if len(nxt) else None}
trace = {"symbol": s, "date": str(d.date()), "bars": b.assign(date=b.date.astype(str)).round(4).to_dict("records")[-8:],
         "next_bar": nxt.assign(date=nxt.date.astype(str)).round(4).to_dict("records"),
         "features": {k: {"recomputed": float(v), "dataset": float(OUTC.get(k, LB.get(k))[i])} for k, v in recomp.items()
                      if v is not None}}
trace_ok = all(abs(x["recomputed"] - x["dataset"]) <= 1e-4 * max(1.0, abs(x["recomputed"])) for x in trace["features"].values())
trace["ok"] = bool(trace_ok)
if not trace_ok:
    fail.append("hand trace mismatch")
checks["hand_trace"] = trace
log("hand trace: " + json.dumps(trace["features"]))

# ------------------------------------------------------------------------------------------------ meta + dictionary
for k, v in LDEF.items():
    DICT[k] = {"block": "label", "definition": v, "availability_lag": "future (label)", "expected_sign": "n/a"}
for k, v in (("t2", "dv20 >= $2M & close >= $1 (training universe)"), ("t10", "dv20 >= $10M & close >= $5 (evaluation universe)"),
             ("dv20", "median 20-session dollar volume"), ("delisted", "1 if the symbol's last panel bar is > 30 days before "
             "the panel end (diagnostic only, never a feature)"), ("close", "close t (adjusted)")):
    DICT[k] = {"block": "flag", "definition": v, "availability_lag": "0", "expected_sign": "n/a"}
cnt2 = np.bincount(DI[t2], minlength=nd)
cnt10 = np.bincount(DI[t10], minlength=nd)
live_d = np.unique(DI)
dl = sym_delisted[SJ]
del_syms = np.unique(SJ[dl])
cov_sym = pd.Series(cov_row).groupby(SJ).max()
meta = {
    "built": time.strftime("%Y-%m-%d %H:%M"), "smoke": SMOKE, "rows": NR, "symbols": int(len(np.unique(SJ))),
    "dates": int(len(live_d)), "first_date": str(cal[live_d[0]])[:10], "last_date": str(cal[live_d[-1]])[:10],
    "columns": len(schema), "features": FEATS, "n_features": len(FEATS),
    "model_feature_blocks": {b_: [k for k in FEATS if DICT[k]["block"] == b_ and k != "earn_covered"] for b_ in "SARE"},
    "rows_by_year": {int(y): int(n) for y, n in zip(*np.unique(pd.DatetimeIndex(cal).year.to_numpy()[DI], return_counts=True))},
    "t2_names_per_day_median": float(np.median(cnt2[live_d])), "t10_names_per_day_median": float(np.median(cnt10[live_d])),
    "t2_rows": int(t2.sum()), "t10_rows": int(t10.sum()),
    "dropped": {"stray_dates": n_stray, "bad_bars_missing_or_zero_ohlc": n_badbar, "duplicate_bars": n_dup,
                "padded_rows_excluded": n_padded, "etf_symbols_excluded_from_panel": n_excl_panel, **drop_info},
    "nan_rate_all_rows": {k: float(np.mean(~np.isfinite(OUTC[k]))) for k in FEATS},
    "nan_rate_t10_rows": {k: float(np.mean(~np.isfinite(OUTC[k][t10]))) for k in FEATS},
    "label_means_t10_bp": {k: float(np.nanmean(LB[k][t10].astype(np.float64)) * 1e4) for k in ("y_co", "y_cc", "y_oc", "y_oo")},
    "label_hit_rates_t10": {k: float(np.nanmean(LB[k][t10].astype(np.float64))) for k in ("hit3", "hit3_co")},
    "survivorship": {"delisted_symbols": int(len(del_syms)), "delisted_rows": int(dl.sum()),
                     "delisted_symbols_with_any_E_coverage": int(cov_sym.reindex(del_syms).fillna(False).sum()),
                     "share_delisted_symbols_with_E_coverage": float(cov_sym.reindex(del_syms).fillna(False).mean())
                     if len(del_syms) else None,
                     "share_live_symbols_with_E_coverage": float(cov_sym.drop(del_syms, errors="ignore").mean()),
                     "note": "E block is NaN for uncovered names; no delisted name is covered, so earn_covered is kept "
                             "out of the model features and the E increment must be read with this in mind"},
    "sector_unknown_symbols": int((sec_names == "Unknown").sum()),
    "vix": vix_note, "decision_time": "15:40 ET on t (8-K window = (15:40 ET t-1, 15:40 ET t])",
    "earn_tonight_rule": "history: anniversary rule only (364-day 2.02 anniversary, <= 1 day); live scorer adds universe.csv earnings_date",
    "checks": checks, "checks_failed": fail,
    "source_panel": "growth-model/data/ohlcv_repaired.parquet (padded rows dropped)", "load_start": LOAD_START,
    "builder_md5": hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:10],
    "runtime_s": round(time.time() - t0, 1), "peak_rss_gb": round(rss_gb(), 2),
}
json.dump(meta, open(META, "w"), indent=1, default=str)
json.dump(DICT, open(DICTF, "w"), indent=1)
log(f"meta -> {META}; dictionary -> {DICTF}")
log(f"label means t10 (bp): {meta['label_means_t10_bp']}; vs probe: { {k: round(v['diff_bp'], 2) for k, v in lm.items()} }")
if fail:
    log("CHECKS FAILED: " + "; ".join(fail))
    sys.exit(2)
if not SMOKE:
    open(os.path.join(ROOT, "state", "DATASET_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M") + "\n")
    log("all checks passed -> state/DATASET_DONE")
else:
    log("smoke: all checks passed (no marker)")
