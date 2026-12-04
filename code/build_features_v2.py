#!/usr/bin/env python3
"""M-023 v2 feature blocks (LANE_FEAT, 2026-10-07): SEC, MA, RS, EVT, ATT, CAL, MKT, ON joined onto
data/dataset_m023.parquet by position-verified (date, symbol) keys. The base dataset is NOT rebuilt.

Same panel, calendar, symbol set and t2 definition as code/build_dataset_m023.py; the run asserts row by row that its own
t2 flag and r_1d equal the base columns. Wide date x symbol matrices, causal operations only. Observable at 15:40 ET of t:
bars <= t (full-day bar t, as the base), 8-K acceptance <= 15:40 ET of t (base window rule), Form 4 filing date < day t
(Form 4s may be accepted until 22:00 ET of their filing date, so a same-day filing is not assumed visible).

Usage:
  python3 code/build_features_v2.py --smoke               rows 2023-2024 -> data/dataset_v2_smoke.parquet (no marker)
  python3 code/build_features_v2.py --smoke --truncate D  bars/filings <= D only, compares every non-calendar feature on
                                                          date D with data/dataset_v2_smoke.parquet (no-lookahead test)
  python3 code/build_features_v2.py                       full join -> data/dataset_v2.parquet, feature_dictionary_v2.json,
                                                          results/dataset_v2_meta.json, marker state/DATASET_V2_DONE
"""
import argparse, gc, hashlib, json, os, shutil, sys, time, warnings
import numpy as np
import pandas as pd
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TV = os.path.dirname(ROOT)
PANEL = os.path.join(TV, "growth-model", "data", "ohlcv_repaired.parquet")
EVENTS = os.path.join(TV, "growth-model", "data", "edgar_8k_events.parquet")
INSIDER = os.path.join(TV, "growth-model", "data", "insider_trans.parquet")
UNIV = os.path.join(TV, "sp500-dashboard", "data", "universe.csv")
VIXF = os.path.join(TV, "sp500-dashboard", "data", "macro_history.parquet")
IDXF = os.path.join(TV, "sp500-dashboard", "data", "ohlcv.parquet")
BASE = os.path.join(ROOT, "data", "dataset_m023.parquet")

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--truncate", default=None)
args = ap.parse_args()
SMOKE, TRUNC = args.smoke, args.truncate
if TRUNC and not SMOKE:
    sys.exit("--truncate is a smoke-mode test")
LOAD_START = "2021-01-01" if SMOKE else "2015-01-01"
ROW_START, ROW_END = ("2023-01-03", "2024-12-31") if SMOKE else ("2016-01-04", "2099-12-31")
SUF = "_smoke" if SMOKE else ""
OUT = os.path.join(ROOT, "data", f"dataset_v2{SUF}.parquet")
TMPD = os.path.join(ROOT, "data", f"_v2_tmp{SUF}" + ("_trunc" if TRUNC else ""))
DICTF = os.path.join(ROOT, "results", f"feature_dictionary_v2{SUF}.json")
METAF = os.path.join(ROOT, "results", f"dataset_v2_meta{SUF}.json")
DECISION_SEC = 15 * 3600 + 40 * 60
MIN_PRIOR = 120
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore")

t0 = time.time()
def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:6.1f}s] {m}", flush=True)

def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9

# ------------------------------------------------------------------------------------------------ universe + groups
uni = pd.read_csv(UNIV)
us = uni[uni.region == "US"]
etf = set(us[(us.sector == "ETF") | us.lists.fillna("").str.contains("ETF", case=False)].symbol)
sec_map = dict(zip(us.symbol, us.sector.fillna("Unknown")))
ind_map = dict(zip(us.symbol, us.industry.fillna("Unknown")))
# names with a real sector and industry in universe.csv; every other panel name (all 238 delisted names, 3 live ones) gets
# the classification of a fixed hash-chosen known symbol, so no tie block of "unclassified" names can flag future delistings
KNOWN = sorted(s for s in us.symbol if sec_map[s] not in ("Unknown", "ETF", "Other") and ind_map[s] != "Unknown")
KNOWN_SET = set(KNOWN)
def classify(s):
    k = s if s in KNOWN_SET else KNOWN[int(hashlib.md5(s.encode()).hexdigest()[:12], 16) % len(KNOWN)]
    return sec_map[k], sec_map[k] + "|" + ind_map[k]

# ------------------------------------------------------------------------------------------------ bars (as the base builder)
src = f"read_parquet('{PANEL}')"           # used by the raw-bar recompute check only
import pyarrow.dataset as pds
import pyarrow.compute as pcm
dset = pds.dataset(PANEL, format="parquet")
tsl = lambda d: pa.scalar(pd.Timestamp(d), pa.timestamp("ns"))
flt = (pcm.field("padded") == 0) & (pcm.field("date") >= tsl(LOAD_START))
if TRUNC:
    flt = flt & (pcm.field("date") <= tsl(TRUNC))
tb_ = dset.to_table(columns=["symbol", "date", "open", "high", "low", "close", "volume"], filter=flt)
sc_ = pcm.dictionary_encode(tb_.column("symbol")).combine_chunks()
dnames = np.array(sc_.dictionary.to_pylist(), dtype=object)
keep_sym = np.array([(s_ not in etf) and not s_.startswith("^") for s_ in dnames])
rowkeep = keep_sym[sc_.indices.to_numpy()]
syms = np.array(sorted(dnames[keep_sym].tolist()))
ns = len(syms)
mp_ = np.full(len(dnames), -1, np.int64)
mp_[keep_sym] = np.searchsorted(syms, dnames[keep_sym].astype(str))
SJb = mp_[sc_.indices.to_numpy()][rowkeep]
DTb = tb_.column("date").to_numpy()[rowkeep]
COLb = {c: tb_.column(c).to_numpy()[rowkeep].astype(np.float64) for c in ("open", "high", "low", "close", "volume")}
del tb_, sc_, rowkeep
flt0 = (pcm.field("padded") == 0) & (pcm.field("date") < tsl(LOAD_START))
pre_tb = dset.to_table(columns=["symbol"], filter=flt0)
pre = pre_tb.column("symbol").to_pandas().value_counts().rename_axis("symbol").reset_index(name="n")
del pre_tb
kdup = pd.DataFrame({"sj": SJb, "date": DTb}).duplicated(["sj", "date"], keep="last").to_numpy()
if kdup.any():
    SJb, DTb = SJb[~kdup], DTb[~kdup]
    COLb = {c: v[~kdup] for c, v in COLb.items()}
ud, dcode, cnt = np.unique(DTb, return_inverse=True, return_counts=True)
med = pd.Series(cnt).rolling(21, center=True, min_periods=5).median().to_numpy()
keepd = cnt >= 0.5 * med
cal = ud[keepd]
remap = np.cumsum(keepd) - 1
rk = keepd[dcode]
DCODE, SCODE = remap[dcode][rk], SJb[rk]
nd = len(cal)
daynum = cal.astype("datetime64[D]").astype(np.int64)
def wide_from(col):
    a = np.full((nd, ns), np.nan)
    a[DCODE, SCODE] = COLb[col][rk]
    return a
O, H, L, C, V = (wide_from(c) for c in ("open", "high", "low", "close", "volume"))
del COLb, SJb, DTb, dcode, rk, DCODE, SCODE
gc.collect()
ok = np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (O > 0) & (H > 0) & (L > 0) & (C > 0)
for a in (O, H, L, C, V):
    a[~ok] = np.nan
pre_n = np.zeros(ns)
pmap = dict(zip(pre.symbol, pre.n))
for j, s in enumerate(syms):
    pre_n[j] = pmap.get(s, 0)
HIST = np.where(ok, np.cumsum(ok, axis=0) + pre_n[None, :], np.nan)
del ok
log(f"panel {nd} sessions ({str(cal[0])[:10]}..{str(cal[-1])[:10]}) x {ns} symbols, rss {rss_gb():.2f} GB")

cls = [classify(s) for s in syms]
is_known = np.array([s in KNOWN_SET for s in syms])
usec, seccode = np.unique([c[0] for c in cls], return_inverse=True)
uind, indcode = np.unique([c[1] for c in cls], return_inverse=True)
nsec, nind = len(usec), len(uind)

# ------------------------------------------------------------------------------------------------ base rows (join keys)
pf = pq.ParquetFile(BASE)
jd = pf.schema_arrow.names.index("date")
RGS = []
for i in range(pf.num_row_groups):
    st = pf.metadata.row_group(i).column(jd).statistics
    lo_, hi_ = pd.Timestamp(st.min), pd.Timestamp(st.max)
    if lo_ >= pd.Timestamp(ROW_START) and hi_ <= pd.Timestamp(ROW_END):
        RGS.append(i)
    elif hi_ >= pd.Timestamp(ROW_START) and lo_ <= pd.Timestamp(ROW_END):
        raise RuntimeError(f"row group {i} straddles the row window")
bt = pf.read_row_groups(RGS, columns=["date", "symbol", "t2", "t10", "r_1d"])
bdates = bt.column("date").to_numpy()
bsym = bt.column("symbol").combine_chunks()
bsym_codes = bsym.indices.to_numpy()
bsym_dict = np.array(bsym.dictionary.to_pylist())
B_T2 = bt.column("t2").to_numpy().astype(bool)
B_T10 = bt.column("t10").to_numpy().astype(bool)
B_R1 = bt.column("r_1d").to_numpy()
del bt
if TRUNC:
    selr = bdates == np.datetime64(pd.Timestamp(TRUNC))
    if not selr.any():
        sys.exit(f"{TRUNC} is not a session in the base rows")
else:
    selr = np.ones(len(bdates), bool)
NR_BASE = len(bdates)
sidx_map = {s: j for j, s in enumerate(syms)}
SJ_all = np.array([sidx_map.get(s, -1) for s in bsym_dict])[bsym_codes]
DI_all = np.searchsorted(cal, bdates)
assert (SJ_all[selr] >= 0).all(), "a base symbol is missing from the panel"
assert (DI_all[selr] < nd).all() and (cal[np.minimum(DI_all, nd - 1)][selr] == bdates[selr]).all(), "a base date is not a session"
DI, SJ = DI_all[selr].astype(np.int32), SJ_all[selr].astype(np.int32)
T2R, T10R, R1B = B_T2[selr], B_T10[selr], B_R1[selr]
NR = len(DI)
assert NR != nd, "row count equals session count - put() would be ambiguous"
log(f"base rows {NR_BASE:,} in {len(RGS)} row groups; rows computed here {NR:,}")

# ------------------------------------------------------------------------------------------------ helpers
os.makedirs(TMPD, exist_ok=True)
COLS, DICT = [], {}
def sh(a, k):
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out

def roll(a, w, fn, mp, **kw):
    return getattr(pd.DataFrame(a, copy=False).rolling(w, min_periods=mp), fn)(**kw).to_numpy()

def rows(M):
    return M[DI, SJ] if M.ndim == 2 else M[DI]

def put(name, vals, block, definition, sign, where, lag="0 (bar close t)", kind="xs"):
    if np.ndim(vals) == 2:
        v = vals[DI, SJ]
    elif len(vals) == nd:
        v = vals[DI]
    else:
        v = vals
    v = np.asarray(v, np.float32)
    assert v.shape == (NR,), (name, v.shape)
    np.save(os.path.join(TMPD, name + ".npy"), v)
    COLS.append(name)
    DICT[name] = {"block": block, "definition": definition, "availability_lag": lag, "expected_sign": sign,
                  "where_else_used": where, "kind": kind}

def gstat(M, code, ng, how, min_n=5):
    """date x group statistic over KNOWN t2 members (hash-classified names never enter a group statistic)."""
    out = np.full((nd, ng), np.nan)
    for g in range(ng):
        cols = np.flatnonzero((code == g) & is_known)
        if len(cols) == 0:
            continue
        sub = np.where(KM[:, cols] & np.isfinite(M[:, cols]), M[:, cols], np.nan)
        n = np.isfinite(sub).sum(1)
        v = {"median": np.nanmedian, "mean": np.nanmean, "std": np.nanstd}[how](sub, axis=1)
        v[n < min_n] = np.nan
        out[:, g] = v
    return out

def gpct(vals, gcode_rows, min_n=5):
    """within-(date, group) percentile rank over t2 rows (all t2 members incl. hash-classified); NaN for non-t2 rows."""
    out = np.full(NR, np.nan, np.float32)
    m = T2R & np.isfinite(vals)
    key = DI[m].astype(np.int64) * 4096 + gcode_rows[m]
    s = pd.Series(np.asarray(vals, np.float64)[m])
    g = s.groupby(key, sort=False)
    r = g.rank(method="average", pct=True).to_numpy()
    n = g.transform("size").to_numpy()
    r[n < min_n] = np.nan
    out[m] = r
    return out

def leaders_median(R, DVm, code, ng, k=5):
    """median R of a group's k largest known t2 members by DVm, excluding self; needs >= k+1 eligible known members."""
    LEAD = np.full((nd, ns), np.nan)
    ar = np.arange(nd)
    for g in range(ng):
        mem = np.flatnonzero(code == g)
        kc = mem[is_known[mem]]
        if len(kc) < k + 1:
            continue
        elig = KM[:, kc] & np.isfinite(R[:, kc]) & np.isfinite(DVm[:, kc])
        dvs = np.where(elig, DVm[:, kc], -np.inf)
        part = np.argpartition(-dvs, k, axis=1)[:, :k + 1] if len(kc) > k + 1 else np.tile(np.arange(len(kc)), (nd, 1))
        o = np.argsort(-np.take_along_axis(dvs, part, 1), axis=1, kind="stable")
        top = np.take_along_axis(part, o, 1)
        topr = np.take_along_axis(np.where(elig, R[:, kc], np.nan), top, 1)
        okd = elig.sum(1) >= k + 1
        LEAD[:, mem] = np.where(okd, np.nanmedian(topr[:, :k], axis=1), np.nan)[:, None]
        for p in range(k):
            mp = np.nanmedian(np.delete(topr, p, axis=1), axis=1)
            col = kc[top[:, p]]
            LEAD[ar[okd], col[okd]] = mp[okd]
    return LEAD

def signed_run(S, cap):
    out = np.full(S.shape, np.nan)
    cur = np.zeros(S.shape[1])
    for i in range(S.shape[0]):
        s = S[i]
        cur = np.where(s > 0, np.where(cur > 0, cur + 1, 1), np.where(s < 0, np.where(cur < 0, cur - 1, -1), 0))
        out[i] = np.where(np.isfinite(s), cur, np.nan)
    return np.clip(out, -cap, cap)

def window_reduce(M, w, fn, chunk=128):
    """per-symbol trailing-window reduction over sessions via chunked sliding windows (window includes t)."""
    out = np.full(M.shape, np.nan)
    Mt = M.T
    pad = np.full((Mt.shape[0], w - 1), np.nan)
    full = np.concatenate([pad, Mt], axis=1)
    for a0 in range(0, ns, chunk):
        win = np.lib.stride_tricks.sliding_window_view(full[a0:a0 + chunk], w, axis=1)   # (c, nd, w)
        out[:, a0:a0 + chunk] = fn(win).T
    return out

# ------------------------------------------------------------------------------------------------ base series
Cp = sh(C, 1)
R1 = C / Cp - 1
DV = C * V
DV20 = roll(DV, 20, "median", 15)
T2W = (DV20 >= 2e6) & (C >= 1.0) & (HIST >= MIN_PRIOR + 1)
KM = T2W & is_known[None, :]
del HIST
chk_t2 = bool((T2W[DI, SJ] == T2R).all())
r1r = R1[DI, SJ].astype(np.float32)
chk_r1 = bool(np.array_equal(np.isnan(r1r), np.isnan(R1B)) and np.allclose(r1r[~np.isnan(r1r)], R1B[~np.isnan(R1B)], rtol=0, atol=0))
log(f"base reproduction: t2 flag identical {chk_t2}, r_1d identical {chk_r1}")
if not (chk_t2 and chk_r1):
    sys.exit("panel does not reproduce the base dataset - stop")
def t2_mean(M, clip=None, cond=None):
    x = np.clip(M, -clip, clip) if clip else M
    m = T2W & np.isfinite(x) if cond is None else T2W & cond
    return np.where(m, x, 0.0).sum(1) / np.where(m.sum(1) > 0, m.sum(1), np.nan)
EW1 = t2_mean(R1, 0.5)
EWI = np.cumprod(1 + np.nan_to_num(EW1))
TR = np.fmax(H - L, np.fmax(np.abs(H - Cp), np.abs(L - Cp)))
ATR = pd.DataFrame(TR, copy=False).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
del TR
SMA20, SMA50, SMA200 = roll(C, 20, "mean", 15), roll(C, 50, "mean", 40), roll(C, 200, "mean", 150)
def ret(n):
    return C / sh(C, n) - 1
first_pos = np.array([V[np.flatnonzero(np.isfinite(V[:, j]) & (V[:, j] > 0))[0], j]
                      if (np.isfinite(V[:, j]) & (V[:, j] > 0)).any() else 1.0 for j in range(ns)])
VS = V / first_pos[None, :]                       # causal constant scale (first positive volume); z-scores unchanged
VZ = (VS - sh(roll(VS, 20, "mean", 20), 1)) / sh(roll(VS, 20, "std", 20), 1)
VZ[~np.isfinite(VZ)] = np.nan
log(f"base series done, rss {rss_gb():.2f} GB")

# ================================================================================================ ON
ML = "0 (bar close t)"
GAP = O / Cp - 1
OC = C / O - 1
put("on_63", roll(GAP, 63, "mean", 44), "ON", "mean overnight return (open/prev close - 1) over 63 sessions", "+ (overnight "
    "persistence, Lou-Polk-Skouras)", "base overnight_21", ML)
put("on_tug252", roll(GAP, 252, "mean", 150) - roll(OC, 252, "mean", 150), "ON", "mean overnight minus mean intraday return "
    "over 252 sessions (tug of war; ranked within date)", "+ (persistent overnight clientele)", "base overnight_21 / "
    "intraday_21", ML)
put("on_pos21", roll(np.where(np.isfinite(GAP), (GAP > 0).astype(np.float64), np.nan), 21, "mean", 15), "ON", "share of "
    "positive overnight gaps in 21 sessions", "+", "none (new)", ML)
del GAP, OC
del O
gc.collect()
log(f"ON done ({len(COLS)} cols), rss {rss_gb():.2f} GB")

# ================================================================================================ MA
D = {}
for n, S_ in ((20, SMA20), (50, SMA50), (200, SMA200)):
    D[n] = (C - S_) / ATR
    put(f"d_sma{n}", D[n], "MA", f"(close - SMA{n}) / ATR14 (signed distance in ATR units)", "- at 1d (stretch reverts)",
        "Cockpit IBD tab d_sma50/d_sma200 (in %, ibd.json); base px_sma* in %", ML)
for n in (20, 50, 200):
    put(f"ap_sma{n}", np.abs(sh(D[n], 5)) - np.abs(D[n]), "MA", f"|d_sma{n}| 5 sessions ago minus |d_sma{n}| today (> 0 = "
        "approaching the MA, < 0 = leaving it)", "? (owner hypothesis: approaching an MA helps)", "none (new)", ML)
for n in (20, 50, 200):
    put(f"near_sma{n}", np.where(np.isfinite(D[n]), (np.abs(D[n]) <= 0.5).astype(np.float64), np.nan), "MA",
        f"1 if the close is within +-0.5 ATR14 of SMA{n}", "+ (owner hypothesis: support at the MA)", "Cockpit IBD/Picks "
        "d_sma50 columns (ibd.json, picks.json) in %", ML)
def crosses(S_):
    A = np.where(np.isfinite(C) & np.isfinite(S_), (C > S_).astype(np.float64), np.nan)
    Ap = sh(A, 1)
    X1 = np.where((A == 1) & (Ap == 0), 1.0, np.where((A == 0) & (Ap == 1), -1.0, 0.0))
    X1[~(np.isfinite(A) & np.isfinite(Ap))] = np.nan
    X5 = np.zeros_like(X1)
    filled = np.zeros(X1.shape, bool)
    for k in range(5):
        Xk = sh(X1, k)
        take = ~filled & np.isfinite(Xk) & (Xk != 0)
        X5[take] = Xk[take]
        filled |= take
    X5[~np.isfinite(X1)] = np.nan
    return X1, X5
for n, S_ in ((50, SMA50), (200, SMA200)):
    X1_, X5_ = crosses(S_)
    put(f"x_sma{n}_1", X1_, "MA", f"+1 close crossed above SMA{n} today, -1 crossed below, 0 none", "? (breakout vs fade)",
        "none found in the estate (new)", ML)
    put(f"x_sma{n}_5", X5_, "MA", f"most recent SMA{n} cross within the last 5 sessions (+1 up / -1 down / 0 none)", "?",
        "none found in the estate (new)", ML)
    del X1_, X5_
put("ma_stack", np.sign(SMA20 - SMA50) + np.sign(SMA50 - SMA200) + np.sign(SMA20 - SMA200), "MA", "sign(SMA20-SMA50) + "
    "sign(SMA50-SMA200) + sign(SMA20-SMA200): +3 = fully stacked up, -3 = stacked down", "? (SPEC: MA-stack audit favoured "
    "mean reversion)", "M-021 MA-stack audit; Cockpit IBD ma_above_n", ML)
E8 = pd.DataFrame(C, copy=False).ewm(span=8, adjust=False, min_periods=8).mean().to_numpy()
E21 = pd.DataFrame(C, copy=False).ewm(span=21, adjust=False, min_periods=21).mean().to_numpy()
put("ema8_21", E8 / E21 - 1, "MA", "EMA8/EMA21 - 1 (short trend state)", "?", "Cockpit IBD tab d_ema8/d_ema21", ML)
put("ema_xdays", signed_run(np.sign(E8 - E21), 252), "MA", "signed sessions since the last EMA8/EMA21 cross (+k = EMA8 above "
    "for k sessions; cap 252)", "?", "Cockpit IBD tab d_ema8/d_ema21 (ibd.json)", ML)
del E8, E21
SD20 = roll(C, 20, "std", 20, ddof=0)
M20c = roll(C, 20, "mean", 20)
put("bb_pctb", (C - (M20c - 2 * SD20)) / np.where(SD20 > 0, 4 * SD20, np.nan), "MA", "Bollinger %b (20, 2): position of the "
    "close inside the bands (0 = lower, 1 = upper)", "- (band stretch reverts)", "none (new)", ML)
BW = 4 * SD20 / M20c
put("bb_bw_pct", roll(BW, 252, "rank", 126, pct=True), "MA", "Bollinger bandwidth (4 sd / SMA20) percentile within the "
    "name's own trailing 252 sessions (squeeze = low)", "?", "none (new)", ML)
del SD20, M20c, BW
put("days_x200", signed_run(np.sign(C - SMA200), 500), "MA", "signed sessions since the close last crossed SMA200 (+k = above "
    "for k sessions; cap 500)", "?", "Cockpit IBD tab d_sma200 (ibd.json)", ML)
put("nh20", np.where(np.isfinite(H), (H >= roll(H, 20, "max", 15)).astype(np.float64), np.nan), "MA", "1 if today's high is "
    "the 20-session high", "? (breakout)", "base dist_20dh (continuous)", ML)
put("nl20", np.where(np.isfinite(L), (L <= roll(L, 20, "min", 15)).astype(np.float64), np.nan), "MA", "1 if today's low is "
    "the 20-session low", "+ (capitulation reverts)", "base dist_20dl (continuous)", ML)
H52 = roll(H, 252, "max", 126)
put("d52wh_atr", (C - H52) / ATR, "MA", "(close - 252-session high) / ATR14 (<= 0)", "?", "base dist_52wh in %; Cockpit "
    "IBD hi_52w", ML)
A50 = np.where(np.isfinite(SMA50) & np.isfinite(C), (C > SMA50).astype(np.float64), np.nan)
del D, H52, H, L, ATR, SMA20, SMA200
gc.collect()
log(f"MA done ({len(COLS)} cols), rss {rss_gb():.2f} GB")

# ================================================================================================ ATT
AL = "0 (bar close t)"
LDV = np.log(np.where(DV > 0, DV, np.nan))
put("dv_z60", (LDV - sh(roll(LDV, 60, "mean", 40), 1)) / sh(roll(LDV, 60, "std", 40), 1), "ATT", "z-score of log dollar "
    "volume today vs the prior 60 sessions", "+ (high-volume return premium, Gervais-Kaniel-Mingelgrin)", "base vol_z_1d "
    "(volume, 20 days)", AL)
del LDV
put("vol_ratio20", V / sh(roll(V, 20, "mean", 15), 1), "ATT", "volume / mean volume of the prior 20 sessions (turnover "
    "ratio; ranked within date = turnover percentile)", "+", "base vol_z_1d / dv_ratio_5_60", AL)
put("vol_up_dn", np.where(np.isfinite(R1) & np.isfinite(V) & np.isfinite(sh(V, 1)), ((R1 < 0) & (V > sh(V, 1))).astype(
    np.float64), np.nan), "ATT", "1 if a down close came on higher volume than the previous session (distribution day)",
    "- (IBD distribution)", "IBD distribution-day concept (market level); not in the estate", AL)
base3 = sh(roll(V, 20, "mean", 15), 3)
put("abvol3", (V + sh(V, 1) + sh(V, 2)) / (3 * base3) - 1, "ATT", "3-day cumulative abnormal volume: mean volume t-2..t / "
    "mean volume t-22..t-3 - 1", "+ (attention)", "none (new)", AL)
del base3
def argmax_recent(win):
    v = np.where(np.isfinite(win), win, -np.inf)
    out = np.argmax(v[:, :, ::-1], axis=2).astype(np.float64)
    return np.where(np.isfinite(win).sum(2) >= 40, out, np.nan)
put("dsince_vmax63", window_reduce(V, 63, argmax_recent, chunk=96), "ATT", "sessions since the 63-session volume maximum "
    "(0 = today)", "?", "none (new)", AL)
put("abs_r1", np.abs(R1), "ATT", "|r_1d| (ranked within date = extreme-return attention percentile)", "? (attention)",
    "none (new)", AL)
AM = np.abs(R1) / np.where(DV > 0, DV, np.nan)
put("amihud_ch", roll(AM, 5, "mean", 4) / roll(AM, 60, "mean", 40), "ATT", "Amihud illiquidity mean over 5 sessions / mean "
    "over 60 sessions (liquidity shock)", "+ (illiquidity premium) / ?", "base amihud_21 (level)", AL)
del AM, V, VS, DV
gc.collect()
log(f"ATT done ({len(COLS)} cols), rss {rss_gb():.2f} GB")

# ================================================================================================ SEC
SL = "0 (bar close t; t2 cross-section of t)"
R5, R21, R63 = ret(5), ret(21), ret(63)
SM = {}
for nm, M in (("r1", R1), ("r5", R5), ("r21", R21), ("r63", R63)):
    SM[nm] = gstat(M, seccode, nsec, "median")
    put(f"sec_{nm}", SM[nm][DI, seccode[SJ]], "SEC", f"median {nm.replace('r', 'r_')}d of the name's sector (known t2 members, "
        ">= 5); sector from universe.csv, unclassified names take a hash-chosen known name's sector", "+ (sector momentum) / "
        "- at 1d (sector reversal)", "Cockpit Markets tab sector cells (rotation.json); accel window study 2026-09-28: no edge",
        SL)
IM = {}
for nm, M in (("r1", R1), ("r5", R5), ("r21", R21)):
    IM[nm] = gstat(M, indcode, nind, "median")
    put(f"ind_{nm}", IM[nm][DI, indcode[SJ]], "SEC", f"median {nm.replace('r', 'r_')}d of the name's industry (known t2 "
        "members >= 5, else NaN); 248 universe.csv industries", "+ (industry momentum, Moskowitz-Grinblatt) / ? at 1d",
        "none in the estate (new)", SL)
put("sec_pct_r1", gpct(R1[DI, SJ], seccode[SJ]), "SEC", "within-(date, sector) percentile of r_1d over t2 names", "- (reversal "
    "within sector)", "none (new)", SL)
put("sec_pct_r5", gpct(R5[DI, SJ], seccode[SJ]), "SEC", "within-(date, sector) percentile of r_5d over t2 names", "-", "none (new)", SL)
put("ind_pct_r1", gpct(R1[DI, SJ], indcode[SJ]), "SEC", "within-(date, industry) percentile of r_1d over t2 names (>= 5 names)",
    "- (Da-Liu-Schaumburg: within-industry reversal)", "none (new)", SL)
put("ind_pct_r5", gpct(R5[DI, SJ], indcode[SJ]), "SEC", "within-(date, industry) percentile of r_5d over t2 names (>= 5 names)",
    "-", "none (new)", SL)
put("sec_breadth50", gstat(A50, seccode, nsec, "mean")[DI, seccode[SJ]], "SEC", "share of the sector's known t2 names above "
    "their SMA50", "+ (sector trend)", "Cockpit breadth (home.json wbreadth, market level)", SL)
put("sec_disp1", gstat(np.clip(R1, -0.5, 0.5), seccode, nsec, "std")[DI, seccode[SJ]], "SEC", "cross-sectional std of r_1d "
    "(winsorised +-50%) within the sector's known t2 names", "? (dispersion raises reversal payoff)", "base disp_1d is the "
    "market version (R block)", SL)
SMR = pd.DataFrame(np.where(np.isin(np.arange(nsec), np.unique(seccode[is_known]))[None, :], SM["r21"], np.nan)).rank(
    axis=1, pct=True).to_numpy()
put("sec_mom_rank", SMR[DI, seccode[SJ]], "SEC", "percentile rank of the sector's median r_21d among the 11 GICS sectors "
    "that day", "+ (sector momentum)", "Cockpit Markets (rotation) tab sector view", SL)
put("ind_lead_r1", leaders_median(R1, DV20, indcode, nind), "SEC", "median r_1d of the industry's 5 largest known t2 names by "
    "dv20, excluding self (industry needs >= 6 eligible names, else NaN)", "+ (Hou 2007 big-to-small lead-lag)",
    "none (new)", SL)
con = duckdb.connect()
ix = con.execute(f"SELECT symbol, date, close FROM read_parquet('{IDXF}') WHERE symbol IN ('QQQ', 'SMH') AND date >= "
                 f"TIMESTAMP '{LOAD_START}'" + (f" AND date <= TIMESTAMP '{TRUNC}'" if TRUNC else "")).df()
con.close()
ix["date"] = pd.to_datetime(ix.date).dt.normalize()
IXC = ix.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").reindex(pd.DatetimeIndex(cal))
QQQ, SMH_ = IXC["QQQ"].to_numpy(np.float64), IXC["SMH"].to_numpy(np.float64)
put("qqq_r1", QQQ / sh(QQQ, 1) - 1, "SEC", "QQQ close/close[-1] - 1 on day t (sp500-dashboard ohlcv.parquet; from 2016-07-06)",
    "? (date-level; acts through interactions)", "index proxy in sp500-dashboard ohlcv.parquet", "0 (close t)", kind="date")
put("smh_r1", SMH_ / sh(SMH_, 1) - 1, "SEC", "SMH close/close[-1] - 1 on day t (from 2016-07-06)", "? (date-level)",
    "index proxy in sp500-dashboard ohlcv.parquet", "0 (close t)", kind="date")
put("r1_vs_ind", R1[DI, SJ] - IM["r1"][DI, indcode[SJ]], "SEC", "r_1d minus the industry median r_1d", "- (within-industry "
    "reversal)", "base r_1d_vs_sec is the sector version", SL)
put("r5_vs_ind", R5[DI, SJ] - IM["r5"][DI, indcode[SJ]], "SEC", "r_5d minus the industry median r_5d (Da-Liu-Schaumburg "
    "within-industry part; the across part is ind_r5)", "- (within-industry reversal)", "none (new)", SL)
log(f"SEC done ({len(COLS)} cols), rss {rss_gb():.2f} GB")

# ================================================================================================ RS
R126, R189, R252 = ret(126), ret(189), ret(252)
comp = 0.4 * R63 + 0.2 * R126 + 0.2 * R189 + 0.2 * R252
ALL0 = np.zeros(NR, np.int64)
put("rs_rating", gpct(comp[DI, SJ], ALL0), "RS", "IBD-style RS rating: within-date t2 percentile of 0.4 r_63 + 0.2 r_126 + "
    "0.2 r_189 + 0.2 r_252 (cumulative returns; = weights 1.0/0.6/0.4/0.2 on the last four quarters)", "+ (momentum) / - at "
    "1d?", "IBD RS Rating (O'Neil); Cockpit IBD tab rs (ibd.json)", ML)
del comp, R189
RSL = C / EWI[:, None]
RH = roll(RSL, 252, "max", 126)
put("rsl_52wh", np.where(np.isfinite(RH), (RSL >= RH).astype(np.float64), np.nan), "RS", "1 if the RS line (close / t2 "
    "equal-weight index) is at its 252-session high", "+ (IBD: RS line leads price)", "IBD 'RS line at new high' concept (ibd_emails.json source); not computed in the estate", ML)
del RSL, RH
R10 = ret(10)
put("rs_accel", gpct(R10[DI, SJ], ALL0) - gpct(R21[DI, SJ], ALL0), "RS", "RS acceleration = t2 percentile of r_10d minus "
    "t2 percentile of r_21d (Cockpit 'Accel' = RS 2W - RS 1M)", "? (accel window study: no 1-2 wk edge)",
    "Cockpit Markets tab accel (rotation.json), Swing tab rs_1m", ML)
del R10
EWW = np.where(np.isfinite(R1), EW1[:, None], np.nan)
mR, mE = roll(R1, 252, "mean", 150), roll(EWW, 252, "mean", 150)
B252 = (roll(R1 * EWW, 252, "mean", 150) - mR * mE) / (roll(EWW * EWW, 252, "mean", 150) - mE * mE)
del mR, mE
w_ = lambda M: sh(roll(M, 105, "mean", 80), 21)
mRw, mEw = w_(R1), w_(EWW)
varR, varE, covRE = w_(R1 * R1) - mRw ** 2, w_(EWW * EWW) - mEw ** 2, w_(R1 * EWW) - mRw * mEw
ve = varR - 2 * B252 * covRE + B252 ** 2 * varE
put("resid_mom", (mRw - B252 * mEw) / np.sqrt(np.where(ve > 0, ve, np.nan)), "RS", "residual momentum 6-1: mean / std of "
    "market-model residuals (beta 252 vs the t2 EW index, estimated at t) over sessions t-125..t-21 (Blitz-Huij-Martens)",
    "+ (residual momentum)", "none (new)", ML)
del mRw, mEw, varR, varE, covRE, ve, B252, EWW
put("int_mom", np.log(sh(C, 126) / sh(C, 252)), "RS", "intermediate momentum log(close[-126]/close[-252]) = log(1+r_252) - "
    "log(1+r_126) (Novy-Marx 12-7)", "+", "none (new)", ML)
put("r21_vs_sec", R21[DI, SJ] - SM["r21"][DI, seccode[SJ]], "RS", "r_21d minus the sector median r_21d (1-month "
    "sector-relative strength)", "?", "base r_5d_vs_sec is the 5-day version", ML)
def top5mean(win):
    v = np.where(np.isfinite(win), win, -np.inf)
    t5 = -np.partition(-v, 4, axis=2)[:, :, :5]
    n = np.isfinite(win).sum(2)
    out = np.where(np.isfinite(t5).all(2), t5.mean(2), np.nan)
    return np.where(n >= 15, out, np.nan)
put("max5", window_reduce(R1, 21, top5mean, chunk=192), "RS", "mean of the 5 largest daily returns in 21 sessions (Bali-"
    "Cakici-Whitelaw MAX(5), lottery proxy)", "- (lottery stocks underperform)", "base max_ret_21 is MAX(1)", ML)
del R126, R252, R63, SMA50
gc.collect()
log(f"RS done ({len(COLS)} cols), rss {rss_gb():.2f} GB")

# ================================================================================================ EVT
ev = pd.read_parquet(EVENTS, columns=["cik", "symbol", "form", "accepted", "items"])
pairs = ev[ev.symbol.isin(set(syms))][["cik", "symbol"]].drop_duplicates()
ev = ev[(ev.form == "8-K") & ev.symbol.isin(set(syms))].copy()
acc = pd.to_datetime(ev.accepted, utc=True).dt.tz_convert("America/New_York")
eday = acc.dt.normalize().dt.tz_localize(None).to_numpy().astype("datetime64[D]").astype(np.int64)
tod = (acc.dt.hour * 3600 + acc.dt.minute * 60 + acc.dt.second).to_numpy()
esj = np.searchsorted(syms, ev.symbol.to_numpy()).astype(np.int64)
items = ev["items"].astype(str).to_numpy().astype("U")
del ev, acc
i0 = np.searchsorted(daynum, eday, side="left")
on_sess = (i0 < nd) & (daynum[np.minimum(i0, nd - 1)] == eday)
late = tod > DECISION_SEC
sidx = np.where(on_sess & late, i0 + 1, i0)
in_cal = (eday >= daynum[0]) & (sidx < nd)
eff2 = 2 * eday + (late | ~on_sess).astype(np.int64)
N8 = np.zeros((nd, ns))
np.add.at(N8, (sidx[in_cal], esj[in_cal]), 1.0)
def flagm(code):
    Fm = np.zeros((nd, ns))
    sel = in_cal & (np.char.find(items, code) >= 0)
    Fm[sidx[sel], esj[sel]] = 1.0
    return Fm
F202, F701, F801 = flagm("2.02"), flagm("7.01"), flagm("8.01")
def wsum(M, k):
    cs = np.cumsum(M, axis=0)
    out = cs - sh(cs, k)
    out[:k] = cs[:k]
    return out
first_eff2 = np.full(ns, np.iinfo(np.int64).max)
np.minimum.at(first_eff2, esj, eff2)
COVW = first_eff2[None, :] <= 2 * daynum[:, None]
cov_r = COVW[DI, SJ]
EL = "8-K acceptance <= 15:40 ET of t (window after 15:40 ET of t-1); NaN if the name has no 8-K coverage at t (as base E)"
def eput(name, vals, definition, sign, where, lag=EL):
    put(name, np.where(cov_r, rows(vals) if np.ndim(vals) == 2 else vals, np.nan), "EVT", definition, sign, where, lag)
# PEAD: latest 2.02 reaction session (the session whose 15:40 window holds the filing) <= t
LASTRS = np.maximum.accumulate(np.where(F202 > 0, np.arange(nd)[:, None], -1), axis=0)
LRr = LASTRS[DI, SJ]
Kr = np.where(LRr >= 0, DI - LRr, 10 ** 6)
EARm = R1 - EW1[:, None]
ear_r = EARm[np.maximum(LRr, 0), SJ]
av_r = VZ[np.maximum(LRr, 0), SJ]
del EARm, LASTRS
for n in (1, 2, 3):
    eput(f"pead_ear{n}", np.where(Kr < n, ear_r, 0.0), f"abnormal return (r_1d - t2 EW mean) on the reaction session of an "
         f"item-2.02 8-K whose reaction session is within the last {n} session(s) (0 = today), else 0", "+ (PEAD day "
         f"{n})", "base ear_last (no recency gate); M-022 days_since_earn")
for n in (1, 2, 3):
    eput(f"pead_av{n}", np.where(Kr < n, av_r, 0.0), f"vol_z_1d on the reaction session of an item-2.02 8-K within the last "
         f"{n} session(s), else 0 (announcement-day abnormal volume)", "+ (high-attention earnings drift)", "none (new)")
del ear_r, av_r, Kr, LRr
PR = ((F701 + F801) > 0).astype(np.float64)
eput("pr_1d", PR, "1 if an 8-K with item 7.01 or 8.01 (press release / Reg FD) falls in today's window", "? (news)",
     "base f701_1d / f801_1d")
eput("pr_5d", (wsum(PR, 5) > 0).astype(np.float64), "1 if an item 7.01/8.01 8-K falls in the last 5 session windows", "?",
     "none (new)")
del PR
N83 = wsum(N8, 3)
big = np.where(np.isfinite(R1), (np.abs(R1) > 0.05).astype(np.float64), np.nan)
eput("bm_nonews", np.sign(R1) * big * (N83 == 0), "sign(r_1d) if |r_1d| > 5% and NO 8-K in the last 3 session windows, else "
     "0 (Chan 2003: no-news moves reverse)", "- (reversal of no-news moves)", "none (new)")
eput("bm_news", np.sign(R1) * big * (N83 > 0), "sign(r_1d) if |r_1d| > 5% and an 8-K in the last 3 session windows, else 0 "
     "(Chan 2003: news moves drift)", "+ (drift after news moves)", "none (new)")
del N83, big
# insider Form 4 (P/S), available at session t iff filing_date < calendar day of t
ins = pd.read_parquet(INSIDER, columns=["issuer_cik", "filing_date", "code", "value", "owner_cik"])
ins = ins[ins.code.isin(["P", "S"])].merge(pairs, left_on="issuer_cik", right_on="cik")
fday = pd.to_datetime(ins.filing_date).to_numpy().astype("datetime64[D]").astype(np.int64)
if TRUNC:
    keep_i = fday <= daynum[-1]
    ins, fday = ins[keep_i], fday[keep_i]
isj = np.searchsorted(syms, ins.symbol.to_numpy())
d0 = int(daynum[0]) - 400
nday = int(daynum[-1]) - d0 + 2
okd = (fday >= d0) & (fday < d0 + nday - 1)
ins, fday, isj = ins[okd], fday[okd], isj[okd]
sgn = np.where(ins.code.to_numpy() == "P", 1.0, -1.0) * ins.value.fillna(0).to_numpy(np.float64)
NET = np.zeros((nday, ns))
np.add.at(NET, (fday - d0, isj), sgn)
CS0 = np.vstack([np.zeros((1, ns)), np.cumsum(NET, axis=0)])
del NET
Tn = daynum - d0                                     # sum over days [T-w, T-1] = CS0[T] - CS0[T-w]
NET30 = CS0[Tn] - CS0[Tn - 30]
NET90 = CS0[Tn] - CS0[Tn - 90]
del CS0
isP = ins.code.to_numpy() == "P"
CP = np.zeros((nday, ns))
np.add.at(CP, (fday[isP] - d0, isj[isP]), 1.0)
CP0 = np.vstack([np.zeros((1, ns)), np.cumsum(CP, axis=0)])
del CP
Tm5 = daynum[np.maximum(np.arange(nd) - 5, 0)] - d0
BUY5 = (CP0[Tn] - CP0[Tm5]) > 0
del CP0
pb = pd.DataFrame({"j": isj[isP], "o": ins.owner_cik.to_numpy()[isP], "d": fday[isP] - d0}).drop_duplicates().sort_values(
    ["j", "o", "d"])
ACT = np.zeros((nday + 2, ns), np.int32)
jv, ov, dv_ = pb.j.to_numpy(), pb.o.to_numpy(), pb.d.to_numpy()
newgrp = np.r_[True, (jv[1:] != jv[:-1]) | (ov[1:] != ov[:-1])]
st_, en_ = dv_ + 1, dv_ + 30                         # active for decision days d+1 .. d+30
# merge overlapping intervals within (symbol, owner)
ms, me, mj = [], [], []
cs_, ce_, cj_ = None, None, None
for k in range(len(jv)):
    if newgrp[k] or st_[k] > ce_ + 1:
        if cs_ is not None:
            ms.append(cs_); me.append(ce_); mj.append(cj_)
        cs_, ce_, cj_ = st_[k], en_[k], jv[k]
    else:
        ce_ = max(ce_, en_[k])
if cs_ is not None:
    ms.append(cs_); me.append(ce_); mj.append(cj_)
ms, me, mj = np.array(ms, np.int64), np.minimum(np.array(me, np.int64), nday), np.array(mj, np.int64)
okm = ms < nday
np.add.at(ACT, (ms[okm], mj[okm]), 1)
np.add.at(ACT, (me[okm] + 1, mj[okm]), -1)
NB30 = np.cumsum(ACT, axis=0)[Tn].astype(np.float64)
del ACT
ins_r = cov_r                                       # point-in-time 8-K coverage; covered names without Form 4 records = 0
IL = ("Form 4 filing date < calendar day of t (same-day filings may be accepted until 22:00 ET); 0 if no filing; NaN if the "
      "name has no 8-K coverage at t")
def iput(name, vals, definition, sign, where):
    put(name, np.where(ins_r, rows(vals), np.nan), "EVT", definition, sign, where, IL)
dvs = np.where(DV20 > 0, DV20, np.nan)
iput("ins_net30", NET30 / dvs, "Form 4 open-market net buy value (P minus S) filed in the last 30 calendar days / dv20",
     "+ (insider buying)", "M-022 ins_net_90 (90-day version, same scaling)")
iput("ins_net90", NET90 / dvs, "Form 4 open-market net buy value (P minus S) filed in the last 90 calendar days / dv20", "+",
     "M-022 ins_net_90")
iput("ins_nbuy30", NB30, "number of distinct insiders (owner CIK) with an open-market purchase filed in the last 30 days",
     "+", "M-022 ins_nbuy_90 (count of purchases)")
iput("ins_cluster", (NB30 >= 3).astype(np.float64), "1 if >= 3 distinct insiders bought in the last 30 days (cluster buy)",
     "+ (Cohen-Malloy-Pomorski / cluster-buy literature)", "none (new)")
iput("ins_buy5", BUY5.astype(np.float64), "1 if any open-market purchase was filed in the last 5 sessions", "+", "none (new)")
del NET30, NET90, NB30, BUY5, ins, pb
K = 1 << 20
key = np.sort(esj * K + eff2)
T_ = daynum[DI].astype(np.int64)
ixk = np.searchsorted(key, SJ.astype(np.int64) * K + 2 * T_, side="right") - 1
okk = (ixk >= 0) & (key[np.maximum(ixk, 0)] // K == SJ)
eput("days_since_8k", np.where(okk, np.minimum(T_ - (key[np.maximum(ixk, 0)] % K) // 2, 400), np.nan),
     "calendar days since the latest 8-K of any item available at t (cap 400)", "? (news recency)", "base days_since_202 "
     "(earnings only)")
del key, ixk, okk
del N8, F701, F801, VZ
gc.collect()
log(f"EVT done ({len(COLS)} cols), rss {rss_gb():.2f} GB")

# ================================================================================================ CAL (date level)
CLG = "0 (exchange calendar, known in advance)"
cd = pd.DatetimeIndex(cal)
mon = cd.year * 12 + cd.month
nxt_m = np.r_[mon[1:], -1]
prv_m = np.r_[-1, mon[:-1]]
mend = (mon != nxt_m).astype(np.float64)
mend[-1] = 0.0
pos = np.zeros(nd)
for i in range(1, nd):
    pos[i] = 0 if mon[i] != prv_m[i] else pos[i - 1] + 1
put("tom", ((mend == 1) | (pos < 3)).astype(np.float64), "CAL", "turn of month: last session of the month or one of the "
    "first 3 sessions", "+ (Ariel / Lakonishok-Smidt turn-of-month)", "none (new)", CLG, kind="date")
put("mend", mend, "CAL", "last session of the month", "+", "none (new)", CLG, kind="date")
nxt_d = np.r_[cal[1:], cal[-1]].astype("datetime64[D]")
ph = (np.busday_count(cal.astype("datetime64[D]") + 1, nxt_d) > 0).astype(np.float64)
ph[-1] = 0.0
put("pre_hol", ph, "CAL", "session before an exchange holiday (a weekday is skipped before the next session)",
    "+ (pre-holiday effect)", "none (new)", CLG, kind="date")
third_fri = {}
for y, m in sorted(set(zip(cd.year, cd.month))):
    f1 = pd.Timestamp(y, m, 1)
    third_fri[(y, m)] = f1 + pd.Timedelta(days=(4 - f1.dayofweek) % 7 + 14)
opx = np.zeros(nd)
ser = pd.Series(np.arange(nd), index=cd)
for (y, m), tf in third_fri.items():
    c_ = ser[(cd.year == y) & (cd.month == m) & (cd <= tf)]
    if len(c_) and (TRUNC is None or tf <= cd[-1]):
        opx[c_.iloc[-1]] = 1.0
put("opex", opx, "CAL", "monthly option expiration session (3rd Friday, or the session before it if a holiday)",
    "? (pinning / OPEX week)", "none (new)", CLG, kind="date")
F2025 = (wsum(F202, 5) > 0)
mcov = T2W & COVW
put("earn_season", np.where(mcov, F2025, False).sum(1) / np.where(mcov.sum(1) > 0, mcov.sum(1), np.nan), "CAL",
    "share of covered t2 names with an item-2.02 8-K in the last 5 session windows (earnings-season intensity)",
    "? (Savor-Wilson earnings-season premium)", "none (new)", "8-K acceptance <= 15:40 ET of t", kind="date")
del F2025, mcov, F202, COVW
log(f"CAL done ({len(COLS)} cols)")

# ================================================================================================ MKT
KL = "0 (date level, t2 universe at t)"
IA = pd.Series(np.abs(EWI - np.r_[np.nan, EWI[:-1]])).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
for n, mp in ((50, 40), (200, 150)):
    put(f"idx_d{n}", (EWI - pd.Series(EWI).rolling(n, min_periods=mp).mean().to_numpy()) / IA, "MKT", f"t2 equal-weight "
        f"index distance to its SMA{n} in index-ATR14 units (|daily change| Wilder average)", "? (regime)", "none (new); "
        "base breadth_50/200 are the breadth versions", KL, kind="date")
put("mkt_rev1", np.sign(EW1)[:, None] * R1, "MKT", "sign(t2 EW r_1d) x r_1d: on up-market days ranks = r_1d, on down days = "
    "-r_1d (reversal conditional on market direction)", "? (reversal stronger after down days?)", "none (new)", ML)
EW5 = EWI / sh(EWI, 5) - 1
put("mkt_rev5", np.sign(EW5)[:, None] * R1, "MKT", "sign(t2 EW r_5d) x r_1d", "?", "none (new)", ML)
b50 = t2_mean(A50, cond=np.isfinite(A50))
put("breadth_thr", b50 - np.r_[np.full(5, np.nan), b50[:-5]], "MKT", "5-session change of breadth_50 (breadth thrust)",
    "+ (Zweig thrust)", "Cockpit home breadth (build_home.py wbreadth)", KL, kind="date")
vix_note = "missing"
try:
    mh = pd.read_parquet(VIXF)
    vx = mh[mh.symbol == "CBOE:VIX"].drop_duplicates("date").set_index("date").close.sort_index()
    vx.index = pd.DatetimeIndex(vx.index).normalize()
    vxa = vx.reindex(cd).ffill(limit=3).to_numpy(np.float64)
    vl1 = np.r_[np.nan, vxa[:-1]]
    put("vix_ch5", np.log(vl1 / np.r_[np.full(5, np.nan), vl1[:-5]]), "MKT", "log(VIX close t-1 / VIX close t-6) (5-session "
        "VIX change, lagged one session as the base vix_lag1)", "+ (fear spikes precede overnight rebounds)", "base vix_lag1",
        "1 session (close t-1)", kind="date")
    vix_note = "CBOE:VIX from macro_history.parquet, lagged one session"
except Exception as e:  # noqa: BLE001
    vix_note = f"VIX unavailable: {e}"
put("qqq_vs_ew5", (QQQ / sh(QQQ, 5) - 1) - EW5, "MKT", "QQQ r_5d minus the t2 EW index r_5d (growth vs broad market)", "?",
    "index proxy in sp500-dashboard ohlcv.parquet", KL, kind="date")
del A50, b50, EW5
log(f"MKT done ({len(COLS)} cols)")

ALIASES = {
    "rsl_ch21": "RS line 21-day change = (1+r_21d)/(1+EW r_21d) - 1: within a date the EW term is a constant, so its ranks "
                "equal r_21d (base) - not stored",
    "rs_1w / rs_1m / rs_3m / rs_6m": "return vs the market over 5/21/63/126 sessions: rank-identical within date to base "
                                     "r_5d / r_21d / r_63d / r_126d - not stored",
    "sec_rel5_rank": "rank of r_5d minus the sector median: rank-identical to base r_5d_vs_sec - not stored",
    "sec_r21_vs_mkt": "sector r_21d minus market r_21d: rank-identical within date to sec_r21 - not stored",
    "r_5d_across": "industry median r_5d = ind_r5 (Da-Liu-Schaumburg across part)",
    "n_up_21": "count of up days in 21 sessions = base up_share_21 x 21 - not stored",
    "earn_soon": "expected earnings tonight/tomorrow (anniversary rule) = base earn_tonight - not stored",
    "dow": "day of week = base R-block dow (reused in the CAL family for X7_CAL)",
}

# ================================================================================================ truncation test
if TRUNC:
    ref = pq.read_table(os.path.join(ROOT, "data", "dataset_v2_smoke.parquet"), filters=[("date", "=", pd.Timestamp(TRUNC))],
                        columns=["symbol"] + COLS).to_pandas()
    ref["symbol"] = ref.symbol.astype(str)
    mine = pd.DataFrame({c: np.load(os.path.join(TMPD, c + ".npy")) for c in COLS})
    mine["symbol"] = syms[SJ]
    mg = mine.merge(ref, on="symbol", suffixes=("_t", "_f"))
    res, bad = {}, []
    for c in COLS:
        a, b = mg[c + "_t"].to_numpy(np.float64), mg[c + "_f"].to_numpy(np.float64)
        nan_mis = int((np.isnan(a) != np.isnan(b)).sum())
        both = np.isfinite(a) & np.isfinite(b)
        mx = float(np.max(np.abs(a[both] - b[both]) / np.maximum(1.0, np.abs(b[both])))) if both.any() else 0.0
        res[c] = {"nan_mismatch": nan_mis, "max_rel_diff": mx, "n": int(both.sum())}
        if DICT[c]["block"] != "CAL" and (nan_mis > 0 or mx > 1e-5):
            bad.append(c)
    out = {"date": TRUNC, "rows": int(len(mg)), "features": res, "fail": bad, "pass": not bad,
           "note": "CAL features use the exchange calendar after t by design (next session / 3rd Friday) and are exempt"}
    json.dump(out, open(os.path.join(ROOT, "state", f"trunc_check_{TRUNC}.json"), "w"), indent=1)
    shutil.rmtree(TMPD, ignore_errors=True)
    log(f"truncation test {TRUNC}: rows {len(mg)}, failing features {bad if bad else 'none'} -> "
        f"state/trunc_check_{TRUNC}.json")
    sys.exit(0 if not bad else 2)

# ================================================================================================ join + write
del Cp, R5, R21, KM, C, R1, DV20, T2W
gc.collect()
COLS[:] = [c for b in ("SEC", "MA", "RS", "EVT", "ATT", "CAL", "MKT", "ON") for c in COLS if DICT[c]["block"] == b]
mm = {c: np.load(os.path.join(TMPD, c + ".npy"), mmap_mode="r") for c in COLS}
writer, pos_ = None, 0
for i in RGS:
    tb = pf.read_row_group(i)
    n = tb.num_rows
    for c in COLS:
        tb = tb.append_column(c, pa.array(np.asarray(mm[c][pos_:pos_ + n])))
    if writer is None:
        writer = pq.ParquetWriter(OUT + ".tmp", tb.schema, compression="zstd")
    writer.write_table(tb, row_group_size=262144)
    pos_ += n
writer.close()
assert pos_ == NR
os.replace(OUT + ".tmp", OUT)
log(f"wrote {OUT} ({os.path.getsize(OUT) / 1e9:.2f} GB): {NR:,} rows x {len(tb.schema)} cols, rss {rss_gb():.2f} GB")

# ================================================================================================ checks
checks, fail = {}, []
out_pf = pq.ParquetFile(OUT)
checks["row_count"] = {"base_rows_selected": NR, "v2_rows": out_pf.metadata.num_rows, "ok": out_pf.metadata.num_rows == NR}
kk = out_pf.read(columns=["date", "symbol"])
okkeys = bool((kk.column("date").to_numpy() == bdates[selr]).all() and
              (np.array(kk.column("symbol").combine_chunks().dictionary.to_pylist())[
                  kk.column("symbol").combine_chunks().indices.to_numpy()] == bsym_dict[bsym_codes][selr]).all())
checks["keys_identical"] = okkeys
del kk
if not checks["row_count"]["ok"] or not okkeys:
    fail.append("row count / keys")
# (1) raw-bar recompute (bars <= t only, single-symbol series on the session calendar) of 4 new features at 5 t2 rows
rng = np.random.default_rng(7)
yrs = pd.DatetimeIndex(cal[DI]).year
cand = np.flatnonzero(T2R & (yrs >= (2023 if SMOKE else 2017)))
pick = rng.choice(cand, 5, replace=False)
con = duckdb.connect()
rec = []
for i in pick:
    s, d = syms[SJ[i]], pd.Timestamp(cal[DI[i]])
    b = con.execute(f"SELECT date, open, high, low, close, volume FROM {src} WHERE symbol = ? AND padded = 0 AND date >= "
                    f"TIMESTAMP '{LOAD_START}' AND date <= ? ORDER BY date", [s, d]).df()
    b["date"] = pd.to_datetime(b.date)
    b = b.drop_duplicates("date", keep="last").set_index("date").reindex(pd.DatetimeIndex(cal[:DI[i] + 1]))
    c_, h_, l_, v_ = b.close, b.high, b.low, b.volume
    tr = np.fmax(h_ - l_, np.fmax((h_ - c_.shift(1)).abs(), (l_ - c_.shift(1)).abs()))
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    sma50 = c_.rolling(50, min_periods=40).mean()
    m20, sd20 = c_.rolling(20, min_periods=20).mean(), c_.rolling(20, min_periods=20).std(ddof=0)
    r1 = c_ / c_.shift(1) - 1
    last21 = r1.iloc[-21:]
    rc = {"d_sma50": float((c_.iloc[-1] - sma50.iloc[-1]) / atr.iloc[-1]),
          "bb_pctb": float((c_.iloc[-1] - (m20.iloc[-1] - 2 * sd20.iloc[-1])) / (4 * sd20.iloc[-1])),
          "max5": float(np.sort(last21.dropna().to_numpy())[-5:].mean()) if last21.notna().sum() >= 15 else float("nan"),
          "abvol3": float(v_.iloc[-3:].mean() / v_.iloc[-23:-3].mean() - 1)}
    ds = {k: float(np.load(os.path.join(TMPD, k + ".npy"), mmap_mode="r")[i]) for k in rc}
    okr = all((np.isnan(rc[k]) and np.isnan(ds[k])) or abs(rc[k] - ds[k]) <= 1e-4 * max(1.0, abs(rc[k])) for k in rc)
    rec.append({"symbol": s, "date": str(d.date()), "recomputed": rc, "dataset": ds, "ok": bool(okr)})
con.close()
checks["raw_bar_recompute"] = rec
if not all(r["ok"] for r in rec):
    fail.append("raw-bar recompute mismatch")
# (2) cross-sectional recompute on one random date from the base dataset's own columns (sector median, industry leaders)
dd = pd.Timestamp(cal[DI[rng.choice(cand)]])
bd = pq.read_table(BASE, filters=[("date", "=", dd)], columns=["symbol", "t2", "r_1d", "dv20"]).to_pandas()
bd["symbol"] = bd.symbol.astype(str)
bd["j"] = bd.symbol.map(sidx_map)
bd["sec"] = seccode[bd.j]
bd["ind"] = indcode[bd.j]
bd["known"] = is_known[bd.j]
kn = bd[(bd.t2 == 1) & bd.known & bd.r_1d.notna()]
sec_med = kn.groupby("sec").r_1d.agg(["median", "size"])
v2d = pq.read_table(OUT, filters=[("date", "=", dd)], columns=["symbol", "sec_r1", "ind_lead_r1"]).to_pandas()
v2d["symbol"] = v2d.symbol.astype(str)
mg = bd.merge(v2d, on="symbol")
mg["sec_ref"] = mg.sec.map(sec_med["median"].where(sec_med["size"] >= 5))
e_sec = float(np.nanmax(np.abs(mg.sec_r1 - mg.sec_ref)))
row = mg[(mg.t2 == 1) & mg.ind_lead_r1.notna()].sample(1, random_state=3).iloc[0]
grp = kn[(kn.ind == row.ind) & kn.dv20.notna()].sort_values("dv20", ascending=False)
grp = grp[grp.symbol != row.symbol].head(5)
lead_ref = float(grp.r_1d.median())
checks["xs_recompute"] = {"date": str(dd.date()), "sec_r1_max_abs_diff": e_sec, "lead_symbol": row.symbol,
                          "ind_lead_r1": float(row.ind_lead_r1), "ind_lead_r1_ref": lead_ref,
                          "ok": bool(e_sec < 1e-6 and abs(lead_ref - row.ind_lead_r1) < 1e-6)}
if not checks["xs_recompute"]["ok"]:
    fail.append("cross-sectional recompute mismatch")
# (3) NaN rates
nan_all, nan_t10 = {}, {}
for c in COLS:
    v = np.load(os.path.join(TMPD, c + ".npy"), mmap_mode="r")
    nan_all[c] = float(np.isnan(v).mean())
    nan_t10[c] = float(np.isnan(v[T10R]).mean())
    DICT[c]["nan_rate_all_rows"] = round(nan_all[c], 4)
    DICT[c]["nan_rate_t10_rows"] = round(nan_t10[c], 4)
allnan = [c for c in COLS if nan_all[c] == 1.0]
if allnan:
    fail.append(f"all-NaN columns {allnan}")
checks["all_nan_columns"] = allnan
checks["failed"] = fail
meta = {"built": time.strftime("%Y-%m-%d %H:%M"), "smoke": SMOKE, "rows": NR, "new_columns": COLS, "n_new": len(COLS),
        "total_columns": len(out_pf.schema_arrow), "blocks": {b: [c for c in COLS if DICT[c]["block"] == b] for b in
        ("SEC", "MA", "RS", "EVT", "ATT", "CAL", "MKT", "ON")},
        "date_level": [c for c in COLS if DICT[c]["kind"] == "date"], "aliases_not_stored": ALIASES,
        "unclassified_symbols": int((~is_known).sum()), "nan_rate_all_rows": nan_all, "nan_rate_t10_rows": nan_t10,
        "base_reproduction": {"t2_identical": chk_t2, "r_1d_identical": chk_r1}, "vix": vix_note, "checks": checks,
        "load_start": LOAD_START, "runtime_s": round(time.time() - t0, 1), "peak_rss_gb": round(rss_gb(), 2)}
json.dump(meta, open(METAF, "w"), indent=1, default=float)
json.dump({"_note": "M-023 v2 feature blocks; kind=xs is ranked within date over t2 by the harness, kind=date is used raw",
           "_aliases_not_stored": ALIASES, **DICT}, open(DICTF, "w"), indent=1)
shutil.rmtree(TMPD, ignore_errors=True)
log(f"checks: {json.dumps({k: (v if k != 'raw_bar_recompute' else [r['ok'] for r in v]) for k, v in checks.items()})}")
if fail:
    log(f"FAILED: {fail}")
    sys.exit(2)
if not SMOKE:
    open(os.path.join(ROOT, "state", "DATASET_V2_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M") + "\n")
log(f"done: {len(COLS)} new columns, peak rss {rss_gb():.2f} GB, {time.time() - t0:.0f}s")
