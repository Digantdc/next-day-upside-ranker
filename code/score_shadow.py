#!/usr/bin/env python3
"""M-023 SHADOW scorer — the production-time paper run of the frozen 3-seed X6.  SHADOW — NOT FIT — no orders.

VAL_M-023_v1 rated M-023 NOT FIT (Use A and Use B); VAL §7.1 permits only shadow scoring at the production time,
recording the decision-time inputs (here) and the official auction prints (code/settle_shadow.py). Nothing here places,
stages or sizes an order; the outputs are files.

Run time: 15:35 ET (launchd 03:35 SGT on EDT / 04:35 SGT on EST, both scheduled; the guard below keeps the one that
falls inside 15:20-15:52 ET). NYSE MOC cut-off is 15:50 ET.
Inputs : sp500-dashboard/data/ohlcv.parquet (read-only; US names = no '.' suffix; the last 320 sessions before day t,
         and the last one must be the previous NYSE session) + the day-t partial bar of every US name from ONE POST to
         https://scanner.tradingview.com/america/scan (flat-rate, anonymous, ~15-min delayed; request shape, headers
         and bar parsing copied from sp500-dashboard/pipeline/fetch_today_tv.py + tv_source.py; fallback = its
         400-ticker chunks with 0.5 s pauses). Tickers from sp500-dashboard/data/tv_symbol_map.json (read-only).
Universe: SPEC §3 - t2 = dv20 >= $2M & close >= $1 & >= 120 prior sessions; t10 = dv20 >= $10M & close >= $5; dv20 =
         median dollar volume of the 20 COMPLETED sessions (history), close = the snapshot; ex-ETF (universe.csv).
Outputs: results/shadow/snap_<date>.parquet (every t2 name), picks_<date>.json, latest_picks.md, state/shadow_last.json.

Usage:
  python3 code/score_shadow.py                         live run (refuses outside 15:20-15:52 ET on a NYSE session)
  python3 code/score_shadow.py --force                 live run now, whatever the clock (manual test)
  python3 code/score_shadow.py --dry-run --asof DATE   no network: the official bar of DATE from ohlcv.parquet stands in
                                                       for the snapshot; outputs go to results/shadow/dryrun/ (dry_run=true)
"""
import argparse, datetime as dt, hashlib, json, os, socket, ssl, sys, time, traceback
import urllib.error, urllib.request
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_m023 as FM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TV = os.path.dirname(ROOT)
COCKPIT = os.path.join(TV, "sp500-dashboard")
OHLCV = os.path.join(COCKPIT, "data", "ohlcv.parquet")
UNIV = os.path.join(COCKPIT, "data", "universe.csv")
TVMAP = os.path.join(COCKPIT, "data", "tv_symbol_map.json")
MODELS = os.path.join(ROOT, "models")
SHADOW = os.path.join(ROOT, "results", "shadow")
DRYDIR = os.path.join(SHADOW, "dryrun")
STATUS = os.path.join(ROOT, "state", "shadow_last.json")
NY, UTC = ZoneInfo("America/New_York"), dt.timezone.utc
SHADOW_LINE = "SHADOW — NOT FIT — no orders"
HIST_SESSIONS = 320
WIN_START, WIN_END = dt.time(15, 20), dt.time(15, 52)
SCAN_URL = "https://scanner.tradingview.com/america/scan"
SCAN_COLS = ("name", "close", "open", "high", "low", "volume", "update_mode", "time", "timezone", "current_session")
BATCH, PAUSE, RETRIES, BACKOFF = 400, 0.5, 3, (2, 6)         # fetch_today_tv / tv_source throttling
MIN_SNAPSHOT_COVERAGE = 0.80                                  # names with a day-t bar / names in the last session
TOPN_X6, TOPN_B = 20, 10
# NYSE full-day holidays and 13:00 ET early closes (official schedules; extend before 2028 - the guard warns)
NYSE_HOLIDAYS = {dt.date(*d) for d in (
    (2026, 1, 1), (2026, 1, 19), (2026, 2, 16), (2026, 4, 3), (2026, 5, 25), (2026, 6, 19), (2026, 7, 3), (2026, 9, 7),
    (2026, 11, 26), (2026, 12, 25),
    (2027, 1, 1), (2027, 1, 18), (2027, 2, 15), (2027, 3, 26), (2027, 5, 31), (2027, 6, 18), (2027, 7, 5), (2027, 9, 6),
    (2027, 11, 25), (2027, 12, 24))}
NYSE_EARLY_CLOSE = {dt.date(2026, 11, 27), dt.date(2026, 12, 24), dt.date(2027, 11, 26)}
CAL_LAST_YEAR = 2027
T0 = time.time()


def log(m):
    print(f"[{dt.datetime.now(UTC).astimezone(NY).strftime('%Y-%m-%d %H:%M:%S ET')} +{time.time() - T0:5.1f}s] {m}",
          flush=True)


# ------------------------------------------------------------------------------------------------ calendar / guard
def is_session(d):
    d = pd.Timestamp(d).date()
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def prev_session(d):
    d = pd.Timestamp(d).date() - dt.timedelta(days=1)
    while not is_session(d):
        d -= dt.timedelta(days=1)
    return d


def next_session(d):
    d = pd.Timestamp(d).date() + dt.timedelta(days=1)
    while not is_session(d):
        d += dt.timedelta(days=1)
    return d


def in_window(now_utc):
    """True when New York wall-clock time is 15:20-15:52 (inclusive) on a NYSE session day. DST-safe: the conversion
    uses the tz database, so 19:35 UTC (EDT) and 20:35 UTC (EST) are both 15:35 ET."""
    et = now_utc.astimezone(NY)
    return is_session(et.date()) and WIN_START <= et.time().replace(second=0, microsecond=0) <= WIN_END


# ------------------------------------------------------------------------------------------------ models
def load_models():
    import xgboost as xgb
    man = json.load(open(os.path.join(MODELS, "manifest.json")))
    assert man["features"] == FM.SA_FEATS, "manifest feature order != features_m023.SA_FEATS"
    boosters = []
    for k, info in man["seed_models"].items():
        b = xgb.Booster()
        b.load_model(os.path.join(MODELS, info["file"]))
        assert b.num_boosted_rounds() == info["best_iteration"] + 1, (k, b.num_boosted_rounds())
        boosters.append(b)
    return boosters, man


def score_matrix(X, boosters):
    """Per-seed raw predictions (rows of X = ranked S+A inputs, float32) and their mean (the X6 score)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    per = [b.inplace_predict(X).astype(np.float64) for b in boosters]
    return np.mean(per, axis=0), per


# ------------------------------------------------------------------------------------------------ inputs
def load_universe():
    uni = pd.read_csv(UNIV, dtype=str).fillna("")
    us = uni[uni.region == "US"]
    etf = set(us[(us.sector == "ETF") | us.lists.str.contains("ETF", case=False)].symbol)
    sector = {s: (v if v else "Unknown") for s, v in zip(us.symbol, us.sector)}
    return etf, sector, us.set_index("symbol")


def _con():
    import duckdb
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    return con


def _us_where(etf, con):
    con.execute("CREATE TEMP TABLE IF NOT EXISTS excl(symbol VARCHAR)")
    con.execute("DELETE FROM excl")
    if etf:
        con.executemany("INSERT INTO excl VALUES (?)", [(s,) for s in sorted(etf)])
    return "strpos(symbol, '.') = 0 AND left(symbol, 1) <> '^' AND symbol NOT IN (SELECT symbol FROM excl)"


def load_history(t, etf, n_sessions=HIST_SESSIONS):
    """US bars of the last n_sessions calendar sessions before t (stray dates dropped, as the builder) + hist_base."""
    con = _con()
    where = _us_where(etf, con)
    src = f"read_parquet('{OHLCV}')"
    tq = f"TIMESTAMP '{pd.Timestamp(t).date()}'"
    cnt = con.execute(f"SELECT date, count(*) AS n FROM {src} WHERE {where} AND date < {tq} AND date >= {tq} - "
                      f"INTERVAL 700 DAY GROUP BY 1 ORDER BY 1").df()
    keep = FM.stray_keep(cnt.n.to_numpy())
    cal = cnt.date[keep].to_numpy()
    if len(cal) < n_sessions:
        raise RuntimeError(f"only {len(cal)} sessions of US history before {pd.Timestamp(t).date()}")
    w0 = pd.Timestamp(cal[-n_sessions])
    wq = f"TIMESTAMP '{w0.date()}'"
    df = con.execute(f"SELECT symbol, date, open, high, low, close, volume FROM {src} WHERE {where} AND date >= {wq} "
                     f"AND date < {tq}").df()
    pre = con.execute(f"SELECT symbol, count(*) AS n FROM {src} WHERE {where} AND date < {wq} AND open > 0 AND high > 0 "
                      f"AND low > 0 AND close > 0 GROUP BY 1").df()
    con.close()
    base = dict(zip(pre.symbol, pre.n.astype(float)))
    off = json.load(open(os.path.join(MODELS, "hist_offset.json")))["delta"]
    syms = set(df.symbol)
    base = {s: base.get(s, 0.0) + float(off.get(s, 0)) for s in syms}
    return df, base, {"window_first": str(w0.date()), "last": str(pd.Timestamp(cal[-1]).date()), "sessions": int(n_sessions),
                      "names": int(len(syms)), "stray_dates_dropped": int((~keep).sum())}


def official_bars(t, etf):
    con = _con()
    where = _us_where(etf, con)
    df = con.execute(f"SELECT symbol, date, open, high, low, close, volume FROM read_parquet('{OHLCV}') WHERE {where} "
                     f"AND date = TIMESTAMP '{pd.Timestamp(t).date()}'").df()
    con.close()
    return df


def _scan(tickers, timeout=25):
    """tv_source.scan copied (request shape, headers, certifi TLS, transport retries) with the america endpoint."""
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    body = json.dumps({"symbols": {"tickers": list(tickers)}, "columns": list(SCAN_COLS)}).encode()
    req = urllib.request.Request(SCAN_URL, data=body, headers={"Content-Type": "application/json",
                                                              "User-Agent": "Mozilla/5.0"})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                payload = json.load(resp)
            break
        except (urllib.error.URLError, socket.gaierror, socket.timeout, ConnectionError, TimeoutError) as e:
            if attempt == RETRIES - 1:
                raise
            wait = BACKOFF[min(attempt, len(BACKOFF) - 1)]
            log(f"TV scanner {type(e).__name__} ({e}) - retry {attempt + 2}/{RETRIES} in {wait}s")
            time.sleep(wait)
    return {row["s"]: dict(zip(SCAN_COLS, row["d"])) for row in payload.get("data", [])}


def parse_bar(d):
    """fetch_today_tv._bar for the current session (k = 0): session date in the exchange zone, missing O/H/L -> close,
    missing volume -> 0. None when the row has no usable close/time."""
    c, t = d.get("close"), d.get("time")
    if not isinstance(c, (int, float)) or not isinstance(t, (int, float)) or t <= 0:
        return None
    tz = d.get("timezone") or "America/New_York"
    try:
        z = ZoneInfo(tz)
    except Exception:  # noqa: BLE001
        z = NY
    v = d.get("volume")
    return {"session_date": dt.datetime.fromtimestamp(t, z).date(), "open": float(d.get("open") or c),
            "high": float(d.get("high") or c), "low": float(d.get("low") or c), "close": float(c),
            "volume": float(v) if isinstance(v, (int, float)) else 0.0, "bar_time": int(t),
            "update_mode": str(d.get("update_mode") or ""), "current_session": str(d.get("current_session") or "")}


def fetch_snapshot(symbols, t):
    """Day-t partial bars for `symbols` (yfinance-style names) from ONE america/scan POST (400-chunk fallback)."""
    mp = json.load(open(TVMAP))["map"]
    tick = {s: mp[s] for s in symbols if s in mp}
    inv = {v: k for k, v in tick.items()}
    t_req = dt.datetime.now(UTC)
    res, mode = {}, "single"
    try:
        res = _scan(list(inv))
        if len(res) < 0.5 * len(inv):
            raise RuntimeError(f"single request returned {len(res)}/{len(inv)} rows")
    except Exception as e:  # noqa: BLE001 - fall back to the fetcher's chunking
        log(f"single scanner request failed ({type(e).__name__}: {e}); chunks of {BATCH}")
        mode, res = "chunked", {}
        tl = list(inv)
        for i in range(0, len(tl), BATCH):
            res.update(_scan(tl[i:i + BATCH]))
            time.sleep(PAUSE)
    t_resp = dt.datetime.now(UTC)
    rows, stale, bad = [], 0, 0
    for tkr, d in res.items():
        b = parse_bar(d)
        if b is None:
            bad += 1
            continue
        if b["session_date"] != pd.Timestamp(t).date():
            stale += 1
            continue
        rows.append({"symbol": inv[tkr], "tv_ticker": tkr, "date": pd.Timestamp(t), **b})
    snap = pd.DataFrame(rows)
    um = snap.update_mode.value_counts().to_dict() if len(snap) else {}
    cs = snap.current_session.value_counts().to_dict() if len(snap) else {}
    meta = {"requested_utc": t_req.isoformat(timespec="seconds"), "received_utc": t_resp.isoformat(timespec="seconds"),
            "mode": mode, "tickers_requested": len(inv), "symbols_unmapped": len(symbols) - len(tick),
            "rows_returned": len(res), "rows_dated_t": len(snap), "rows_other_date": stale, "rows_unusable": bad,
            "update_mode": um, "current_session": cs}
    return snap, meta


def feed_delay_s(update_mode):
    if update_mode == "streaming":
        return 0
    import re
    m = re.search(r"(\d+)$", str(update_mode or ""))
    return int(m.group(1)) if m else 1200


# ------------------------------------------------------------------------------------------------ core
def tie_key(sym, date):
    return int(hashlib.md5(f"{sym}|{pd.Timestamp(date).date()}".encode()).hexdigest()[:12], 16)


def top_n(frame, col, n, pool="t10"):
    """Raw-score top-n among `pool` rows with a finite score; ties broken by a fixed hash of (symbol, date)."""
    f = frame[frame[pool] & np.isfinite(frame[col])].copy()
    f["_tk"] = [tie_key(s, d) for s, d in zip(f.symbol, f.date)]
    f = f.sort_values([col, "_tk"], ascending=[False, True]).head(n)
    return f.drop(columns="_tk")


def build_day(t, snapshot=None, boosters=None, check_prev=True):
    """History (< t) + the day-t bar (snapshot frame, or the official ohlcv.parquet bar when snapshot is None) ->
    features, decision-time universe, ranks, X6 and benchmark scores for every t2 name."""
    t = pd.Timestamp(t).normalize()
    etf, sector_map, uni = load_universe()
    hist, base, hmeta = load_history(t, etf)
    if check_prev and pd.Timestamp(hmeta["last"]).date() != prev_session(t):
        raise DataError(f"ABORT: ohlcv.parquet last US session {hmeta['last']} != previous NYSE session "
                        f"{prev_session(t)} (Cockpit close job not finished or failed?) - no picks")
    if snapshot is None:
        bar = official_bars(t, etf)
        src = "official ohlcv.parquet bar (dry-run / close re-score)"
    else:
        bar = snapshot[["symbol", "date", "open", "high", "low", "close", "volume"]]
        src = "TradingView america/scan snapshot"
    if bar.empty:
        raise DataError(f"ABORT: no day-{t.date()} bars ({src})")
    long = pd.concat([hist, bar], ignore_index=True)
    P = FM.make_panel(long, sector_map, base)
    if P.cal[-1] != np.datetime64(t):
        raise DataError(f"ABORT: day t {t.date()} is not the last panel session ({str(P.cal[-1])[:10]})")
    # decision-time universe (SPEC §3): dv20 over the 20 COMPLETED sessions, close of day t, >= 120 prior sessions
    with np.errstate(invalid="ignore"):
        DV20 = FM.roll(P.C * P.V, 20, "median", 15)
        dv20_hist = DV20[-2]
        hist_t = P.hist_base + np.isfinite(P.C).sum(0)
        c_t = P.C[-1]
        present = np.isfinite(c_t)
        t2 = present & (dv20_hist >= 2e6) & (c_t >= 1.0) & (hist_t >= FM.MIN_PRIOR + 1)
        t10 = present & (dv20_hist >= 10e6) & (c_t >= 5.0) & (hist_t >= FM.MIN_PRIOR + 1)
    fr = FM.compute_sa(P, t2_override=t2, t10_override=t10)
    jmap = dict(zip(P.syms, range(len(P.syms))))
    jj = fr.symbol.map(jmap).to_numpy()
    fr["dv20_hist"] = dv20_hist[jj].astype(np.float32)
    fr["prev_close"] = P.C[-2][jj]
    fr["bar_close"] = P.C[-1][jj]                               # float64 day-t close (snapshot or official)
    fr = fr[fr.t2].reset_index(drop=True)
    if len(fr) < 500:
        raise DataError(f"ABORT: only {len(fr)} t2 names on {t.date()}")
    X = FM.rank_within_date(fr)
    if boosters is None:
        boosters, _ = load_models()
    x6, per = score_matrix(X, boosters)
    fr["x6"] = x6
    for k, p in enumerate(per, 1):
        fr[f"x6_s{k}"] = p
    fr["x6_pct_t2"] = pd.Series(x6).rank(method="average", pct=True).to_numpy()
    fr["x6_rank_t2"] = pd.Series(-x6).rank(method="first").to_numpy().astype(int)
    t10m = fr.t10.to_numpy(bool)
    rk = np.full(len(fr), np.nan)
    rk[t10m] = pd.Series(-x6[t10m]).rank(method="first").to_numpy()
    fr["x6_rank_t10"] = rk
    g = lambda c: fr[c].to_numpy(np.float64)                    # noqa: E731
    fr["b3"] = -g("clv_1d")
    fr["b4"] = g("r_12_1")
    m6 = t10m & np.isfinite(g("r_5d")) & np.isfinite(g("atr_pct14"))
    b6 = np.full(len(fr), np.nan)
    b6[m6] = (pd.Series(-g("r_5d")[m6]).rank(method="average", pct=True).to_numpy()
              + pd.Series(g("atr_pct14")[m6]).rank(method="average", pct=True).to_numpy()) / 2
    fr["b6"] = b6
    ed = pd.to_datetime(uni["earnings_date"].reindex(fr.symbol).to_numpy(), errors="coerce")
    lo, hi = pd.Timestamp(prev_session(t)), pd.Timestamp(next_session(t))
    fr["earnings_date"] = ed
    fr["earn_est"] = uni["earn_est"].reindex(fr.symbol).fillna("").to_numpy() == "1" if "earn_est" in uni else False
    fr["earn_flag"] = (ed >= lo) & (ed <= hi)
    meta = {"date": str(t.date()), "bar_source": src, "history": hmeta, "n_t2": int(len(fr)), "n_t10": int(t10m.sum()),
            "n_day_t_bars": int(present.sum()), "x6_seed_rank_rho_t2": {
                f"s{a + 1}~s{b + 1}": float(pd.Series(per[a]).corr(pd.Series(per[b]), method="spearman"))
                for a in range(3) for b in range(a + 1, 3)}}
    return {"frame": fr, "meta": meta}


class DataError(RuntimeError):
    pass


def price_bucket(p):
    return "<$5" if p < 5 else "$5-10" if p < 10 else "$10-20" if p < 20 else "$20-50" if p < 50 else "$50+"


def pick_rows(sel, col):
    out = []
    for i, r in enumerate(sel.itertuples(index=False), 1):
        out.append({"rank": i, "symbol": r.symbol, "score": round(float(getattr(r, col)), 6),
                    "snapshot_price": round(float(r.close), 4), "atr_pct": round(float(r.atr_pct14) * 100, 2),
                    "dv20_musd": round(float(r.dv20_hist) / 1e6, 1), "price_bucket": price_bucket(float(r.close)),
                    "r_1d_pct": round(float(r.r_1d) * 100, 2), "sector": r.sector,
                    "earnings_flag": bool(r.earn_flag),
                    "earnings_date": None if pd.isna(r.earnings_date) else str(pd.Timestamp(r.earnings_date).date())})
    return out


def write_outputs(res, out_dir, dry_run, decision_utc, snap_meta, man, runtime_s):
    fr, meta = res["frame"], res["meta"]
    d = meta["date"]
    os.makedirs(out_dir, exist_ok=True)
    fr = fr.copy()
    fr["dry_run"] = dry_run
    fr["decision_utc"] = decision_utc.isoformat(timespec="seconds")
    snap_path = os.path.join(out_dir, f"snap_{d}.parquet")
    fr.to_parquet(snap_path + ".tmp", index=False)
    os.replace(snap_path + ".tmp", snap_path)
    # Corporate-action guard (added 2026-10-07 after the 2026-10-06 session: CTVA's unadjusted spin-off day,
    # 77.65 -> 12.57, gave ATR14 40.7% and made it the #1 pick). A single-session |move| > 50% inside the
    # 21-session feature window marks the name ca_suspect; suspects are scored but never selected.
    fr["ca_suspect"] = ((fr["max_ret_21"] > 0.5) | (fr["min_ret_21"] < -0.5)).fillna(False).astype(bool)
    pool = fr[~fr["ca_suspect"]]
    x6 = top_n(pool, "x6", TOPN_X6)
    books = {k: top_n(pool, k, TOPN_B) for k in ("b3", "b4", "b6")}
    et = decision_utc.astimezone(NY)
    if snap_meta:
        modal = max(snap_meta["update_mode"], key=snap_meta["update_mode"].get) if snap_meta["update_mode"] else ""
        asof = (dt.datetime.fromisoformat(snap_meta["requested_utc"]) - dt.timedelta(seconds=feed_delay_s(modal)))
        data_asof = asof.astimezone(NY).isoformat(timespec="minutes")
        market_open = snap_meta["current_session"].get("market", 0) >= 0.5 * max(1, snap_meta["rows_dated_t"])
    else:
        data_asof, market_open = f"{d}T16:00 official close (dry run)", None
    picks = {
        "model": "M-023 X6 next-day upside ranker (3-seed XGBoost on S+A ranks)", "status": SHADOW_LINE,
        "line": SHADOW_LINE, "dry_run": dry_run, "date": d,
        "decision_ts_utc": decision_utc.isoformat(timespec="seconds"), "decision_ts_et": et.isoformat(timespec="seconds"),
        "data_as_of_et": data_asof, "market_open_at_decision": market_open,
        "early_close_day": pd.Timestamp(d).date() in NYSE_EARLY_CLOSE,
        "execution_if_it_were_live": "MOC buy in the day-t closing auction, MOO sell at the next open - NOT DONE (shadow)",
        "universe": {"t2": meta["n_t2"], "t10": meta["n_t10"], "day_t_bars": meta["n_day_t_bars"],
                     "rule": "t2 dv20>=$2M & close>=$1; t10 dv20>=$10M & close>=$5; dv20 = median of the 20 completed "
                             "sessions; >=120 prior sessions; ex-ETF"},
        "history": meta["history"], "snapshot": snap_meta, "bar_source": meta["bar_source"],
        "x6_top20": pick_rows(x6, "x6"),
        "b3_top10": pick_rows(books["b3"], "b3"), "b4_top10": pick_rows(books["b4"], "b4"),
        "b6_top10": pick_rows(books["b6"], "b6"),
        "benchmarks": {"b3": "-clv_1d", "b4": "r_12_1 (12-1 momentum)", "b6": "compB = mean t10 pct rank(-r_5d, atr_pct14)"},
        "flags": {"earnings_rule": "universe.csv earnings_date within [previous session, next session] of t"
                                    + ("" if not dry_run else " - DRY RUN: universe.csv as of the run time, not point-in-time"),
                  "x6_top20_with_earnings_flag": [r["symbol"] for r in pick_rows(x6, "x6") if r["earnings_flag"]],
                  "x6_top20_abs_r1d_gt_25pct": x6.symbol[np.abs(x6.r_1d) > 0.25].tolist(),
                  "ca_suspect_excluded": fr.symbol[fr["ca_suspect"] & fr["t10"]].tolist()},
        "x6_seed_rank_rho_t2": meta["x6_seed_rank_rho_t2"],
        "models": {"manifest_created": man.get("created"), "best_iterations": [v["best_iteration"] for v in man["seed_models"].values()],
                   "dataset_md5": man["dataset"]["md5"]},
        "snap_file": os.path.relpath(snap_path, ROOT), "runtime_s": runtime_s,
    }
    pj = os.path.join(out_dir, f"picks_{d}.json")
    try:  # stable CSV for the Model Hub (card outputs.source)
        _top = picks.get("x6_top20") or picks.get("top20") or picks.get("picks") or []
        _rows = []
        for _r in _top:
            _rows.append({"rank": _r.get("rank"), "symbol": _r.get("symbol"), "score": _r.get("score"),
                          "snapshot_price": _r.get("snapshot_price", _r.get("price")), "atr_pct": _r.get("atr_pct", _r.get("atr_pct14")),
                          "dv20_musd": _r.get("dv20_musd", _r.get("dv20")), "earnings_flag": _r.get("earnings_flag", _r.get("earnings"))})
        pd.DataFrame(_rows).to_csv(os.path.join(out_dir, "picks_latest.csv"), index=False)
    except Exception as _e:
        print("WARN picks_latest.csv not written:", _e)
    json.dump(picks, open(pj + ".tmp", "w"), indent=1, default=str)
    os.replace(pj + ".tmp", pj)
    L = [f"# M-023 shadow picks — {d}", "", f"**{SHADOW_LINE}.** Paper list from a model rated NOT FIT (VAL_M-023_v1); "
         "nobody should trade it." + (" DRY RUN (official bar stands in for the snapshot)." if dry_run else ""), "",
         f"- Decision: {picks['decision_ts_et']} ET ({picks['decision_ts_utc']} UTC); data as of {data_asof}",
         f"- Universe: t2 {meta['n_t2']} names, t10 {meta['n_t10']}; history {meta['history']['window_first']}.."
         f"{meta['history']['last']} ({meta['history']['sessions']} sessions); bar source: {meta['bar_source']}",
         "", "## X6 top-20 (raw score; would-be MOC entry today, MOO exit next open)", "",
         "| # | symbol | score | price | ATR% | dv20 $M | bucket | r_1d % | earnings |", "|---|---|---|---|---|---|---|---|---|"]
    for r in picks["x6_top20"]:
        L.append(f"| {r['rank']} | {r['symbol']} | {r['score']:+.5f} | {r['snapshot_price']:.2f} | {r['atr_pct']:.1f} | "
                 f"{r['dv20_musd']:.0f} | {r['price_bucket']} | {r['r_1d_pct']:+.1f} | "
                 f"{('YES ' + (r['earnings_date'] or '')) if r['earnings_flag'] else ''} |")
    L += ["", "## Benchmarks (top-10)", ""]
    for k, nm in (("b3", "B3 −clv_1d"), ("b4", "B4 12-1 momentum"), ("b6", "B6 compB")):
        L.append(f"- {nm}: " + ", ".join(r["symbol"] for r in picks[f"{k}_top10"]))
    L += ["", "Settlement (official close t, open t+1) is written by code/settle_shadow.py to results/shadow/ledger.parquet."]
    md = os.path.join(out_dir, "latest_picks.md")
    open(md + ".tmp", "w").write("\n".join(L) + "\n")
    os.replace(md + ".tmp", md)
    return picks, snap_path, pj


def write_status(**kw):
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    kw["ts_utc"] = dt.datetime.now(UTC).isoformat(timespec="seconds")
    json.dump(kw, open(STATUS + ".tmp", "w"), indent=1, default=str)
    os.replace(STATUS + ".tmp", STATUS)


def main(argv=None):
    ap = argparse.ArgumentParser(description="M-023 shadow scorer (NOT FIT - paper only, no orders)")
    ap.add_argument("--force", action="store_true", help="live run whatever the clock")
    ap.add_argument("--dry-run", action="store_true", help="no network; official bar of --asof stands in for the snapshot")
    ap.add_argument("--asof", default=None, help="day t for --dry-run (YYYY-MM-DD)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    now = dt.datetime.now(UTC)
    if a.asof and not a.dry_run:
        ap.error("--asof is only valid with --dry-run")
    if a.dry_run and not a.asof:
        ap.error("--dry-run needs --asof")
    if not (a.dry_run or a.force) and not in_window(now):
        et = now.astimezone(NY)
        log(f"skip: {et:%a %H:%M} ET is outside 15:20-15:52 ET on a NYSE session (the other launchd slot covers the "
            f"DST case)")
        write_status(status="skip", reason="outside window", now_et=et.isoformat(timespec="minutes"))
        return 0
    t = pd.Timestamp(a.asof) if a.dry_run else pd.Timestamp(now.astimezone(NY).date())
    if t.year > CAL_LAST_YEAR:
        log(f"WARNING: NYSE holiday table ends {CAL_LAST_YEAR}; extend NYSE_HOLIDAYS")
    out_dir = a.out_dir or (DRYDIR if a.dry_run else SHADOW)
    log(f"M-023 shadow {'DRY RUN ' if a.dry_run else ''}for {t.date()} -> {os.path.relpath(out_dir, ROOT)} ({SHADOW_LINE})")
    try:
        if not is_session(t):
            raise DataError(f"ABORT: {t.date()} is not a NYSE session")
        boosters, man = load_models()
        snap, smeta = None, None
        if not a.dry_run:
            etf, _, _ = load_universe()
            last = history_last_date(etf)
            if last != prev_session(t):                         # cheap check before touching the network
                raise DataError(f"ABORT: ohlcv.parquet last US session {last} != previous NYSE session {prev_session(t)} "
                                f"(Cockpit close job not finished or failed?) - no picks")
            hist_names = official_last_names(prev_session(t), etf)
            snap, smeta = fetch_snapshot(hist_names, t)
            cov = smeta["rows_dated_t"] / max(1, len(hist_names))
            smeta["coverage_vs_last_session"] = round(cov, 4)
            log(f"snapshot: {smeta['rows_dated_t']}/{len(hist_names)} names dated {t.date()} ({cov:.0%}), "
                f"{smeta['mode']}, modes {smeta['update_mode']}, sessions {smeta['current_session']}")
            if cov < MIN_SNAPSHOT_COVERAGE:
                raise DataError(f"ABORT: snapshot covers {cov:.0%} of the last session's names (< "
                                f"{MIN_SNAPSHOT_COVERAGE:.0%}); not a full trading day or a scanner fault")
        res = build_day(t, snapshot=snap, boosters=boosters)
        if snap is not None:
            sm = snap.set_index("symbol")
            fr = res["frame"]
            for c in ("open", "high", "low", "volume", "bar_time", "update_mode", "current_session", "tv_ticker"):
                fr["snap_" + c] = sm[c].reindex(fr.symbol).to_numpy()
            fr["snap_close"] = fr["bar_close"]
        else:
            fr = res["frame"]
            for c in ("open", "high", "low", "volume"):
                fr["snap_" + c] = np.nan
            fr["snap_close"] = fr["bar_close"]
            fr["snap_update_mode"] = "official_bar_dry_run"
        runtime = round(time.time() - T0, 1)
        picks, sp, pj = write_outputs(res, out_dir, a.dry_run, now, smeta, man, runtime)
        top5 = [r["symbol"] for r in picks["x6_top20"][:5]]
        log(f"X6 top-5: {', '.join(top5)} | t2 {res['meta']['n_t2']}, t10 {res['meta']['n_t10']} | -> "
            f"{os.path.relpath(pj, ROOT)} ({runtime}s)")
        write_status(status="ok", date=str(t.date()), dry_run=a.dry_run, top5=top5, picks=os.path.relpath(pj, ROOT),
                     runtime_s=runtime)
        return 0
    except DataError as e:
        log(str(e))
        write_status(status="abort", date=str(t.date()), dry_run=a.dry_run, reason=str(e))
        return 2
    except Exception as e:  # noqa: BLE001
        log(f"ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}")
        write_status(status="error", date=str(t.date()), dry_run=a.dry_run, reason=f"{type(e).__name__}: {e}")
        return 1


def history_last_date(etf):
    con = _con()
    where = _us_where(etf, con)
    d = con.execute(f"SELECT max(date) FROM read_parquet('{OHLCV}') WHERE {where}").fetchone()[0]
    con.close()
    return pd.Timestamp(d).date()


def official_last_names(d, etf):
    """US names with an official bar on session d (the snapshot's request list)."""
    return official_bars(d, etf).symbol.tolist()


if __name__ == "__main__":
    sys.exit(main())
