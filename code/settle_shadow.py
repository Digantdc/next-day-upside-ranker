#!/usr/bin/env python3
"""M-023 SHADOW settlement + monitor (07:45 SGT, after the Cockpit close job wrote the official bars).
SHADOW — NOT FIT — no orders: every fill below is a PAPER fill at an official print, nothing is traded.

For each unsettled snapshot date t (results/shadow/snap_<t>.parquet + picks_<t>.json) whose next NYSE session t+1 is in
sp500-dashboard/data/ohlcv.parquet (read-only):
  every t2 name : official close t vs the decision-time snapshot close (gap, bp), y_co = open[t+1]/close[t] - 1,
                  y_cc = close[t+1]/close[t] - 1, the close re-scored X6 -> results/shadow/settle_<t>.parquet
  picks         : X6 top-5/10/20 and B3/B4/B6 top-5/10 as recorded at decision time; paper fills MOC = official close t,
                  MOO = official open t+1; excess vs the t10 equal-weight mean (decision-time t10 flags); hit3 (y_cc >= 3%),
                  hit3_co (y_co >= 3%); net = excess - 20 / 40 bp round trip
  discrimination: daily Spearman IC of the snapshot X6 score vs y_co over t10 (benchmarks alongside)
  decision gap  : the same day re-scored on the official close bar (score_shadow.build_day without a snapshot): top-5/10
                  overlap, score rank rho, late-feature snapshot-vs-close rank rho, the close-scored book's outcome
Appends results/shadow/ledger.parquet (one row per pick per day) and daily.parquet (one row per date); writes the monitor
results/shadow/latest.json (pre-registered triggers, docs/MON_M-023_plan.md).

Usage:
  python3 code/settle_shadow.py                    settle what is settleable, refresh latest.json
  python3 code/settle_shadow.py --dry-run          same on results/shadow/dryrun/ (dry-run artefacts only)
  python3 code/settle_shadow.py --month 2026-10    monthly report -> docs/MON_M-023_2026-10.md (--dry-run: into dryrun/)
"""
import argparse, datetime as dt, json, math, os, sys, time, traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_shadow as SS  # noqa: E402

ROOT = SS.ROOT
SHADOW, DRYDIR = SS.SHADOW, SS.DRYDIR
DOCS = os.path.join(ROOT, "docs")
COSTS = {"net20": 0.0020, "net40": 0.0040}
LATE = ["r_1d", "clv_1d", "oc_1d", "range_pct_1d", "vol_z_1d"]
# pre-registered monitor triggers (docs/MON_M-023_plan.md; set 2026-10-06 before the first live session)
RED_MIN_SESSIONS = 60
RED_NET40_BP = -10.0
RED_IC_T = 0.0
AMBER_OVERLAP = 0.50
STALE_UNSETTLED_SESSIONS = 3
MIN_IC_NAMES = 20
T0 = time.time()


def log(m):
    print(f"[{dt.datetime.now(SS.UTC).astimezone(SS.NY).strftime('%Y-%m-%d %H:%M:%S ET')} +{time.time() - T0:5.1f}s] {m}",
          flush=True)


# ------------------------------------------------------------------------------------------------ arithmetic
def spearman(x, y, min_n=MIN_IC_NAMES):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n:
        return float("nan")
    return float(pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank()))


def nw_t(x, L=5):
    """Newey-West (Bartlett, lag 5) t-statistic of the mean, as wf_m023.nw_t; NaN for < 20 points."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 20:
        return float("nan")
    e = x - x.mean()
    lrv = e @ e / T
    for l in range(1, L + 1):
        lrv += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T
    return float(x.mean() / math.sqrt(lrv / T)) if lrv > 0 else float("nan")


def book_stats(y_co, y_cc, u_co, u_cc):
    """One book on one day: equal weight, paper MOC entry (close t) / MOO exit (open t+1)."""
    y_co, y_cc = np.asarray(y_co, float), np.asarray(y_cc, float)
    ok = np.isfinite(y_co)
    raw = float(y_co[ok].mean()) if ok.any() else float("nan")
    okc = np.isfinite(y_cc)
    rcc = float(y_cc[okc].mean()) if okc.any() else float("nan")
    out = {"n": int(len(y_co)), "n_settled": int(ok.sum()), "raw_co": raw, "ex_co": raw - u_co,
           "raw_cc": rcc, "ex_cc": rcc - u_cc,
           "hit3": float((y_cc[okc] >= 0.03).mean()) if okc.any() else float("nan"),
           "hit3_co": float((y_co[ok] >= 0.03).mean()) if ok.any() else float("nan")}
    for k, c in COSTS.items():
        out[k] = out["ex_co"] - c
    return out


def settle_frame(snap, bars_t, bars_t1):
    """Per-name outcomes: official close t, open/close t+1, labels, decision-time gap (bp)."""
    f = snap.copy()
    bt = bars_t.set_index("symbol")
    b1 = bars_t1.set_index("symbol")
    f["close_t"] = bt["close"].reindex(f.symbol).to_numpy()
    f["open_t1"] = b1["open"].reindex(f.symbol).to_numpy()
    f["close_t1"] = b1["close"].reindex(f.symbol).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        f["y_co"] = f.open_t1 / f.close_t - 1
        f["y_cc"] = f.close_t1 / f.close_t - 1
        f["gap_bp"] = (f.snap_close / f.close_t - 1) * 1e4
    return f


def universe_means(f):
    m = f.t10.to_numpy(bool)
    u_co = float(np.nanmean(f.y_co.to_numpy(float)[m])) if m.any() else float("nan")
    u_cc = float(np.nanmean(f.y_cc.to_numpy(float)[m])) if m.any() else float("nan")
    return u_co, u_cc


def books_for_day(f, picks):
    """Daily book rows + ledger rows from the decision-time pick lists."""
    u_co, u_cc = universe_means(f)
    fi = f.set_index("symbol")
    daily, ledger = {"u_co": u_co, "u_cc": u_cc}, []
    lists = {"X6": picks["x6_top20"], "B3": picks["b3_top10"], "B4": picks["b4_top10"], "B6": picks["b6_top10"]}
    for name, rows in lists.items():
        syms = [r["symbol"] for r in rows]
        yco = fi.y_co.reindex(syms).to_numpy(float)
        ycc = fi.y_cc.reindex(syms).to_numpy(float)
        for N in ((5, 10, 20) if name == "X6" else (5, 10)):
            st = book_stats(yco[:N], ycc[:N], u_co, u_cc)
            for k, v in st.items():
                daily[f"{name.lower()}_top{N}_{k}"] = v
        for r, a, b in zip(rows, yco, ycc):
            s = r["symbol"]
            ledger.append({"list": name, "rank": r["rank"], "symbol": s, "score": r["score"],
                           "snap_price": r["snapshot_price"], "close_t": float(fi.close_t.get(s, np.nan)),
                           "open_t1": float(fi.open_t1.get(s, np.nan)), "close_t1": float(fi.close_t1.get(s, np.nan)),
                           "y_co": a, "y_cc": b, "ex_co": a - u_co, "ex_cc": b - u_cc,
                           "gap_bp": float(fi.gap_bp.get(s, np.nan)), "hit3": float(b >= 0.03) if np.isfinite(b) else np.nan,
                           "hit3_co": float(a >= 0.03) if np.isfinite(a) else np.nan,
                           "earnings_flag": bool(r.get("earnings_flag")), "price_bucket": r.get("price_bucket"),
                           "atr_pct": r.get("atr_pct"), "dv20_musd": r.get("dv20_musd")})
    return daily, ledger


def decision_gap(f, close_fr, snap_top):
    """Snapshot vs official-close scoring of the same day."""
    c = close_fr.set_index("symbol")
    out = {}
    t10 = f[f.t10]
    out["gap_abs_bp_mean_t10"] = float(np.nanmean(np.abs(t10.gap_bp)))
    out["gap_abs_bp_median_t10"] = float(np.nanmedian(np.abs(t10.gap_bp)))
    out["gap_bp_mean_t10"] = float(np.nanmean(t10.gap_bp))
    top10 = f.set_index("symbol").gap_bp.reindex([r["symbol"] for r in snap_top[:10]])
    out["gap_abs_bp_mean_x6top10"] = float(np.nanmean(np.abs(top10)))
    ct10 = close_fr[close_fr.t10]
    close_top = ct10.sort_values("x6", ascending=False).symbol.tolist()
    st = [r["symbol"] for r in snap_top]
    for k in (5, 10, 20):
        out[f"overlap_top{k}_close"] = len(set(st[:k]) & set(close_top[:k])) / k
    out["changed_top10_if_scored_on_close"] = 1 - out["overlap_top10_close"]
    common = list(set(t10.symbol) & set(ct10.symbol))
    a = f.set_index("symbol").x6.reindex(common)
    b = c.x6.reindex(common)
    out["x6_rank_rho_snap_vs_close_t10"] = spearman(a, b)
    for col in LATE:
        out[f"rho_{col}_snap_vs_close"] = spearman(f.set_index("symbol")[col].reindex(common), c[col].reindex(common))
    out["close_top10"] = close_top[:10]
    return out


def settle_one(d, src_dir, boosters, rescore=True):
    snap = pd.read_parquet(os.path.join(src_dir, f"snap_{d}.parquet"))
    picks = json.load(open(os.path.join(src_dir, f"picks_{d}.json")))
    t1 = SS.next_session(d)
    etf, _, _ = SS.load_universe()
    bars_t1 = SS.official_bars(t1, etf)
    bars_t = SS.official_bars(d, etf)
    if len(bars_t1) < 0.5 * max(1, len(bars_t)) or bars_t.empty:
        return None, f"pending: official bars for {t1} not in ohlcv.parquet yet ({len(bars_t1)} rows)"
    f = settle_frame(snap, bars_t, bars_t1)
    daily, ledger = books_for_day(f, picks)
    t10 = f.t10.to_numpy(bool)
    daily.update({"date": pd.Timestamp(d), "t1": pd.Timestamp(t1), "dry_run": bool(picks.get("dry_run")),
                  "n_t2": int(len(f)), "n_t10": int(t10.sum()), "n_t10_settled": int(np.isfinite(f.y_co[t10]).sum()),
                  "ic_x6": spearman(f.x6[t10], f.y_co[t10]), "ic_x6_cc": spearman(f.x6[t10], f.y_cc[t10]),
                  "ic_b3": spearman(f.b3[t10], f.y_co[t10]), "ic_b4": spearman(f.b4[t10], f.y_co[t10]),
                  "ic_b6": spearman(f.b6[t10], f.y_co[t10]),
                  "decision_ts_utc": picks.get("decision_ts_utc"), "data_as_of_et": picks.get("data_as_of_et"),
                  "snapshot_coverage": (picks.get("snapshot") or {}).get("coverage_vs_last_session"),
                  "market_open_at_decision": picks.get("market_open_at_decision"),
                  "settled_utc": dt.datetime.now(SS.UTC).isoformat(timespec="seconds")})
    if rescore:
        close_fr = SS.build_day(d, snapshot=None, boosters=boosters)["frame"]
        gap = decision_gap(f, close_fr, picks["x6_top20"])
        cf = settle_frame(close_fr.assign(snap_close=close_fr["bar_close"]), bars_t, bars_t1)
        ctop = cf[cf.t10].sort_values("x6", ascending=False).head(10)
        cs = book_stats(ctop.y_co, ctop.y_cc, daily["u_co"], daily["u_cc"])
        gap["close_scored_top10_ex_co"] = cs["ex_co"]
        gap["close_scored_top10_net40"] = cs["net40"]
        gap["close_top10"] = ",".join(gap["close_top10"])
        daily.update(gap)
    for r in ledger:
        r.update({"date": pd.Timestamp(d), "t1": pd.Timestamp(t1), "dry_run": daily["dry_run"]})
    # every t2 name of the day (the snapshot file itself stays as recorded at decision time)
    cols = ["symbol", "sector", "t10", "snap_close", "close_t", "open_t1", "close_t1", "gap_bp", "y_co", "y_cc", "x6",
            "b3", "b4", "b6", "earn_flag"] + LATE
    per = f[[c for c in cols if c in f]].copy()
    if rescore:
        cfi = close_fr.set_index("symbol")
        per["x6_close"] = cfi.x6.reindex(per.symbol).to_numpy()
        for c in LATE:
            per[c + "_close"] = cfi[c].reindex(per.symbol).to_numpy()
    per["date"], per["t1"], per["dry_run"] = pd.Timestamp(d), pd.Timestamp(t1), daily["dry_run"]
    sp = os.path.join(src_dir, f"settle_{d}.parquet")
    per.to_parquet(sp + ".tmp", index=False)
    os.replace(sp + ".tmp", sp)
    return (daily, ledger), "settled"


# ------------------------------------------------------------------------------------------------ monitor
def last_completed_session(now_utc):
    et = now_utc.astimezone(SS.NY)
    d = et.date()
    if SS.is_session(d) and et.time() >= dt.time(16, 0):
        return d
    return SS.prev_session(d)


def monitor(daily, src_dir, now_utc=None):
    now_utc = now_utc or dt.datetime.now(SS.UTC)
    m = {"model": "M-023 X6 (3-seed)", "status": SS.SHADOW_LINE, "rating": "NOT FIT (VAL_M-023_v1) - shadow only",
         "generated_utc": now_utc.isoformat(timespec="seconds"),
         "triggers": {"RED": f"after >= {RED_MIN_SESSIONS} settled sessions: 60-session rolling X6 top-10 net (40 bp) < "
                             f"{RED_NET40_BP:+.0f} bp/day OR 60-session rolling daily-IC NW t < {RED_IC_T:.0f}",
                      "AMBER": f"top-10 overlap snapshot-vs-close scoring < {AMBER_OVERLAP:.0%} on the latest settled "
                               f"session OR a freshness check fails", "GREEN": "otherwise (operational status only)"}}
    n = len(daily)
    m["sessions_settled"] = n
    reasons_red, reasons_amber, fresh = [], [], {}
    snaps = sorted(f[5:15] for f in os.listdir(src_dir) if f.startswith("snap_") and f.endswith(".parquet")) \
        if os.path.isdir(src_dir) else []
    lcs = last_completed_session(now_utc)
    fresh["last_completed_session"] = str(lcs)
    fresh["latest_snapshot"] = snaps[-1] if snaps else None
    if snaps:
        first = pd.Timestamp(snaps[0]).date()
        expect, d = [], first
        while d <= lcs:
            if SS.is_session(d):
                expect.append(str(d))
            d += dt.timedelta(days=1)
        missing = sorted(set(expect) - set(snaps))
        fresh["sessions_since_first_snapshot"] = len(expect)
        fresh["missing_snapshots"] = missing
        if str(lcs) in missing:
            reasons_amber.append(f"no snapshot for the last completed session {lcs}")
        settled = set(daily.date.dt.strftime("%Y-%m-%d")) if n else set()
        unsettled = [s for s in snaps if s not in settled]
        old = [s for s in unsettled if sum(SS.is_session(x) for x in pd.date_range(s, lcs).date) > STALE_UNSETTLED_SESSIONS]
        fresh["unsettled"] = unsettled
        if old:
            reasons_amber.append(f"snapshots unsettled for > {STALE_UNSETTLED_SESSIONS} sessions: {old}")
    try:
        con = SS._con()
        last_bar = con.execute(f"SELECT max(date) FROM read_parquet('{SS.OHLCV}') WHERE strpos(symbol, '.') = 0").fetchone()[0]
        con.close()
        fresh["ohlcv_last_us_date"] = str(pd.Timestamp(last_bar).date())
        if pd.Timestamp(last_bar).date() < lcs:
            reasons_amber.append(f"ohlcv.parquet last US bar {pd.Timestamp(last_bar).date()} < last completed session {lcs}")
    except Exception as e:  # noqa: BLE001
        reasons_amber.append(f"ohlcv.parquet unreadable: {e}")
    m["freshness"] = fresh
    if n:
        daily = daily.sort_values("date")
        last = daily.iloc[-1]
        w = daily.tail(60)
        ic = daily.ic_x6.to_numpy(float)
        m["ic"] = {"mean_all": float(np.nanmean(ic)), "nw_t_all": nw_t(ic), "mean_60": float(np.nanmean(w.ic_x6)),
                   "nw_t_60": nw_t(w.ic_x6.to_numpy(float)), "share_pos": float(np.nanmean(ic > 0)),
                   "benchmarks_mean_all": {b: float(np.nanmean(daily[f"ic_{b}"])) for b in ("b3", "b4", "b6")}}
        books = {}
        for nm, col in (("x6_top5", "x6_top5"), ("x6_top10", "x6_top10"), ("x6_top20", "x6_top20"), ("b6_top5", "b6_top5"),
                        ("b6_top10", "b6_top10"), ("b3_top5", "b3_top5"), ("b3_top10", "b3_top10"), ("b4_top10", "b4_top10")):
            books[nm] = {k: {"all_bp": float(np.nanmean(daily[f"{col}_{k}"]) * 1e4),
                             "last60_bp": float(np.nanmean(w[f"{col}_{k}"]) * 1e4)}
                         for k in ("ex_co", "net20", "net40", "raw_co")}
            books[nm]["hit3"] = float(np.nanmean(daily[f"{col}_hit3"]))
            books[nm]["hit3_co"] = float(np.nanmean(daily[f"{col}_hit3_co"]))
        paired = {}
        for k in (5, 10):
            for b in ("b6", "b3"):
                dd = (daily[f"x6_top{k}_ex_co"] - daily[f"{b}_top{k}_ex_co"]).to_numpy(float)
                paired[f"x6_minus_{b}_top{k}_ex_co"] = {"mean_bp": float(np.nanmean(dd) * 1e4), "nw_t": nw_t(dd)}
        m["books"], m["paired_same_days"] = books, paired
        if "overlap_top10_close" in daily:
            m["decision_gap"] = {
                "latest_overlap_top10_close": float(last.overlap_top10_close),
                "latest_changed_top10_if_scored_on_close": float(1 - last.overlap_top10_close),
                "mean_overlap_top10_close_20": float(np.nanmean(daily.tail(20).overlap_top10_close)),
                "mean_abs_gap_bp_t10_20": float(np.nanmean(daily.tail(20).gap_abs_bp_mean_t10)),
                "mean_abs_gap_bp_x6top10_20": float(np.nanmean(daily.tail(20).gap_abs_bp_mean_x6top10)),
                "x6_rank_rho_snap_vs_close_20": float(np.nanmean(daily.tail(20).x6_rank_rho_snap_vs_close_t10)),
                "late_feature_rho_20": {c: float(np.nanmean(daily.tail(20)[f"rho_{c}_snap_vs_close"])) for c in LATE},
                "close_scored_top10_ex_co_all_bp": float(np.nanmean(daily.close_scored_top10_ex_co) * 1e4)}
            if float(last.overlap_top10_close) < AMBER_OVERLAP:
                reasons_amber.append(f"top-10 overlap snapshot vs close {last.overlap_top10_close:.0%} < "
                                     f"{AMBER_OVERLAP:.0%} on {pd.Timestamp(last.date).date()}")
        if n >= RED_MIN_SESSIONS:
            net40_60 = float(np.nanmean(w.x6_top10_net40) * 1e4)
            t60 = nw_t(w.ic_x6.to_numpy(float))
            if net40_60 < RED_NET40_BP:
                reasons_red.append(f"60-session X6 top-10 net (40 bp) {net40_60:+.1f} bp/day < {RED_NET40_BP:+.0f}")
            if np.isfinite(t60) and t60 < RED_IC_T:
                reasons_red.append(f"60-session daily-IC NW t {t60:+.2f} < {RED_IC_T:.0f}")
        else:
            m["red_note"] = f"RED triggers armed after {RED_MIN_SESSIONS} settled sessions ({n} so far)"
        m["latest_session"] = {"date": str(pd.Timestamp(last.date).date()), "ic_x6": float(last.ic_x6),
                               "x6_top10_ex_co_bp": float(last.x6_top10_ex_co * 1e4),
                               "x6_top10_net40_bp": float(last.x6_top10_net40 * 1e4),
                               "b6_top10_ex_co_bp": float(last.b6_top10_ex_co * 1e4),
                               "b3_top10_ex_co_bp": float(last.b3_top10_ex_co * 1e4)}
    if not snaps:
        m["note"] = "no shadow snapshot recorded yet (the first live run is the next 15:35 ET NYSE session)"
    m["verdict"] = "RED" if reasons_red else ("AMBER" if reasons_amber else "GREEN")
    m["reasons"] = reasons_red + reasons_amber
    return m


# ------------------------------------------------------------------------------------------------ monthly report
def tfmt(t):
    return f"{t:+.2f}" if np.isfinite(t) else "n/a (< 20 sessions)"


def month_report(month, daily, ledger, src_dir, out_dir=DOCS):
    p0 = pd.Timestamp(f"{month}-01")
    p1 = p0 + pd.offsets.MonthEnd(0)
    dm = daily[(daily.date >= p0) & (daily.date <= p1)].sort_values("date") if len(daily) else daily
    end_utc = dt.datetime.combine(min(p1.date(), dt.date.today()), dt.time(23, 59), tzinfo=SS.UTC)
    mon = monitor(daily[daily.date <= p1] if len(daily) else daily, src_dir, end_utc)
    f = lambda x, s=1e4, d=1: "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * s:+.{d}f}"  # noqa: E731
    L = [f"# MON M-023 {month} — shadow monitoring report", "",
         f"**{SS.SHADOW_LINE}.** Model rating: NOT FIT (VAL_M-023_v1). Generated {time.strftime('%Y-%m-%d %H:%M')} by "
         f"`python3 code/settle_shadow.py --month {month}`; plan: docs/MON_M-023_plan.md.", "",
         "## 1 Inputs", ""]
    n = len(dm)
    if n == 0:
        L += [f"No settled sessions in {month}.", ""]
    else:
        L += [f"- Settled sessions: {n} ({str(dm.date.min().date())}..{str(dm.date.max().date())}); t2 median "
              f"{int(dm.n_t2.median())}, t10 median {int(dm.n_t10.median())} names.",
              f"- Snapshot coverage vs the previous session's names: median "
              f"{np.nanmedian(pd.to_numeric(dm.snapshot_coverage, errors='coerce')):.1%}" if dm.snapshot_coverage.notna().any()
              else "- Snapshot coverage: n/a (dry-run rows)", ""]
    fr = mon.get("freshness", {})
    L += ["## 2 Freshness", "", f"- Last completed session {fr.get('last_completed_session')}; latest snapshot "
          f"{fr.get('latest_snapshot')}; ohlcv.parquet last US bar {fr.get('ohlcv_last_us_date')}.",
          f"- Missing snapshots since the first: {fr.get('missing_snapshots') or 'none'}; unsettled: {fr.get('unsettled') or 'none'}.", ""]
    L += ["## 3 Drift (decision-time gap: 15:35 ET snapshot vs the official close)", ""]
    if n and "overlap_top10_close" in dm:
        L += ["| metric | month mean | min |", "|---|---|---|",
              f"| top-10 overlap, snapshot vs close scoring | {dm.overlap_top10_close.mean():.0%} | {dm.overlap_top10_close.min():.0%} |",
              f"| X6 rank rho snapshot vs close (t10) | {dm.x6_rank_rho_snap_vs_close_t10.mean():.3f} | {dm.x6_rank_rho_snap_vs_close_t10.min():.3f} |",
              f"| mean abs gap, t10 names (bp) | {dm.gap_abs_bp_mean_t10.mean():.1f} | - |",
              f"| mean abs gap, X6 top-10 (bp) | {dm.gap_abs_bp_mean_x6top10.mean():.1f} | - |"]
        for c in LATE:
            L.append(f"| {c} rank rho snapshot vs close | {dm[f'rho_{c}_snap_vs_close'].mean():.3f} | "
                     f"{dm[f'rho_{c}_snap_vs_close'].min():.3f} |")
        L.append("")
    else:
        L += ["n/a", ""]
    L += ["## 4 Discrimination (daily Spearman IC vs y_co over t10)", ""]
    if n:
        L += ["| score | mean IC | NW t | days > 0 |", "|---|---|---|---|"]
        for c, nm in (("ic_x6", "X6 (snapshot)"), ("ic_b3", "B3 −clv_1d"), ("ic_b4", "B4 12-1"), ("ic_b6", "B6 compB")):
            v = dm[c].to_numpy(float)
            L.append(f"| {nm} | {np.nanmean(v):+.4f} | {tfmt(nw_t(v))} | {int(np.nansum(v > 0))}/{int(np.isfinite(v).sum())} |")
        L += ["", "Walk-forward reference (WF_REPORT §2, 2017–2025): X6 IC +0.0364; 2026 acceptance (VAL §5): +0.0327.", ""]
    L += ["## 5 Outcomes vs benchmarks (bp/day; paper MOC close t -> MOO open t+1; excess vs t10 equal weight)", ""]
    if n:
        L += ["| book | excess co | net 20 bp | net 40 bp | hit3 (cc ≥ 3%) | hit3_co |", "|---|---|---|---|---|---|"]
        for b in ("x6_top5", "x6_top10", "x6_top20", "b6_top5", "b6_top10", "b3_top5", "b3_top10", "b4_top10"):
            L.append(f"| {b} | {f(dm[f'{b}_ex_co'].mean())} | {f(dm[f'{b}_net20'].mean())} | {f(dm[f'{b}_net40'].mean())} | "
                     f"{dm[f'{b}_hit3'].mean():.1%} | {dm[f'{b}_hit3_co'].mean():.1%} |")
        dd6 = (dm.x6_top10_ex_co - dm.b6_top10_ex_co).to_numpy(float)
        dd3 = (dm.x6_top10_ex_co - dm.b3_top10_ex_co).to_numpy(float)
        L += ["", f"Paired same days, top-10 excess: X6 − B6 {f(np.nanmean(dd6))} bp (NW t {tfmt(nw_t(dd6))}); "
              f"X6 − B3 {f(np.nanmean(dd3))} bp (NW t {tfmt(nw_t(dd3))}).",
              "Walk-forward reference: X6 top-10 excess +47.4, net 20 bp +27.4 (WF_REPORT §2); 2026 acceptance +12.2 / "
              "−7.8 (VAL §5).", ""]
    L += ["## 6 Verdict", "", f"**{mon['verdict']}** — " + ("; ".join(mon["reasons"]) if mon["reasons"] else
                                                          "no trigger fired") + (f" ({mon['red_note']})" if mon.get("red_note") else ""), ""]
    act = {"GREEN": "Continue shadow scoring; no change. The rating stays NOT FIT until a re-submission (VAL §7.2).",
           "AMBER": "Investigate the named cause within a week (data freshness: Cockpit close job, scanner coverage; "
                    "overlap: the decision-time gap). Shadow continues.",
           "RED": "Owner review within a week: retire the shadow (kill switch: launchctl bootout gui/$(id -u)/com.digant.m023.shadow "
                  "and .settle) or record why it continues. No re-submission on these data."}
    L += ["## 7 Actions", "", f"- {act[mon['verdict']]}", "- Owner: Digant. Model status unchanged: NOT FIT, no orders.", ""]
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"MON_M-023_{month}.md")
    open(out + ".tmp", "w").write("\n".join(L) + "\n")
    os.replace(out + ".tmp", out)
    return out, mon


# ------------------------------------------------------------------------------------------------ main
def append_parquet(path, df, key):
    if os.path.exists(path):
        old = pd.read_parquet(path)
        old = old[~old[key].isin(df[key].unique())]
        df = pd.concat([old, df], ignore_index=True)
    df = df.sort_values(key, kind="stable").reset_index(drop=True)
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="M-023 shadow settlement + monitor (NOT FIT - paper only)")
    ap.add_argument("--dry-run", action="store_true", help="settle results/shadow/dryrun/ instead of the real ledger")
    ap.add_argument("--month", default=None, help="write docs/MON_M-023_<YYYY-MM>.md")
    ap.add_argument("--no-rescore", action="store_true", help="skip the close re-score (decision-gap metrics)")
    a = ap.parse_args(argv)
    src = DRYDIR if a.dry_run else SHADOW
    ledger_p, daily_p, latest_p = (os.path.join(src, x) for x in ("ledger.parquet", "daily.parquet", "latest.json"))
    try:
        daily = pd.read_parquet(daily_p) if os.path.exists(daily_p) else pd.DataFrame()
        ledger = pd.read_parquet(ledger_p) if os.path.exists(ledger_p) else pd.DataFrame()
        if a.month:
            out, mon = month_report(a.month, daily, ledger, src, out_dir=DRYDIR if a.dry_run else DOCS)
            log(f"monthly report -> {os.path.relpath(out, ROOT)} (verdict {mon['verdict']})")
            return 0
        snaps = sorted(f[5:15] for f in os.listdir(src) if f.startswith("snap_") and f.endswith(".parquet")) \
            if os.path.isdir(src) else []
        done = set(daily.date.dt.strftime("%Y-%m-%d")) if len(daily) else set()
        todo = [d for d in snaps if d not in done]
        log(f"{'DRY RUN ' if a.dry_run else ''}snapshots {len(snaps)}, settled {len(done)}, to settle {todo}")
        boosters = SS.load_models()[0] if todo and not a.no_rescore else None
        new_d, new_l = [], []
        for d in todo:
            res, msg = settle_one(d, src, boosters, rescore=not a.no_rescore)
            log(f"{d}: {msg}")
            if res is None:
                continue
            dr, lr = res
            new_d.append(dr)
            new_l.extend(lr)
            print_day(dr)
        if new_d:
            daily = append_parquet(daily_p, pd.DataFrame(new_d), "date")
            ledger = append_parquet(ledger_p, pd.DataFrame(new_l), "date")
        mon = monitor(daily, src)
        mon["dry_run"] = a.dry_run
        json.dump(mon, open(latest_p + ".tmp", "w"), indent=1, default=str)
        os.replace(latest_p + ".tmp", latest_p)
        log(f"monitor: {mon['verdict']} ({'; '.join(mon['reasons']) or 'no trigger'}) -> {os.path.relpath(latest_p, ROOT)}")
        return 0
    except Exception as e:  # noqa: BLE001
        log(f"ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return 1


def print_day(r):
    bp = lambda x: f"{x * 1e4:+.1f}"  # noqa: E731
    print(f"  {pd.Timestamp(r['date']).date()} -> {pd.Timestamp(r['t1']).date()} | t10 {r['n_t10']} | IC X6 {r['ic_x6']:+.4f} "
          f"(B3 {r['ic_b3']:+.4f}, B4 {r['ic_b4']:+.4f}, B6 {r['ic_b6']:+.4f}) | universe y_co {bp(r['u_co'])} bp")
    for b in ("x6_top5", "x6_top10", "x6_top20", "b6_top10", "b3_top10", "b4_top10"):
        print(f"    {b:9s} raw {bp(r[f'{b}_raw_co'])} | excess {bp(r[f'{b}_ex_co'])} | net20 {bp(r[f'{b}_net20'])} | "
              f"net40 {bp(r[f'{b}_net40'])} | hit3 {r[f'{b}_hit3']:.0%} | hit3_co {r[f'{b}_hit3_co']:.0%} | "
              f"settled {r[f'{b}_n_settled']}/{r[f'{b}_n']}")
    if "overlap_top10_close" in r:
        print(f"    decision gap: top-10 overlap vs close scoring {r['overlap_top10_close']:.0%}, mean |gap| t10 "
              f"{r['gap_abs_bp_mean_t10']:.1f} bp, X6 rank rho {r['x6_rank_rho_snap_vs_close_t10']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
