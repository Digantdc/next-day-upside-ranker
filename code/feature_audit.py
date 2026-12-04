#!/usr/bin/env python3
"""M-023 feature audit (LANE_FEAT, G2 protocol), t10 rows 2017-2025 unless stated.

(1) univariate daily Spearman IC of every feature (77 base model features + 86 new) vs y_co and y_cc: mean [block-bootstrap
    CI], Newey-West (5) t, annualised ICIR, years > 0, IC by year; (2) decile profile of mean y_co for the top 30 by |t|;
(3) correlation clusters (Spearman on a 300k-row t10 sample of the within-date ranks; complete linkage, every pair |rho| >
    0.7) and the X8 pruning (unsupervised, no label used): a cluster holding an X6 feature drops its new members; otherwise
    the new member with the widest support (share of rows with a finite non-modal value) is kept, ties -> dictionary order;
    date-level columns are clustered on their date series; (4) family summary; (5) the owner's four named hypotheses as
    event studies and sector-level tests; date-level columns are judged by how they condition the X6 out-of-sample signal.
Inputs: data/wf_X_m023.npy + data/wf_aux_m023.npz (base ranks, as the walk-forward used them), data/wf_v2_cols.f32 (new
ranks), data/dataset_v2.parquet (raw values for event definitions), results/preds/fold_*.parquet (X6 out-of-sample scores).
Usage: python3 code/feature_audit.py [--compute-only | --report-only]
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wf_m023 as W  # noqa: E402
import wf_v2 as V    # noqa: E402

ROOT = W.ROOT
OUT_JSON = os.path.join(ROOT, "results", "feature_audit.json")
OUT_MD = os.path.join(ROOT, "results", "FEATURE_AUDIT_M023.md")
YEARS = W.YEARS
FAMS_NEW = ["SEC", "MA", "RS", "EVT", "ATT", "CAL", "MKT", "ON"]
log = W.log

# ================================================================================================= loading
def load_all():
    X, aux, meta = W.load_data()
    del X
    d2 = V.new_dict()
    yrs = pd.DatetimeIndex(meta["udates"]).year.to_numpy()[aux["di"]]
    ev = np.flatnonzero(aux["t10"] & (yrs >= 2017) & (yrs <= 2025))
    return aux, meta, d2, ev

def old_matrix(meta, rows):
    """base feature ranks of the given (sorted) cache rows, read in blocks (no mmap)."""
    Xo = np.load(W.CACHE_X, mmap_mode="r")
    off, (N, F) = Xo.offset, Xo.shape
    del Xo
    out = np.empty((len(rows), F), np.float32)
    a0 = int(rows[0])
    pos = 0
    while a0 <= rows[-1]:
        b0 = min(a0 + 400_000, N)
        sel = rows[(rows >= a0) & (rows < b0)]
        if len(sel):
            buf = np.fromfile(W.CACHE_X, dtype=np.float32, count=(b0 - a0) * F, offset=off + a0 * F * 4).reshape(b0 - a0, F)
            out[pos:pos + len(sel)] = buf[sel - a0]
            pos += len(sel)
            del buf
        a0 = b0
    return out

def new_col(name, rows, store):
    j = store.new_idx[name]
    return np.fromfile(V.NEWX, dtype=np.float32, count=store.N, offset=j * store.N * 4)[rows]

def raw_cols(cols, rows_cache):
    """raw dataset_v2 values for cache rows (same selection as the cache: t2 rows with finite y_co, dated < 2026)."""
    pf = pq.ParquetFile(V.DS2)
    jd = pf.schema_arrow.names.index("date")
    rgs = [i for i in range(pf.num_row_groups) if pd.Timestamp(pf.metadata.row_group(i).column(jd).statistics.max) < W.ACCEPT_START]
    tb = pf.read_row_groups(rgs, columns=["t2", "y_co"])
    t2 = tb.column("t2").to_numpy().astype(bool)
    y = tb.column("y_co").to_numpy()
    pop = np.flatnonzero(t2)
    cache_rows = pop[np.isfinite(y[pop])]
    out = {}
    for c in cols:
        v = pf.read_row_groups(rgs, columns=[c]).column(c)
        if str(v.type).startswith("dictionary"):
            v = v.combine_chunks()
            names = np.array(v.dictionary.to_pylist(), dtype=object)
            out[c] = names[v.indices.to_numpy()][cache_rows][rows_cache]
        else:
            out[c] = v.to_numpy()[cache_rows][rows_cache]
    return out

# ================================================================================================= statistics
def ic_stats(di, nd, x, y, boot, yrs_d):
    ic = W.daily_ic(di, nd, x.astype(np.float64), y)
    by = {int(yy): float(np.nanmean(ic[yrs_d == yy])) for yy in YEARS if np.isfinite(ic[yrs_d == yy]).any()}
    sd = np.nanstd(ic)
    m = float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan")
    return ic, {"ic": boot.ci(ic) if np.isfinite(ic).sum() > 50 else [m, None, None], "t": W.nw_t(ic),
                "icir": float(m / sd * math.sqrt(252)) if sd > 0 else float("nan"),
                "yrs_pos": int(sum(v > 0 for v in by.values())), "n_yrs": len(by),
                "yrs_same_sign": int(sum(np.sign(v) == np.sign(m) for v in by.values())), "by_year": by,
                "days": int(np.isfinite(ic).sum())}

def deciles(di, nd, x, y):
    p = W.within_rank(di, x.astype(np.float64), pct=True)
    dq = np.where(np.isfinite(p), np.ceil(p * 10).clip(1, 10) - 1, -1).astype(np.int64)
    ok = (dq >= 0) & np.isfinite(y)
    k = di.astype(np.int64) * 10 + dq
    s = np.bincount(k[ok], y[ok], nd * 10).reshape(nd, 10)
    n = np.bincount(k[ok], minlength=nd * 10).reshape(nd, 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(np.where(n > 0, s / n, np.nan), axis=0) * 1e4
    okm = np.isfinite(m)
    rho = float(pd.Series(m[okm]).corr(pd.Series(np.arange(10)[okm]), method="spearman")) if okm.sum() > 2 else float("nan")
    return [None if not np.isfinite(v) else float(v) for v in m], rho

def boot_diff(boot, y, mask):
    """block-bootstrap CI of mean(y on mask dates) - mean(y on other dates)."""
    ok = np.isfinite(y)
    A, B = np.where(ok & mask, y, 0.0), np.where(ok & ~mask, y, 0.0)
    nA, nB = (ok & mask).astype(float), (ok & ~mask).astype(float)
    est = A.sum() / max(nA.sum(), 1) - B.sum() / max(nB.sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = A[boot.idx].sum(1) / nA[boot.idx].sum(1) - B[boot.idx].sum(1) / nB[boot.idx].sum(1)
    bs = bs[np.isfinite(bs)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"diff": float(est), "lo": float(lo), "hi": float(hi), "p": float(max(p, 1 / len(bs))), "n_days": int(nA.sum())}

def spearman_pairwise(M, chunk=50_000):
    """Spearman with pairwise deletion: Pearson on column ranks over the rows where both columns are finite (ranks taken
    over each column's finite values; the standard fast approximation). Ranks are stored as float32 (exact: integers and
    halves below 2^24) and the cross-products are accumulated in float64 over row chunks, so memory stays small."""
    R = np.full(M.shape, np.nan, np.float32)
    for j in range(M.shape[1]):
        ok = np.isfinite(M[:, j])
        R[ok, j] = pd.Series(M[ok, j]).rank().to_numpy()
    k = M.shape[1]
    n, Sx, Sy, Sxy, Sxx, Syy = (np.zeros((k, k)) for _ in range(6))
    for a in range(0, M.shape[0], chunk):
        Rc = R[a:a + chunk].astype(np.float64)
        Mk = np.isfinite(Rc).astype(np.float64)
        Z = np.where(Mk > 0, Rc, 0.0)
        Z2 = Z * Z
        n += Mk.T @ Mk
        Sx += Z.T @ Mk
        Sy += Mk.T @ Z
        Sxy += Z.T @ Z
        Sxx += Z2.T @ Mk
        Syy += Mk.T @ Z2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n * Sxy - Sx * Sy) / np.sqrt((n * Sxx - Sx * Sx) * (n * Syy - Sy * Sy))
    r[n < 1000] = np.nan
    return r

def ts_corr(z, y):
    """Spearman over dates and a Newey-West (5) t of the mean product of standardised ranks."""
    ok = np.isfinite(z) & np.isfinite(y)
    if ok.sum() < 50:
        return {"rho": None, "t": None}
    rz = pd.Series(z[ok]).rank().to_numpy()
    ry = pd.Series(y[ok]).rank().to_numpy()
    rz, ry = (rz - rz.mean()) / rz.std(), (ry - ry.mean()) / ry.std()
    return {"rho": float(np.mean(rz * ry)), "t": W.nw_t(rz * ry)}

# ================================================================================================= compute
def compute():
    aux, meta, d2, ev = load_all()
    store = V.Store(meta)
    di_all = aux["di"][ev]
    ud, di = np.unique(di_all, return_inverse=True)
    nd = len(ud)
    dates = pd.DatetimeIndex(meta["udates"][ud])
    yrs_d = dates.year.to_numpy()
    boot = W.Boot(nd, 7)
    y_co = aux["y_co"][ev].astype(np.float64)
    y_cc = aux["y_cc"][ev].astype(np.float64)
    blocks = meta["blocks"]
    old_feats = meta["feats"]
    fam_of = {f: b for b, fs in blocks.items() for f in fs}
    fam_of.update({f: v["block"] for f, v in d2.items()})
    date_level = set(blocks["R"]) | {f for f, v in d2.items() if v["kind"] == "date"}
    xs_old = [f for f in old_feats if f not in date_level]
    xs_new = [f for f in d2 if f not in date_level]
    log(f"eval rows {len(ev):,}, dates {nd}; xs features old {len(xs_old)} new {len(xs_new)}; date-level {len(date_level)}")
    OM = old_matrix(meta, ev)
    log(f"old ranks loaded {OM.shape}, rss {W.rss_gb():.2f} GB")
    def getx(f):
        return OM[:, old_feats.index(f)] if f in old_feats else new_col(f, ev, store)
    # (1) univariate ICs
    T = {}
    for k, f in enumerate(xs_old + xs_new):
        x = getx(f)
        _, sco = ic_stats(di, nd, x, y_co, boot, yrs_d)
        _, scc = ic_stats(di, nd, x, y_cc, boot, yrs_d)
        T[f] = {"family": fam_of[f], "new": f in d2, "coverage": float(np.isfinite(x).mean()), "co": sco, "cc": scc}
        if k % 20 == 0:
            log(f"  IC {k + 1}/{len(xs_old) + len(xs_new)} {f}: co {sco['ic'][0]:+.4f} t {sco['t']:+.1f}")
    # audit-only derived: industry catch-up gap (leaders' r_1d minus own r_1d)
    rawg = raw_cols(["ind_lead_r1", "r_1d"], ev)
    gap = rawg["ind_lead_r1"].astype(np.float64) - rawg["r_1d"].astype(np.float64)
    _, gco = ic_stats(di, nd, gap, y_co, boot, yrs_d)
    _, gcc = ic_stats(di, nd, gap, y_cc, boot, yrs_d)
    T["lead_gap*"] = {"family": "SEC", "new": True, "coverage": float(np.isfinite(gap).mean()), "co": gco, "cc": gcc,
                      "audit_only": "ind_lead_r1 - r_1d (not a model column)"}
    order = sorted(T, key=lambda f: -abs(T[f]["co"]["t"]) if np.isfinite(T[f]["co"]["t"]) else 0)
    # (2) deciles for the top 30 by |t| vs y_co
    DEC = {}
    for f in order[:30]:
        x = gap if f == "lead_gap*" else getx(f)
        DEC[f] = deciles(di, nd, x, y_co)
    log("deciles done")
    # (3) clusters: xs on a 300k-row sample of within-date ranks; date-level on date series
    rng = np.random.default_rng(300)
    smp = np.sort(rng.choice(len(ev), 300_000, replace=False))
    x6 = blocks["S"] + blocks["A"]
    xs_all = xs_old + xs_new
    Msmp = pd.DataFrame({f: getx(f)[smp] for f in xs_all})
    rho = pd.DataFrame(spearman_pairwise(Msmp.to_numpy(np.float64)), index=xs_all, columns=xs_all).fillna(0.0)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    def clusters(rmat, names):
        Dm = 1 - np.abs(rmat)
        np.fill_diagonal(Dm, 0.0)
        Dm = np.clip((Dm + Dm.T) / 2, 0, None)
        lab = fcluster(linkage(squareform(Dm, checks=False), "complete"), t=0.3, criterion="distance")
        out = {}
        for n_, l_ in zip(names, lab):
            out.setdefault(int(l_), []).append(n_)
        return [v for v in out.values() if len(v) > 1]
    cl_xs = clusters(rho.to_numpy(), xs_all)
    log(f"xs clusters (|rho| > 0.7, complete linkage): {len(cl_xs)}")
    # date-level series (one value per eval date): first row of each date
    first = np.r_[0, np.flatnonzero(np.diff(di)) + 1]
    dl_names = [f for f in old_feats if f in date_level] + [f for f in d2 if f in date_level]
    DS = {}
    for f in dl_names:
        DS[f] = getx(f)[first].astype(np.float64)
    rho_d = pd.DataFrame(DS).corr(method="spearman", min_periods=200).fillna(0.0)
    cl_dl = clusters(rho_d.to_numpy(), dl_names)
    def support(f, x):
        x = x[np.isfinite(x)]
        if not len(x):
            return 0.0
        vals, cnt = np.unique(x, return_counts=True)
        return float(len(x) * (1 - cnt.max() / len(x)) / len(ev)) if len(vals) < 50 else float(len(x) / len(ev))
    dict_order = {f: i for i, f in enumerate(d2)}
    pruned, kept_reason = {}, {}
    for cl in cl_xs + cl_dl:
        news = [f for f in cl if f in d2]
        if not news:
            continue
        olds6 = [f for f in cl if f in x6]
        if olds6:
            for f in news:
                pruned[f] = f"in a cluster with X6 feature(s) {', '.join(olds6)}"
            continue
        sup = {f: support(f, DS[f] if f in DS else getx(f)) for f in news}
        keep = sorted(news, key=lambda f: (-round(sup[f], 6), dict_order[f]))[0]
        kept_reason[keep] = f"widest support in cluster {sorted(cl)}"
        for f in news:
            if f != keep:
                pruned[f] = f"same cluster as {keep} (kept: wider support)"
    x8 = [f for f in d2 if f not in pruned]
    log(f"X8 pruning: {len(pruned)} new columns dropped, {len(x8)} kept")
    CL = {"xs": [{"members": cl, "x6_members": [f for f in cl if f in x6], "new_members": [f for f in cl if f in d2],
                  "max_abs_rho_pairs": float(np.max(np.abs(rho.loc[cl, cl].to_numpy() - np.eye(len(cl)))))}
                 for cl in cl_xs],
          "date_level": [{"members": cl, "new_members": [f for f in cl if f in d2]} for cl in cl_dl]}
    del Msmp, OM
    import gc
    gc.collect()
    # (4) date-level columns: conditioning of the X6 out-of-sample signal and of the market overnight return
    pr = pd.concat([pd.read_parquet(os.path.join(W.PRED_DIR, f"fold_{y}.parquet"), columns=["date", "sym_code", "t10", "X6",
                    "y_co", "y_cc", "y_oc", "y_oo", "hit3", "hit3_co", "delisted", "earn_covered", "atr_pct14"],
                    filters=[("t10", "=", 1)]) for y in YEARS])
    pr = pr[pr.t10 == 1].sort_values(["date", "sym_code"]).reset_index(drop=True)
    pud, pdi = np.unique(pr.date.to_numpy(), return_inverse=True)
    assert len(pud) == nd and (pd.DatetimeIndex(pud) == dates).all()
    x6ic = W.daily_ic(pdi, nd, pr.X6.to_numpy(np.float64), pr.y_co.to_numpy(np.float64))
    tk = W.tie_key(pr.sym_code.to_numpy(), pdi)
    def um(v):
        ok = np.isfinite(v)
        return np.bincount(pdi[ok], v[ok], nd) / np.bincount(pdi[ok], minlength=nd)
    U = {"U_co": um(pr.y_co.to_numpy(np.float64)), "U_cc": um(pr.y_cc.to_numpy(np.float64)), "U_oo": um(pr.y_oo.to_numpy(np.float64)),
         "mhit_cc": np.full(len(pr), np.nan), "mhit_co": np.full(len(pr), np.nan)}
    x6top = W.book_series(pr, pdi, nd, pr.X6.to_numpy(np.float64), tk, U)[10][0]["ex_co"]
    DL = {}
    for f in dl_names:
        z = DS[f]
        rec = {"family": fam_of[f], "new": f in d2, "vs_x6_ic": ts_corr(z, x6ic), "vs_x6_top10": ts_corr(z, x6top),
               "vs_mkt_co": ts_corr(z, U["U_co"]), "vs_mkt_cc": ts_corr(z, U["U_cc"])}
        vals = np.unique(z[np.isfinite(z)])
        if len(vals) == 2:
            mask = z == vals.max()
            rec["flag"] = {"x6_ic": boot_diff(boot, x6ic, mask), "x6_top10": boot_diff(boot, x6top, mask),
                           "mkt_co": boot_diff(boot, U["U_co"], mask)}
        DL[f] = rec
    log("date-level analysis done")
    # (5) owner hypotheses: event studies on raw values (next-day excess = label minus the t10 equal-weight mean of the day)
    raw = raw_cols(["d_sma20", "d_sma50", "d_sma200", "ap_sma20", "ap_sma50", "ap_sma200", "sma50_slope", "ma_stack",
                    "x_sma50_1", "x_sma200_1", "pead_ear1", "pead_ear3", "bm_nonews", "bm_news", "pr_1d", "ins_cluster",
                    "ins_buy5", "ins_net90", "rsl_52wh", "rs_rating", "nh20", "nl20", "near_sma50", "sector", "sec_r1",
                    "r_1d", "f202_1d"], ev)
    Ux = {"co": um_rows(di, nd, y_co), "cc": um_rows(di, nd, y_cc)}
    ex = {"co": y_co - Ux["co"][di], "cc": y_cc - Ux["cc"][di]}
    def event(mask, name, desc):
        out = {"name": name, "desc": desc, "n_events": int(mask.sum())}
        for leg in ("co", "cc"):
            v = np.where(mask & np.isfinite(ex[leg]), ex[leg], np.nan)
            s = np.bincount(di[np.isfinite(v)], v[np.isfinite(v)], nd)
            n = np.bincount(di[np.isfinite(v)], minlength=nd)
            with np.errstate(invalid="ignore", divide="ignore"):
                dm = np.where(n > 0, s / n, np.nan)
            # event-weighted mean with a date-block CI (weights = events per day)
            est = float(np.nansum(s) / max(n.sum(), 1))
            S_, N_ = s[boot.idx].sum(1), n[boot.idx].sum(1)
            bs = S_ / np.where(N_ > 0, N_, np.nan)
            bs = bs[np.isfinite(bs)]
            out[leg] = [est * 1e4, float(np.percentile(bs, 2.5)) * 1e4, float(np.percentile(bs, 97.5)) * 1e4] if len(bs) > 50 \
                else [est * 1e4, None, None]
            out[f"{leg}_days"] = int((n > 0).sum())
        return out
    r = {k: (v.astype(np.float64) if v.dtype != object else v) for k, v in raw.items()}
    EVS = []
    with np.errstate(invalid="ignore"):
        ear1, ear3 = r["pead_ear1"], r["pead_ear3"]
        rep_today = (r["f202_1d"] == 1)
        EVS += [event(rep_today & (ear1 > 0), "earnings today, positive reaction", "item-2.02 8-K in today's window, abnormal return > 0"),
                event(rep_today & (ear1 < 0), "earnings today, negative reaction", "item-2.02 8-K in today's window, abnormal return < 0"),
                event((ear3 > 0.05), "earnings in last 3 sessions, reaction > +5%", "pead_ear3 > 0.05"),
                event((ear3 < -0.05), "earnings in last 3 sessions, reaction < -5%", "pead_ear3 < -0.05"),
                event(r["bm_nonews"] == 1, "big UP move, no 8-K (3 sessions)", "r_1d > +5%, no 8-K in 3 session windows"),
                event(r["bm_nonews"] == -1, "big DOWN move, no 8-K", "r_1d < -5%, no 8-K"),
                event(r["bm_news"] == 1, "big UP move WITH an 8-K", "r_1d > +5% and an 8-K in 3 session windows"),
                event(r["bm_news"] == -1, "big DOWN move WITH an 8-K", "r_1d < -5% and an 8-K"),
                event(r["pr_1d"] == 1, "press release / Reg FD 8-K today", "item 7.01 or 8.01 in today's window"),
                event(r["ins_buy5"] == 1, "insider purchase filed in last 5 sessions", "Form 4 code P"),
                event(r["ins_cluster"] == 1, "cluster insider buying (>= 3 buyers, 30 days)", "ins_nbuy30 >= 3"),
                event(r["ins_net90"] > 0, "net insider buying over 90 days > 0", "ins_net90 > 0"),
                event((r["d_sma50"] >= 0) & (r["d_sma50"] <= 0.5) & (r["ap_sma50"] > 0) & (r["sma50_slope"] > 0),
                      "pullback to a rising SMA50 (from above, within 0.5 ATR)", "0 <= d_sma50 <= 0.5, approaching, SMA50 rising"),
                event((r["d_sma20"] >= 0) & (r["d_sma20"] <= 0.5) & (r["ap_sma20"] > 0) & (r["ma_stack"] == 3),
                      "pullback to SMA20 in a fully stacked uptrend", "0 <= d_sma20 <= 0.5, approaching, SMA20>50>200"),
                event((r["d_sma200"] >= 0) & (r["d_sma200"] <= 0.5) & (r["ap_sma200"] > 0),
                      "pullback to SMA200 from above", "0 <= d_sma200 <= 0.5, approaching"),
                event((r["d_sma50"] < 0) & (r["d_sma50"] >= -0.5) & (r["ap_sma50"] > 0),
                      "rally up to SMA50 from below", "-0.5 <= d_sma50 < 0, approaching"),
                event(r["x_sma50_1"] == 1, "close crossed ABOVE SMA50 today", "x_sma50_1 = +1"),
                event(r["x_sma50_1"] == -1, "close crossed BELOW SMA50 today", "x_sma50_1 = -1"),
                event(r["x_sma200_1"] == 1, "close crossed ABOVE SMA200 today", "x_sma200_1 = +1"),
                event(r["x_sma200_1"] == -1, "close crossed BELOW SMA200 today", "x_sma200_1 = -1"),
                event(r["nh20"] == 1, "new 20-day high today", "nh20"),
                event(r["nl20"] == 1, "new 20-day low today", "nl20"),
                event(r["rsl_52wh"] == 1, "RS line at a 52-week high", "rsl_52wh"),
                event(r["rs_rating"] >= 0.9, "RS rating >= 90", "rs_rating >= 0.90"),
                event(r["rs_rating"] <= 0.1, "RS rating <= 10", "rs_rating <= 0.10")]
    log("event studies done")
    # sector-level test: does a sector that rose today beat the market tomorrow? (11 GICS sectors, t10 names, base sector)
    sec = r["sector"]
    known = (sec != "Unknown") & (sec != "Other")
    scode = pd.Categorical(sec[known])
    k_ = di[known].astype(np.int64) * 64 + np.asarray(scode.codes)
    SEC = {}
    for nm, val in (("sec_r1 (today's sector median r_1d)", r["sec_r1"][known]),):
        g = pd.DataFrame({"k": k_, "x": val, "co": ex["co"][known], "cc": ex["cc"][known], "d": di[known]})
        agg = g.groupby("k").agg(x=("x", "first"), co=("co", "mean"), cc=("cc", "mean"), d=("d", "first"), n=("co", "size"))
        agg = agg[agg.n >= 5]
        res = {}
        for leg in ("co", "cc"):
            dd_ = agg.d.to_numpy()
            ic = W.daily_ic(dd_, nd, agg.x.to_numpy(np.float64), agg[leg].to_numpy(np.float64)) if False else None
            # daily Spearman across sectors (11 points): computed directly
            vals = []
            for d_, gg in agg.groupby("d"):
                if len(gg) >= 8:
                    vals.append((d_, gg.x.rank().corr(gg[leg].rank())))
            arr = np.full(nd, np.nan)
            for d_, v_ in vals:
                arr[d_] = v_
            res[leg] = {"rho": boot.ci(arr), "t": W.nw_t(arr), "days": int(np.isfinite(arr).sum())}
            # top-3 sectors by today's move vs bottom-3: next-day excess spread (bp)
            sp = []
            for d_, gg in agg.groupby("d"):
                if len(gg) >= 8:
                    o = gg.sort_values("x")
                    sp.append((d_, o[leg].iloc[-3:].mean() - o[leg].iloc[:3].mean()))
            arr2 = np.full(nd, np.nan)
            for d_, v_ in sp:
                arr2[d_] = v_
            res[leg]["top3_minus_bottom3_bp"] = [v * 1e4 if v is not None else None for v in boot.ci(arr2)]
        SEC[nm] = res
    log("sector-level test done")
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "rows_eval": int(len(ev)), "dates": int(nd),
           "first": str(dates[0].date()), "last": str(dates[-1].date()), "ic": T, "order_by_abs_t_co": order,
           "deciles_top30": {f: {"mean_y_co_bp": v[0], "mono_rho": v[1]} for f, v in DEC.items()}, "clusters": CL,
           "x8_pruned": pruned, "x8_kept_reason": kept_reason, "x8_new_features": x8, "date_level": DL, "events": EVS,
           "sector_level": SEC, "families": family_summary(T, DL, d2, blocks)}
    out["ic_table_csv"] = "feature,family,new,coverage,ic_co,ic_co_lo,ic_co_hi,t_co,icir_co,yrs_pos_co,ic_cc,t_cc,yrs_pos_cc," + \
        ",".join(f"ic_co_{y}" for y in YEARS) + "\n" + "\n".join(
        ",".join([f, T[f]["family"], str(int(T[f]["new"])), f"{T[f]['coverage']:.3f}",
                  *(f"{v:.5f}" if v is not None else "" for v in T[f]["co"]["ic"]), f"{T[f]['co']['t']:.2f}",
                  f"{T[f]['co']['icir']:.3f}", str(T[f]["co"]["yrs_pos"]), f"{T[f]['cc']['ic'][0]:.5f}", f"{T[f]['cc']['t']:.2f}",
                  str(T[f]["cc"]["yrs_pos"])] + [f"{T[f]['co']['by_year'].get(y, float('nan')):.4f}" for y in YEARS])
        for f in order)
    json.dump(out, open(OUT_JSON + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT_JSON + ".tmp", OUT_JSON)
    log(f"wrote {OUT_JSON}; peak rss {W.rss_gb():.2f} GB")
    return out

def um_rows(di, nd, v):
    ok = np.isfinite(v)
    return np.bincount(di[ok], v[ok], nd) / np.bincount(di[ok], minlength=nd)

def family_summary(T, DL, d2, blocks):
    fams = {}
    for f, r in T.items():
        if f.endswith("*"):
            continue
        fams.setdefault(r["family"], []).append(f)
    out = {}
    for fam in ["S", "A", "E"] + FAMS_NEW + ["R"]:
        fs = fams.get(fam, [])
        rec = {"n_xs": len(fs), "n_date_level": sum(1 for f, v in DL.items() if v["family"] == fam)}
        if fs:
            best = max(fs, key=lambda f: abs(T[f]["co"]["t"]) if np.isfinite(T[f]["co"]["t"]) else 0)
            bcc = max(fs, key=lambda f: abs(T[f]["cc"]["t"]) if np.isfinite(T[f]["cc"]["t"]) else 0)
            strong = [f for f in fs if abs(T[f]["co"]["t"]) > 3]
            rec.update({"best_co": best, "best_co_ic": T[best]["co"]["ic"][0], "best_co_t": T[best]["co"]["t"],
                        "best_co_same_sign_yrs": T[best]["co"]["yrs_same_sign"], "n_t3_co": len(strong),
                        "n_t3_cc": sum(1 for f in fs if abs(T[f]["cc"]["t"]) > 3), "best_cc": bcc,
                        "best_cc_ic": T[bcc]["cc"]["ic"][0], "best_cc_t": T[bcc]["cc"]["t"],
                        "median_same_sign_yrs_t3": float(np.median([T[f]["co"]["yrs_same_sign"] for f in strong])) if strong else None})
        dls = [f for f, v in DL.items() if v["family"] == fam]
        if dls:
            bd = max(dls, key=lambda f: abs(DL[f]["vs_x6_ic"]["t"] or 0))
            rec.update({"best_date_level": bd, "best_date_level_vs_x6_ic": DL[bd]["vs_x6_ic"]})
        out[fam] = rec
    return out

# ================================================================================================= report
def f4(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.4f}"

def ict(T, f, leg="co"):
    r = T[f][leg]
    return f"{r['ic'][0]:+.4f} (t {r['t']:+.1f})"

def evs_ci(e, leg):
    v = e[leg]
    return "n/a" if v[1] is None else f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"

def ic_pairs(T, fs):
    """compact IC table, two features per row."""
    fs = [f for f in fs if f in T]
    cell = lambda f: [f, f"{T[f]['co']['ic'][0]:+.4f}", f"{T[f]['co']['t']:+.1f}", f"{T[f]['cc']['ic'][0]:+.4f}",
                      f"{T[f]['cc']['t']:+.1f}"]
    rows = []
    for k in range(0, len(fs), 2):
        rows.append(cell(fs[k]) + (cell(fs[k + 1]) if k + 1 < len(fs) else [""] * 5))
    return W.tbl(["feature", "IC co", "t", "IC cc", "t"] * 2, rows)

def ev_table(E, names):
    rows = [[e["name"], f"{e['n_events']:,}", evs_ci(e, "co"), evs_ci(e, "cc")] for e in E if e["name"] in names]
    return W.tbl(["event (t10, 2017-2025)", "events", "next excess y_co bp [CI]", "next excess y_cc bp [CI]"], rows)

def render(A):
    T, F, DL = A["ic"], A["families"], A["date_level"]
    d2 = V.new_dict()
    E = {e["name"]: e for e in A["events"]}
    S = list(A["sector_level"].values())[0]
    L = ["# M-023 feature audit: what predicts tomorrow's return? (generated by code/feature_audit.py)", "",
         f"Run {A['generated'][:16]} SGT on t10 rows (dv20 >= $10M, close >= $5) {A['first']}..{A['last']}: {A['rows_eval']:,} "
         f"symbol-days, {A['dates']:,} sessions. IC = mean daily Spearman correlation between a feature (as the model sees it: "
         "its within-date rank) and the next-session return. y_co = close t -> open t+1 (the model's leg, 'overnight'); y_cc = "
         "close t -> close t+1 ('tomorrow'). t = Newey-West (5) t of the daily IC; [CI] = 21-session block bootstrap. |t| > 3 "
         "= reliable; an IC of 0.01-0.03 is normal at one day (published 1-day ceiling ~0.067). Excess = return minus that "
         "day's t10 equal-weight mean, bp. Full table (IC by year, ICIR, all 164 rows): results/feature_audit.json "
         "(`ic`, `ic_table_csv`); definitions: results/feature_dictionary_v2.json. Challenger models: results/WF_V2_REPORT.md.", ""]
    sec_co, sec_cc = S["co"], S["cc"]
    L += ["## Verdict (plain English)", "",
          f"- **Sector going up -> stock up tomorrow? Not usefully.** Today's 3 best sectors beat the 3 worst by {sec_co['top3_minus_bottom3_bp'][0]:+.1f} bp "
          f"overnight [{sec_co['top3_minus_bottom3_bp'][1]:+.1f}, {sec_co['top3_minus_bottom3_bp'][2]:+.1f}] and {sec_cc['top3_minus_bottom3_bp'][0]:+.1f} bp "
          f"close-to-close [{sec_cc['top3_minus_bottom3_bp'][1]:+.1f}, {sec_cc['top3_minus_bottom3_bp'][2]:+.1f}] - far below the 20 bp round-trip cost. "
          f"The reliable effect runs the other way inside an industry: today's industry leader lags tomorrow (ind_pct_r1 {ict(T, 'ind_pct_r1')} "
          f"overnight, {ict(T, 'ind_pct_r1', 'cc')} close-to-close).",
          f"- **Positive news? Mostly no.** Only the earnings reaction carries over: a positive earnings-day reaction is followed by "
          f"{evs_ci(E['earnings today, positive reaction'], 'co')} bp overnight, gone by the close ({evs_ci(E['earnings today, positive reaction'], 'cc')}). "
          f"Big up moves keep drifting overnight with or without an 8-K ({E['big UP move WITH an 8-K']['co'][0]:+.1f} / "
          f"{E['big UP move, no 8-K (3 sessions)']['co'][0]:+.1f} bp); insider buying and press releases add 0-3 bp (§5b).",
          f"- **Trend / relative strength? Yes, but X6 already has it.** 6-12-month strength is the steadiest trend signal "
          f"(r_12_1 {ict(T, 'r_12_1')}, positive 9/9 years; close-to-close {ict(T, 'r_12_1', 'cc')}). The IBD-style RS rating "
          f"({ict(T, 'rs_rating')}) is a near-copy of X6's momentum columns (|rho| > 0.7); residual momentum ({ict(T, 'resid_mom')}) "
          "is less correlated but the RS family still added nothing in the model (§5c, WF_V2_REPORT).",
          f"- **Nearing a moving average? No.** Approaching an MA predicts nothing (ap_sma50 {ict(T, 'ap_sma50')}); a pullback to a "
          f"rising 50-day earns {evs_ci(E['pullback to a rising SMA50 (from above, within 0.5 ATR)'], 'co')} bp overnight and "
          f"{evs_ci(E['pullback to a rising SMA50 (from above, within 0.5 ATR)'], 'cc')} close-to-close. Distance from the MA matters "
          "only as stretch (far above the 20-day reverts) or trend (above the 200-day helps) - X6 measures both already.",
          f"- **Strongest new signal: overnight persistence** - stocks that gapped up on most of the last 21 mornings keep doing it "
          f"(on_pos21 {ict(T, 'on_pos21')}, 9/9 years) but it is an overnight-only effect ({ict(T, 'on_pos21', 'cc')} close-to-close).",
          "- **What actually drives the next session** is unchanged from the base audit: closing near the day's low (clv_1d "
          f"{ict(T, 'clv_1d')}), 12-1 momentum, distance from the 52-week high, unusual volume - short-horizon reversal plus trend.",
          f"- **Redundancy:** {len(A['x8_pruned'])} of 86 new columns duplicate X6 or each other (|rho| > 0.7) and were pruned before any "
          f"model run; X8 = X6 + {len(A['x8_new_features'])}. Date-level columns (calendar, market state) cannot rank stocks; the "
          "only ones that measurably change how well X6 works describe the market's trend (equal-weight index vs its 50/200-day "
          "MAs, 21-day return, breadth): X6 does better in rising markets (§6). Calendar effects are not significant."] + wf_line() + [""]
    # 1 top 60
    L += ["## 1. Top 60 features by |t| vs y_co (+ = higher value, higher next return; (new) = this study; lead_gap* = industry "
          "leaders' r_1d minus own r_1d, audit-only)", ""]
    rows = []
    for i, f in enumerate(A["order_by_abs_t_co"][:60]):
        r = T[f]
        rows.append([i + 1, f + (" (new)" if r["new"] else ""), r["family"], W.ici(r["co"]["ic"]) if r["co"]["ic"][1] is not None
                     else f4(r["co"]["ic"][0]), f"{r['co']['t']:+.1f}", f"{r['co']['icir']:+.2f}",
                     f"{r['co']['yrs_pos']}/{r['co']['n_yrs']}", f4(r["cc"]["ic"][0]), f"{r['cc']['t']:+.1f}",
                     f"{r['cc']['yrs_pos']}/{r['cc']['n_yrs']}"])
    L += W.tbl(["#", "feature", "fam", "IC y_co [CI]", "t", "ICIR", "yrs>0", "IC y_cc", "t cc", "yrs>0 cc"], rows) + [""]
    # 2 deciles
    L += ["## 2. Decile profile, top 30 (mean next y_co, bp; within-date deciles D1 low..D10 high; '.' = empty for tied/binary values)", ""]
    rows = []
    for f in A["order_by_abs_t_co"][:30]:
        m, rho = A["deciles_top30"][f]["mean_y_co_bp"], A["deciles_top30"][f]["mono_rho"]
        rows.append([f] + ["." if v is None else f"{v:+.1f}" for v in m] + [f"{rho:+.2f}" if rho == rho else "n/a"])
    L += W.tbl(["feature"] + [f"D{i}" for i in range(1, 11)] + ["mono"], rows) + [""]
    # 3 clusters
    L += ["## 3. Redundancy clusters (every pair |Spearman| > 0.7, 300k-row t10 sample) and the X8 pruning rule (fixed before any "
          "model run, no label used): a cluster holding an X6 feature drops its new members; otherwise the new member with the "
          "widest support stays (share of rows with a non-modal value for columns with < 50 distinct values, else share of "
          "finite rows; ties -> dictionary order)", ""]
    rows = []
    for c in A["clusters"]["xs"] + [dict(c, x6_members=[]) for c in A["clusters"]["date_level"]]:
        nm = c["new_members"]
        if not nm:
            continue
        kept = [f for f in nm if f in A["x8_new_features"]]
        anchor = c["x6_members"][0] if c["x6_members"] else (kept[0] if kept else c["members"][0])
        why = (f"X6 holds {', '.join(c['x6_members'][:2])}: " if c["x6_members"] else "") + ECON.get(anchor, "")
        rows.append([", ".join(c["members"]), ", ".join(kept) or "none (X6 has it)", why])
    L += W.tbl(["cluster", "X8 keeps", "economic reason"], rows)
    old_only = [c for c in A["clusters"]["xs"] if not c["new_members"]]
    L += ["", f"Base-only clusters ({len(old_only)}): " + "; ".join("{" + ", ".join(c["members"]) + "}" for c in old_only) + ".", ""]
    # 4 families
    L += ["## 4. Family summary (cross-sectional columns; stability = years with the pooled sign, of 9)", ""]
    rows = []
    for fam, r in F.items():
        if r.get("n_xs"):
            rows.append([fam + (" (new)" if fam in FAMS_NEW else ""), r["n_xs"], f"{r['best_co']} {f4(r['best_co_ic'])} (t {r['best_co_t']:+.1f})",
                         f"{r['best_co_same_sign_yrs']}/9", r["n_t3_co"], f"{r['best_cc']} {f4(r['best_cc_ic'])} (t {r['best_cc_t']:+.1f})",
                         r["n_t3_cc"]])
        elif r.get("best_date_level"):
            x = r["best_date_level_vs_x6_ic"]
            rows.append([fam + (" (new)" if fam in FAMS_NEW else ""), f"0 (+{r['n_date_level']} date-level)",
                         f"date-level only; best conditioner {r['best_date_level']} (rho with X6 daily IC {x['rho']:+.3f}, t {x['t']:+.1f})",
                         "", "", "", ""])
    L += W.tbl(["family", "n", "best vs y_co", "stable", "|t|>3 co", "best vs y_cc", "|t|>3 cc"], rows) + [""]
    # 5 owner hypotheses
    L += ["## 5. The owner's four hypotheses", "### 5a. 'The sector is going up'",
          f"Sector level (11 sectors a day, next-day sector excess return): mean daily Spearman between today's sector move and "
          f"tomorrow's sector excess {sec_co['rho'][0]:+.3f} [{sec_co['rho'][1]:+.3f}, {sec_co['rho'][2]:+.3f}] overnight (t {sec_co['t']:+.1f}) and "
          f"{sec_cc['rho'][0]:+.3f} [{sec_cc['rho'][1]:+.3f}, {sec_cc['rho'][2]:+.3f}] close-to-close (t {sec_cc['t']:+.1f}). Stock level: the "
          "sector's or industry's own move (sec_r*, ind_r*), the industry leaders' move (ind_lead_r1) and sector breadth/momentum "
          "rank are all |t| < 3 vs y_co; the within-industry rank (ind_pct_r1, r1_vs_ind) is the reliable, negative one - "
          "the market fades the industry's winner of the day. **Verdict: a sector's rise today carries into tomorrow by ~3 bp "
          "overnight (detectable, far below cost) and not at all close-to-close.**", ""]
    L += ic_pairs(T, ["sec_r1", "sec_r5", "sec_r21", "sec_r63", "ind_r1", "ind_r5", "ind_lead_r1", "lead_gap*", "ind_pct_r1",
                      "r1_vs_ind", "sec_breadth50", "sec_mom_rank"]) + [""]
    L += ["### 5b. 'Positive news' (EDGAR 8-K timing, earnings reactions, Form 4 insider buying; covered names = 53% of t10 rows)",
          "The only news effect that survives is the earnings-reaction drift on the next overnight leg (pead_ear1 "
          f"{ict(T, 'pead_ear1')}); it fades by the next close. Big up moves continue overnight whether or not an 8-K explains them "
          "(Chan's no-news reversal does not show at one day). Insider purchases are not a next-day signal (event means ~0; the "
          f"rank IC of ins_buy5 is {ict(T, 'ins_buy5')}). **Verdict: news adds a few bp overnight around earnings, nothing tradeable "
          "after costs on its own.**", ""]
    L += ic_pairs(T, ["pead_ear1", "pead_ear3", "pead_av1", "pr_1d", "bm_nonews", "bm_news", "ins_net90", "ins_buy5",
                      "ins_cluster", "days_since_8k"]) + [""]
    L += ev_table(A["events"], ["earnings today, positive reaction", "earnings today, negative reaction",
                                "earnings in last 3 sessions, reaction > +5%", "earnings in last 3 sessions, reaction < -5%",
                                "big UP move, no 8-K (3 sessions)", "big DOWN move, no 8-K", "big UP move WITH an 8-K",
                                "big DOWN move WITH an 8-K", "press release / Reg FD 8-K today",
                                "insider purchase filed in last 5 sessions", "cluster insider buying (>= 3 buyers, 30 days)"]) + [""]
    L += ["### 5c. 'Trend / relative strength'",
          f"Medium-term strength works on both legs and in 8-9 of 9 years. rs_rating, days_x200 and ma_stack sit in X6's momentum "
          f"cluster (with r_126d/px_sma200); residual and intermediate momentum are less correlated and stay in X8. Short-term RS acceleration (the Cockpit 'Accel') is slightly "
          f"negative ({ict(T, 'rs_accel')}); an RS line at a 52-week high helps overnight but hurts close-to-close "
          f"({evs_ci(E['RS line at a 52-week high'], 'cc')} bp). (rs_1w/1m/3m/6m are rank-identical to r_5d/r_21d/r_63d/r_126d.) "
          "**Verdict: trend helps a little every day, and X6 already uses it.**", ""]
    L += ic_pairs(T, ["r_12_1", "r_126d", "rs_rating", "resid_mom", "int_mom", "rsl_52wh", "rs_accel", "r21_vs_sec", "max5",
                      "r_21d"]) + [""]
    L += ev_table(A["events"], ["RS rating >= 90", "RS rating <= 10", "RS line at a 52-week high"]) + [""]
    L += ["### 5d. 'Nearing a moving average'",
          f"Approach (ap_sma*), proximity flags (near_sma*), crosses (x_sma*) and the stacked-trend score add nothing beyond trend; "
          f"the one notable setup effect is negative - losing the 200-day costs {evs_ci(E['close crossed BELOW SMA200 today'], 'cc')} bp "
          "close-to-close. Stretch above the 20-day reverts (d_sma20, bb_pctb) and sitting above the 200-day helps (d_sma200), "
          "but X6's px_sma20/px_sma200 already carry both. **Verdict: 'nearing an MA' is not a next-day edge.**", ""]
    L += ic_pairs(T, ["ap_sma20", "ap_sma50", "ap_sma200", "near_sma20", "near_sma50", "near_sma200", "x_sma50_1", "x_sma200_1",
                      "d_sma20", "d_sma200", "bb_pctb", "ma_stack"]) + [""]
    L += ev_table(A["events"], ["pullback to a rising SMA50 (from above, within 0.5 ATR)", "pullback to SMA20 in a fully stacked uptrend",
                                "pullback to SMA200 from above", "rally up to SMA50 from below", "close crossed ABOVE SMA50 today",
                                "close crossed BELOW SMA50 today", "close crossed ABOVE SMA200 today",
                                "close crossed BELOW SMA200 today"]) + [""]
    # 6 date-level
    L += ["## 6. Date-level columns (one value per day: they cannot rank stocks, only change how well X6 works)", "",
          "rho (t) of the column vs X6's out-of-sample daily IC and top-10 excess, and vs the market's next overnight return "
          "(t10 equal-weight y_co); flags: X6 top-10 excess on flag days minus other days, bp [CI] (days). Base R-block rows "
          "shown only where some |t| >= 3 (all in results/feature_audit.json `date_level`).", ""]
    rows = []
    for f, r in DL.items():
        if not r["new"] and max(abs(r[k]["t"] or 0) for k in ("vs_x6_ic", "vs_x6_top10", "vs_mkt_co")) < 3:
            continue
        fl = r.get("flag")
        rows.append([f + (" (new)" if r["new"] else ""), r["family"], rho_t(r["vs_x6_ic"]), rho_t(r["vs_x6_top10"]),
                     rho_t(r["vs_mkt_co"]), (f"{fl['x6_top10']['diff'] * 1e4:+.1f} [{fl['x6_top10']['lo'] * 1e4:+.1f}, "
                                             f"{fl['x6_top10']['hi'] * 1e4:+.1f}] ({fl['x6_top10']['n_days']})") if fl else ""])
    L += W.tbl(["column", "fam", "vs X6 IC", "vs X6 top-10", "vs market y_co", "flag: X6 top-10 diff"], rows) + [""]
    L += ["Aliases not stored (rank-identical within a date to a base column): rs_1w/rs_1m/rs_3m/rs_6m = r_5d/r_21d/r_63d/r_126d; "
          "RS-line 21-day change = r_21d; sector-relative 5-day rank = r_5d_vs_sec; sector r_21d minus market = sec_r21; "
          "n_up_21 = up_share_21; earnings-soon flag = earn_tonight; day of week = dow (reused in X7_CAL)."]
    return L

def wf_line():
    """one verdict line from the challenger walk-forward, when it exists."""
    p = os.path.join(ROOT, "results", "walkforward_v2.json")
    if not os.path.exists(p):
        return []
    R = json.load(open(p))
    P = lambda n: R["results"][n]["paired"]["X6"]
    on, x8 = P("X7_ON"), P("X8")
    newc = [n for n, g in R["gates"].items() if g.get("new_candidate")]
    return [f"- **In the model (results/WF_V2_REPORT.md, identical 9 folds):** {'no family' if not newc else ', '.join(newc)} beats X6 on "
            f"both pre-registered tests. Overnight persistence lifts the IC by {on['ic_co']['mean']:+.4f} [{on['ic_co']['lo']:+.4f}, "
            f"{on['ic_co']['hi']:+.4f}] but not the top-10 book ({on['top10_ex_co']['mean'] * 1e4:+.1f} bp/day); all 59 pruned new columns "
            f"together (X8) change the top-10 book by {x8['top10_ex_co']['mean'] * 1e4:+.1f} bp/day [{x8['top10_ex_co']['lo'] * 1e4:+.1f}, "
            f"{x8['top10_ex_co']['hi'] * 1e4:+.1f}]."]

ECON = {
    "r_1d": "today's move; ranking it inside the sector barely re-orders names",
    "r_5d": "the 5-day move; sector/industry adjustments barely re-order names",
    "r_10d": "stretch above the 20-day average, in %, ATR or Bollinger units",
    "r_21d": "the one-month trend measured four ways",
    "vol_z_1d": "today's volume surprise (z-score, ratio or dollar z)",
    "vol_z_5": "a multi-day volume surprise",
    "dist_52wh": "distance from the 52-week high (% or ATR units)",
    "r_126d": "the 6-12-month trend; the RS rating is a weighted sum of the same returns",
    "max_ret_21": "recent lottery-like spikes (MAX vs MAX5)",
    "pr_1d": "the press-release/Reg FD event itself; n_8k_1d/f701_1d are its base-E twins (not in X6)",
    "pead_av1": "attention on earnings day; the 2.02 flag is the same event",
    "sec_r21": "the sector's 1-month return; breadth and the sector rank are transforms of it",
    "ind_r1": "the industry median move already contains its leaders' move",
    "ind_pct_r1": "rank inside the industry is the robust form of within-industry reversal",
    "pead_ear2": "earnings reaction within 2 sessions (3-session window = same events)",
    "ins_nbuy30": "count of distinct buyers carries the cluster-buy flag",
    "breadth_thr": "5-day breadth change moves with the 5-day market return",
    "idx_d50": "index stretch vs its 50-day = 21-day market return and breadth",
    "idx_d200": "index vs its 200-day = share of names above their 200-day",
    "qqq_r1": "QQQ and SMH move together; QQQ is the broader proxy",
}

def rho_t(r):
    return "n/a" if r["rho"] is None else f"{r['rho']:+.3f} ({r['t']:+.1f})"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    A = json.load(open(OUT_JSON)) if a.report_only else compute()
    if not a.compute_only:
        L = render(A)
        open(OUT_MD, "w").write("\n".join(L) + "\n")
        log(f"wrote {OUT_MD} ({len(L)} lines)")

if __name__ == "__main__":
    main()
