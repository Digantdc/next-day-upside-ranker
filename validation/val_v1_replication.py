"""V1 Replication from the developer's out-of-sample preds (validator's own metric code and tie rule)."""
import json, os
import numpy as np
import pandas as pd
from val_common import (P, VAL, YEARS, NS, COSTS, log, dump, load_preds, dense, daily_ic, nw_t, MBB, alpha_tiekey,
                        ranked, day_mean, universe_mean, matched_rate)

CFGS = ["X6", "X1", "L1", "B6", "B3"]
TOL_IC, TOL_BP = 0.002, 2.0
df = load_preds(["atr_pct14", "y_co", "y_cc", "y_oo", "hit3", "hit3_co"] + CFGS)
ud, di = dense(df.date)
nd = len(ud)
log(f"preds t10 rows {len(df):,}, dates {nd}")
yrs = ud.year.to_numpy()
B = MBB(nd, seed=11)
tk = alpha_tiekey(df.symbol.to_numpy())
tk_rev = -tk
tk_rand = np.random.default_rng(99).permutation(len(tk))  # random tie key (per row)
U = {k: universe_mean(di, nd, df[k].to_numpy()) for k in ("y_co", "y_cc", "y_oo")}
atr = df.atr_pct14.to_numpy()
mh_cc = matched_rate(di, nd, atr, df.hit3.to_numpy())
mh_co = matched_rate(di, nd, atr, df.hit3_co.to_numpy())
mh_cc20 = matched_rate(di, nd, atr, df.hit3.to_numpy(), bins=20)
dev = json.load(open(os.path.join(P, "results", "walkforward_m023.json")))["results"]

out = {"meta": {"rows_t10": int(len(df)), "dates": nd, "first": str(ud[0].date()), "last": str(ud[-1].date()),
                "tie_rule": "alphabetical symbol (ascending); sensitivity: reverse alphabetical and random per-row key",
                "universe_mean_bp": {k: float(np.nanmean(v) * 1e4) for k, v in U.items()},
                "tolerance": {"ic": TOL_IC, "bp": TOL_BP}}, "configs": {}}
daily_ex10 = {}
for c in CFGS:
    sc = df[c].to_numpy(np.float64)
    r = {"ic": {}, "books": {}, "ties": {}, "compare": {}}
    for lab in ("y_co", "y_cc"):
        ic = daily_ic(di, nd, sc, df[lab].to_numpy())
        ci = B.ci(ic)
        by = {int(y): float(np.nanmean(ic[yrs == y])) for y in YEARS}
        r["ic"][lab] = {"mean": ci, "nw_t": nw_t(ic), "years_pos": int(sum(v > 0 for v in by.values())), "by_year": by}
    order, pos = ranked(di, sc, tk)
    order_r, pos_r = ranked(di, sc, tk_rev)
    order_x, pos_x = ranked(di, sc, tk_rand)
    s_sorted = sc[order]
    for N in NS:
        pk = order[pos < N]
        raw_co = day_mean(di, nd, pk, df.y_co); raw_cc = day_mean(di, nd, pk, df.y_cc); raw_oo = day_mean(di, nd, pk, df.y_oo)
        ex_co, ex_cc, ex_oo = raw_co - U["y_co"], raw_cc - U["y_cc"], raw_oo - U["y_oo"]
        h_cc = day_mean(di, nd, pk, df.hit3); h_co = day_mean(di, nd, pk, df.hit3_co)
        m_cc = day_mean(di, nd, pk, mh_cc); m_co = day_mean(di, nd, pk, mh_co); m_cc20 = day_mean(di, nd, pk, mh_cc20)
        bk = {"n_picks": int(len(pk)), "ex_co": B.ci(ex_co, 1e4), "ex_cc": B.ci(ex_cc, 1e4), "ex_oo": B.ci(ex_oo, 1e4),
              "raw_co": B.ci(raw_co, 1e4)}
        for cst in COSTS:
            bk[f"net_ex_co_{int(cst * 1e4)}"] = B.ci(ex_co - cst, 1e4)
            bk[f"net_raw_co_{int(cst * 1e4)}"] = B.ci(raw_co - cst, 1e4)
        bk["hit_cc"] = float(np.nanmean(h_cc)); bk["matched_cc"] = float(np.nanmean(m_cc))
        bk["hit_co"] = float(np.nanmean(h_co)); bk["matched_co"] = float(np.nanmean(m_co))
        bk["ratio_cc"] = B.ratio(h_cc, m_cc); bk["ratio_co"] = B.ratio(h_co, m_co)
        bk["ratio_cc_20bins"] = float(np.nanmean(h_cc) / np.nanmean(m_cc20))
        # tie sensitivity
        alt = {}
        for nm, (o2, p2) in (("reverse_alpha", (order_r, pos_r)), ("random", (order_x, pos_x))):
            e2 = day_mean(di, nd, o2[p2 < N], df.y_co) - U["y_co"]
            alt[nm] = float(np.nanmean(e2) * 1e4)
        d_sorted = di[order]
        # boundary tie: the N-th and (N+1)-th ranked rows of a date share the same score
        a = (pos == N - 1); b_ = (pos == N)
        ia, ib = np.flatnonzero(a), np.flatnonzero(b_)
        da, db = d_sorted[ia], d_sorted[ib]
        common, xa, xb = np.intersect1d(da, db, return_indices=True)
        tie_days = int((s_sorted[ia[xa]] == s_sorted[ib[xb]]).sum())
        bk["ties"] = {"boundary_tie_days": tie_days, "share_days": tie_days / nd, "ex_co_alt_bp": alt,
                      "max_abs_diff_bp": float(max(abs(v - bk["ex_co"]["est"]) for v in alt.values()))}
        r["books"][N] = bk
        if N == 10:
            daily_ex10[c] = ex_co
    # compare with the developer's numbers
    dv = dev[c]
    cmp = {"ic_y_co": [dv["ic"]["y_co"]["mean"][0], r["ic"]["y_co"]["mean"]["est"]],
           "ic_y_cc": [dv["ic"]["y_cc"]["mean"][0], r["ic"]["y_cc"]["mean"]["est"]]}
    for N in NS:
        dp = dv["books"][str(N)]["pooled"]
        cmp[f"top{N}_ex_co_bp"] = [dp["ex_co"][0] * 1e4, r["books"][N]["ex_co"]["est"]]
        cmp[f"top{N}_ex_cc_bp"] = [dp["ex_cc"][0] * 1e4, r["books"][N]["ex_cc"]["est"]]
        cmp[f"top{N}_net20_bp"] = [dp["net_ex_co_20"][0] * 1e4, r["books"][N]["net_ex_co_20"]["est"]]
        cmp[f"top{N}_ratio_cc"] = [dp["hit_ratio_cc"], r["books"][N]["ratio_cc"]["est"]]
        cmp[f"top{N}_ratio_co"] = [dp["hit_ratio_co"], r["books"][N]["ratio_co"]["est"]]
    flags = {}
    for k, (a_, b2) in cmp.items():
        tol = TOL_IC if k.startswith("ic") else (TOL_BP if k.endswith("_bp") else 0.02)
        flags[k] = {"dev": a_, "val": b2, "diff": b2 - a_, "within_tol": bool(abs(b2 - a_) <= tol)}
    r["compare"] = flags
    out["configs"][c] = r
    log(f"{c}: IC co {r['ic']['y_co']['mean']['est']:+.4f} (dev {cmp['ic_y_co'][0]:+.4f}); top10 ex co "
        f"{r['books'][10]['ex_co']['est']:+.1f} (dev {cmp['top10_ex_co_bp'][0]:+.1f}); ratio cc {r['books'][10]['ratio_cc']['est']:.2f}")
# paired vs B6 (top-10 excess y_co), N = 3/5/10/20 for X6
out["paired_vs_B6_top10"] = {}
for c in CFGS:
    if c == "B6":
        continue
    d = daily_ex10[c] - daily_ex10["B6"]
    out["paired_vs_B6_top10"][c] = B.ci(d, 1e4)
    dvp = dev[c]["paired"]["B6"]
    out["paired_vs_B6_top10"][c]["dev"] = {"mean": dvp["mean"] * 1e4, "lo": dvp["lo"] * 1e4, "hi": dvp["hi"] * 1e4, "p": dvp["p"]}
dump(out, "v1_replication.json")
