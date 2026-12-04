"""V7 Acceptance window (touched ONCE). Frozen X6 (3 seeds: 1, 2, 3), trained on t2 rows dated <= 2025-12-30 (early stopping
on the last 10% of training dates, 1-session purge), scores every row dated >= 2026-01-01, evaluated on t10 rows.

  --dry-run : identical pipeline on the 2025 pseudo-window (train <= 2024-12-30); never loads 2026 rows.
  --final   : the single acceptance run; refuses to run if validation/acceptance.json already exists.
"""
import os, sys, json, time, getpass
import numpy as np
import pandas as pd
from val_common import (VAL, ACC, NS, COSTS, log, dump, read_dataset, dense, daily_ic, nw_t, MBB, alpha_tiekey, ranked,
                        day_mean, universe_mean, matched_rate, rank_within)
import val_x6
from val_x6 import build, bounds, split_rows, fit, predict, FEATS, LATE
val_x6.BATCHED = False    # in-memory feed (lower peak RSS than the batched iterator in the 2025 dry runs; identical predictions)

mode = sys.argv[1] if len(sys.argv) > 1 else ""
assert mode in ("--dry-run", "--final"), "usage: val_v7_acceptance.py --dry-run | --final"
FINAL = mode == "--final"
ACC_JSON = os.path.join(VAL, "acceptance.json")
if FINAL and os.path.exists(ACC_JSON):
    sys.exit("acceptance.json exists: the acceptance window has already been touched; refusing to run again")
started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
cmd = "cd validation && OMP_NUM_THREADS=6 python3 -u val_v7_acceptance.py " + mode
if FINAL:   # record the touch before any 2026 row is read
    json.dump({"status": "started", "command": cmd, "started": started}, open(ACC_JSON + ".lock", "w"))
test_first, test_last = ("2026-01-01", "2099-12-31") if FINAL else ("2025-01-01", "2025-12-31")
X, XL, aux, cal = build(include_acceptance=FINAL, late_lag=True)
late_idx = [FEATS.index(c) for c in LATE]
i0, i1, lt = bounds(aux, cal, test_first, min(pd.Timestamp(test_last), cal[-1]), purge=1)
expect_last_train = "2025-12-30" if FINAL else "2024-12-30"
assert str(cal[lt].date()) == expect_last_train, (str(cal[lt].date()), expect_last_train)
y = aux["y_co_x"]
fr, vr, te, b = split_rows(aux, y, i0, i1, lt)
assert aux["di"][fr].max() < aux["di"][vr].min() and aux["di"][vr].max() <= lt < aux["di"][te].min()
b.update({"fit_first": str(cal[aux["di"][fr[0]]].date()), "fit_last": str(cal[b["fit_last_di"]].date()),
          "val_first": str(cal[b["val_first_di"]].date()), "train_last": str(cal[lt].date()),
          "test_first": str(cal[i0].date()), "test_last": str(cal[i1].date())})
log(f"bounds {b}")
seeds, sc, scp = {}, [], []
Xte = X[te]
Xp = Xte.copy()
Xp[:, late_idx] = XL[te]
del XL
for s in (1, 2, 3):
    bst, info = fit(X, y, fr, vr, seed=s)
    sc.append(predict(bst, Xte))
    scp.append(predict(bst, Xp))
    seeds[s] = info
    log(f"seed {s}: best it {info['best_iteration']} ({info['seconds']}s)")
    del bst
del X, Xte, Xp
te_df = pd.DataFrame({"date": aux["date"][te], "symbol": aux["symbol"][te], "t10": aux["t10"][te], "dv20": aux["dv20"][te],
                      "close": aux["close"][te], "y_co": aux["y_co"][te], "y_cc": aux["y_cc"][te], "y_oo": aux["y_oo"][te],
                      "hit3": aux["hit3"][te], "hit3_co": aux["hit3_co"][te],
                      "X6_s1": sc[0], "X6_s2": sc[1], "X6_s3": sc[2]})
te_df["symbol"] = te_df.symbol.astype(str)
te_df["X6"] = (te_df.X6_s1 + te_df.X6_s2 + te_df.X6_s3) / 3
te_df["X6_pert"] = (scp[0] + scp[1] + scp[2]) / 3      # late-sensitive features from t-1 (15:40 proxy upper bound)
del aux
# benchmark inputs (raw features of the test window)
rf = read_dataset(["r_5d", "atr_pct14", "clv_1d", "r_12_1", "t10"], date_min=test_first,
                  date_max_excl=(None if FINAL else ACC))
te_df = te_df.merge(rf[["date", "symbol", "r_5d", "atr_pct14", "clv_1d", "r_12_1"]].assign(symbol=lambda d: d.symbol.astype(str)),
                    on=["date", "symbol"], how="left", validate="one_to_one")
del rf
ev_all = te_df[te_df.t10 == 1].sort_values(["date", "symbol"]).reset_index(drop=True)
n_nolabel = int((~np.isfinite(ev_all.y_co)).sum())
ev = ev_all[np.isfinite(ev_all.y_co)].reset_index(drop=True)
ud, di = dense(ev.date); nd = len(ud)
months = ud.to_period("M").astype(str).to_numpy()
B = MBB(nd, seed=71)
tk = alpha_tiekey(ev.symbol.to_numpy())
U = {k: universe_mean(di, nd, ev[k].to_numpy()) for k in ("y_co", "y_cc", "y_oo")}
# benchmarks: B6 = mean within-date t10 pct rank(-r_5d, atr_pct14); B3 = -clv_1d; B4 = r_12_1
okb6 = np.isfinite(ev.r_5d) & np.isfinite(ev.atr_pct14)
b6 = np.full(len(ev), np.nan)
b6[okb6.to_numpy()] = (rank_within(di[okb6.to_numpy()], -ev.r_5d.to_numpy()[okb6.to_numpy()]) +
                       rank_within(di[okb6.to_numpy()], ev.atr_pct14.to_numpy()[okb6.to_numpy()])) / 2
ev["B6"] = b6; ev["B3"] = -ev.clv_1d; ev["B4"] = ev.r_12_1
mh_cc = matched_rate(di, nd, ev.atr_pct14.to_numpy(), ev.hit3.to_numpy())
mh_co = matched_rate(di, nd, ev.atr_pct14.to_numpy(), ev.hit3_co.to_numpy())
res = {"meta": {"mode": mode, "command": cmd, "started": started, "user": getpass.getuser(), "bounds": b, "seeds": seeds,
                "t10_rows_evaluated": int(len(ev)), "t10_rows_without_label_excluded": n_nolabel, "dates": nd,
                "first": str(ud[0].date()), "last": str(ud[-1].date()),
                "universe_mean_bp": {k: float(np.nanmean(v) * 1e4) for k, v in U.items()}}, "configs": {}}
daily10 = {}
ev["X6_dv50_px20"] = np.where((ev.dv20 >= 50e6) & (ev.close >= 20), ev.X6, np.nan)   # restricted-universe book
for c in ("X6", "X6_s1", "X6_s2", "X6_s3", "X6_pert", "X6_dv50_px20", "B6", "B3", "B4"):
    s = ev[c].to_numpy(np.float64)
    r = {"ic": {}, "books": {}, "by_month": {}}
    for lab in ("y_co", "y_cc"):
        ic = daily_ic(di, nd, s, ev[lab].to_numpy())
        r["ic"][lab] = {"mean": B.ci(ic), "nw_t": nw_t(ic),
                        "months_pos": int(sum(np.nanmean(ic[months == m]) > 0 for m in np.unique(months))),
                        "n_months": int(len(np.unique(months)))}
        if lab == "y_co":
            icco = ic
    o, p = ranked(di, s, tk)
    for N in NS:
        pk = o[p < N]
        raw = day_mean(di, nd, pk, ev.y_co)
        ex = raw - U["y_co"]
        bk = {"ex_co": B.ci(ex, 1e4), "ex_cc": B.ci(day_mean(di, nd, pk, ev.y_cc) - U["y_cc"], 1e4),
              "ex_oo": B.ci(day_mean(di, nd, pk, ev.y_oo) - U["y_oo"], 1e4), "raw_co": B.ci(raw, 1e4)}
        for cst in COSTS:
            bk[f"net_ex_co_{int(cst * 1e4)}"] = B.ci(ex - cst, 1e4)
        hc, hco = day_mean(di, nd, pk, ev.hit3), day_mean(di, nd, pk, ev.hit3_co)
        mc, mco = day_mean(di, nd, pk, mh_cc), day_mean(di, nd, pk, mh_co)
        bk["hit_cc"] = float(np.nanmean(hc)); bk["matched_cc"] = float(np.nanmean(mc)); bk["ratio_cc"] = B.ratio(hc, mc)
        bk["hit_co"] = float(np.nanmean(hco)); bk["matched_co"] = float(np.nanmean(mco)); bk["ratio_co"] = B.ratio(hco, mco)
        r["books"][N] = bk
        if N == 10:
            daily10[c] = ex
            for m in np.unique(months):
                w = months == m
                r["by_month"][m] = {"days": int(w.sum()), "ic_y_co": float(np.nanmean(icco[w])),
                                    "top10_ex_co_bp": float(np.nanmean(ex[w]) * 1e4),
                                    "top10_net20_bp": float(np.nanmean(ex[w] - 0.002) * 1e4)}
            if c == "X6":
                picks = ev.iloc[pk][["date", "symbol", "X6", "close", "dv20", "y_co", "y_cc"]].copy()
                picks["rank"] = p[p < 10] + 1
    res["configs"][c] = r
    log(f"{c}: IC co {r['ic']['y_co']['mean']['est']:+.4f} [{r['ic']['y_co']['mean']['lo']:+.4f},{r['ic']['y_co']['mean']['hi']:+.4f}], "
        f"top10 ex co {r['books'][10]['ex_co']['est']:+.1f} [{r['books'][10]['ex_co']['lo']:+.1f},{r['books'][10]['ex_co']['hi']:+.1f}], "
        f"net20 {r['books'][10]['net_ex_co_20']['est']:+.1f}, ratio cc {r['books'][10]['ratio_cc']['est']:.2f}")
res["paired_X6_minus_B6_top10"] = B.ci(daily10["X6"] - daily10["B6"], 1e4)
res["paired_X6_minus_B3_top10"] = B.ci(daily10["X6"] - daily10["B3"], 1e4)
res["seed_rank_rho"] = {f"s{a}~s{b_}": float(np.nanmean(daily_ic(di, nd, ev[f"X6_s{a}"].to_numpy(), ev[f"X6_s{b_}"].to_numpy())))
                        for a, b_ in ((1, 2), (1, 3), (2, 3))}
x = res["configs"]["X6"]
ic = x["ic"]["y_co"]["mean"]; n20 = x["books"][10]["net_ex_co_20"]; pv = res["paired_X6_minus_B6_top10"]
res["gates_2026"] = {
    "S1": {"pass": bool(ic["est"] >= 0.02 and ic["lo"] > 0), "ic": ic["est"], "lo": ic["lo"],
           "note": "years-positive part not applicable to a <1-year window; months positive reported"},
    "S2": {"pass": bool(n20["est"] >= 10 and n20["lo"] > 0), "net20": n20["est"], "lo": n20["lo"]},
    "S3": {"pass": bool(x["books"][10]["ratio_cc"]["est"] >= 1.5), "ratio_cc": x["books"][10]["ratio_cc"]["est"]},
    "S4": {"pass": bool(pv["est"] > 0 and pv["p"] < 0.05), "diff_bp": pv["est"], "p": pv["p"]}}
res["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
log(f"gates: {res['gates_2026']}")
te_df.to_parquet(os.path.join("/private/tmp/claude-501/-Users-digant-Trading-View/da538403-8fd1-474b-a79c-9480f15cd5b7/scratchpad/val",
                              "acceptance_scores_t2.parquet" if FINAL else "dryrun_scores_t2.parquet"), index=False)
if FINAL:
    picks.sort_values(["date", "rank"]).to_csv(os.path.join(VAL, "acceptance_picks.csv"), index=False)
    dump(res, "acceptance.json")
    os.remove(ACC_JSON + ".lock")
else:
    dump(res, "v7_dryrun_2025.json")
