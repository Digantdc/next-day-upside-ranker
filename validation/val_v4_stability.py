"""V4 Multiple testing and stability: deflated Sharpe (M = 6 ML trials and M = 14), plain SR t, block-bootstrap CI of the
annualised Sharpe, PBO-style rank checks (per-year and CSCV), seed stability (validator refits 2023-2025), turnover."""
import os, json, math, itertools, statistics
import numpy as np
import pandas as pd
from val_common import (P, VAL, SCR, YEARS, NS, log, dump, load_preds, dense, daily_ic, MBB, alpha_tiekey, ranked,
                        day_mean, universe_mean, nw_t)

ALL = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "L1", "X1", "X2", "X3", "X4", "X5", "X6"]
ML6 = ["L1", "X1", "X2", "X3", "X5", "X6"]
df = load_preds(["y_co"] + ALL)
ud, di = dense(df.date); nd = len(ud)
tk = alpha_tiekey(df.symbol.to_numpy())
U = universe_mean(di, nd, df.y_co.to_numpy())
B = MBB(nd, seed=41)
series = {}
for c in ALL:
    o, p = ranked(di, df[c].to_numpy(np.float64), tk)
    for N in (5, 10):
        raw = day_mean(di, nd, o[p < N], df.y_co)
        series[(c, N, "raw_net20")] = raw - 0.002
        series[(c, N, "ex_net20")] = raw - U - 0.002
    if c == "X6":
        o10 = o[p < 10]
log("book series built")
gam = 0.5772156649
ndist = statistics.NormalDist()


def sr(x):
    x = x[np.isfinite(x)]
    return x.mean() / x.std(ddof=1)


def dsr(x, trial_srs):
    x = x[np.isfinite(x)]
    T = len(x)
    s = sr(x)
    g3 = float(pd.Series(x).skew()); g4 = float(pd.Series(x).kurt()) + 3.0
    M = len(trial_srs)
    v = float(np.var(trial_srs, ddof=1))
    sr0 = math.sqrt(v) * ((1 - gam) * ndist.inv_cdf(1 - 1 / M) + gam * ndist.inv_cdf(1 - 1 / (M * math.e)))
    z = (s - sr0) * math.sqrt(T - 1) / math.sqrt(max(1e-12, 1 - g3 * s + (g4 - 1) / 4 * s * s))
    return {"T": T, "sr_daily": s, "sr_ann": s * math.sqrt(252), "skew": g3, "kurt": g4, "M": M, "var_trial_sr": v,
            "sr0_daily": sr0, "sr0_ann": sr0 * math.sqrt(252), "dsr": ndist.cdf(z), "psr_vs_0": ndist.cdf(
                s * math.sqrt(T - 1) / math.sqrt(max(1e-12, 1 - g3 * s + (g4 - 1) / 4 * s * s)))}


out = {"dsr": {}, "sharpe": {}}
for N in (5, 10):
    for kind in ("raw_net20", "ex_net20"):
        x = series[("X6", N, kind)]
        for nm, trials in (("M6_ml", ML6), ("M14_all", ALL)):
            ts = [sr(series[(c, N, kind)]) for c in trials]
            out["dsr"][f"top{N}_{kind}_{nm}"] = dict(dsr(x, ts), trial_sr_daily=dict(zip(trials, np.round(ts, 4).tolist())))
        xs = x[np.isfinite(x)]
        bs = np.array([xs[i].mean() / xs[i].std(ddof=1) * math.sqrt(252) for i in MBB(len(xs), seed=43).idx])
        out["sharpe"][f"top{N}_{kind}"] = {"sr_ann": sr(xs) * math.sqrt(252), "t_iid": sr(xs) * math.sqrt(len(xs)),
                                          "t_nw5_mean": nw_t(xs), "ci_ann": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                          "mean_bp": float(xs.mean() * 1e4)}
        log(f"X6 top{N} {kind}: SR ann {out['sharpe'][f'top{N}_{kind}']['sr_ann']:.2f} CI {out['sharpe'][f'top{N}_{kind}']['ci_ann']}, "
            f"DSR M6 {out['dsr'][f'top{N}_{kind}_M6_ml']['dsr']:.3f}, M14 {out['dsr'][f'top{N}_{kind}_M14_all']['dsr']:.3f}")

# ---- PBO-style: in-sample (fit / validation IC) best config vs its out-of-sample rank per year
R = json.load(open(os.path.join(P, "results", "walkforward_m023.json")))
cf = ["L1", "X1", "X2", "X4", "X5", "X6"]
rows = []
for f in R["folds"]:
    y = int(f["fold"]["year"])
    rec = {"year": y}
    for c in cf:
        mm = f["models"][c]
        s1 = mm.get("seeds", {}).get("1", mm) if "seeds" in mm else mm
        rec[c] = {"fit": s1.get("fit_ic_t10"), "val": s1.get("val_ic_t10"), "test": s1.get("test_ic_t10")}
    rows.append(rec)
pbo = {"per_year": [], "configs": cf}
for sel in ("fit", "val"):
    below = 0; n = 0
    for rec in rows:
        cand = [c for c in cf if rec[c][sel] is not None]
        if not cand:
            continue
        best = max(cand, key=lambda c: rec[c][sel])
        oos = sorted(cf, key=lambda c: -rec[c]["test"])
        rk = oos.index(best) + 1
        n += 1; below += rk > len(cf) / 2
        pbo["per_year"].append({"selector": sel, "year": rec["year"], "is_best": best, "oos_rank_of_is_best": rk, "of": len(cf)})
    pbo[f"years_is_best_below_median_oos_{sel}"] = [below, n]
# CSCV PBO on daily top-10 net excess series of the ML configs (and of all 13 non-random configs)
def cscv(names, S=16):
    M = np.column_stack([series[(c, 10, "ex_net20")] for c in names])
    M = M[np.all(np.isfinite(M), 1)]
    blocks = np.array_split(np.arange(len(M)), S)
    logits = []
    for comb in itertools.combinations(range(S), S // 2):
        ins = np.concatenate([blocks[i] for i in comb]); oos = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        si = M[ins].mean(0) / M[ins].std(0, ddof=1); so = M[oos].mean(0) / M[oos].std(0, ddof=1)
        b = int(np.argmax(si))
        w = (so < so[b]).sum() / (len(names) + 1.0) + 0.5 / (len(names) + 1.0)   # relative OOS rank in (0,1)
        logits.append(math.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "n_splits": int(len(logits)), "S": S, "configs": names}
pbo["cscv_ml6"] = cscv(ML6)
pbo["cscv_13_nonrandom"] = cscv([c for c in ALL if c != "B0"])
out["pbo"] = pbo
log(f"PBO cscv ml6 {pbo['cscv_ml6']['pbo']:.3f}, 13 {pbo['cscv_13_nonrandom']['pbo']:.3f}; per-year fit {pbo['years_is_best_below_median_oos_fit']} val {pbo['years_is_best_below_median_oos_val']}")

# ---- seed stability (validator refits, 2023-2025)
fr = []
for y in (2023, 2024, 2025):
    d = pd.read_parquet(os.path.join(SCR, f"my_x6_fold_{y}.parquet"), columns=["date", "symbol", "t10", "has_label", "s1", "s2", "s3"])
    fr.append(d[(d.t10 == 1) & (d.has_label == 1)])
my = pd.concat(fr, ignore_index=True); my["symbol"] = my.symbol.astype(str)
sub = df[df.date >= pd.Timestamp("2023-01-01")][["date", "symbol", "y_co", "X6"]].merge(my, on=["date", "symbol"], how="left", validate="one_to_one")
ud2, d2 = dense(sub.date); n2 = len(ud2)
B2 = MBB(n2, seed=44)
tk2 = alpha_tiekey(sub.symbol.to_numpy())
U2 = universe_mean(d2, n2, sub.y_co.to_numpy())
sub["avg3"] = (sub.s1 + sub.s2 + sub.s3) / 3
rho = {}
for a, b in (("s1", "s2"), ("s1", "s3"), ("s2", "s3"), ("X6", "s1"), ("X6", "avg3")):
    rho[f"{a}~{b}"] = float(np.nanmean(daily_ic(d2, n2, sub[a].to_numpy(), sub[b].to_numpy())))
seed = {"years": [2023, 2024, 2025], "dates": n2, "rank_rho": rho, "books": {}}
dd = {}
for c in ("X6", "s1", "s2", "s3", "avg3"):
    o, p = ranked(d2, sub[c].to_numpy(np.float64), tk2)
    seed["books"][c] = {}
    for N in (5, 10):
        e = day_mean(d2, n2, o[p < N], sub.y_co) - U2
        dd[(c, N)] = e
        seed["books"][c][N] = {"ex_co": B2.ci(e, 1e4), "net20": B2.ci(e - 0.002, 1e4)}
    seed["books"][c]["ic"] = B2.ci(daily_ic(d2, n2, sub[c].to_numpy(), sub.y_co.to_numpy()))
    if c != "X6":
        a_ = set(zip(d2[o[p < 10]], o[p < 10]))
        if c == "s1":
            ref = a_
        seed.setdefault("top10_overlap_vs_s1", {})[c] = len(a_ & ref) / len(a_) if c != "s1" else 1.0
for N in (5, 10):
    seed[f"avg3_minus_s1_top{N}"] = B2.ci(dd[("avg3", N)] - dd[("s1", N)], 1e4)
    seed[f"avg3_minus_devX6_top{N}"] = B2.ci(dd[("avg3", N)] - dd[("X6", N)], 1e4)
out["seed_stability"] = seed
log(f"seeds: {rho}; top10 ex co " + ", ".join(f"{c} {seed['books'][c][10]['ex_co']['est']:+.1f}" for c in seed["books"]))

# ---- turnover: day-to-day top-10 overlap and score rank rho vs previous session (developer X6)
sc = df.X6.to_numpy(np.float64)
sym = df.symbol.to_numpy()
key = pd.Series(np.arange(len(df)), index=pd.MultiIndex.from_arrays([di, sym]))
prev = key.reindex(pd.MultiIndex.from_arrays([di - 1, sym])).to_numpy()
lag = np.where(np.isfinite(prev), sc[np.nan_to_num(prev, nan=0).astype(int)], np.nan)
o, p = ranked(di, sc, tk)
top = set(zip(di[o[p < 10]], sym[o[p < 10]]))
stay = [(d - 1, s) in top for (d, s) in top if d > 0]
out["turnover"] = {"top10_overlap_prev_session": float(np.mean(stay)),
                   "score_rank_rho_prev_session": float(np.nanmean(daily_ic(di, nd, sc, lag))),
                   "implied_one_way_turnover_per_day": 1 - float(np.mean(stay))}
log(f"turnover {out['turnover']}")
dump(out, "v4_stability.json")
