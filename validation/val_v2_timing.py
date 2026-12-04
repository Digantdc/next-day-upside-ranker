"""V2 timing: X6 re-scored with the last-20-minute-sensitive features taken from t-1 (upper bound of the 15:40 ET gap),
plus the validator-vs-developer X6 reproduction check. Uses the validator's own refits (val_refit.py)."""
import os, json
import numpy as np
import pandas as pd
from val_common import (VAL, SCR, YEARS, NS, log, dump, load_preds, dense, daily_ic, MBB, alpha_tiekey, ranked, day_mean,
                        universe_mean, nw_t)

dev = load_preds(["y_co", "y_cc", "y_oo", "X6"])
fr = []
for y in YEARS:
    d = pd.read_parquet(os.path.join(SCR, f"my_x6_fold_{y}.parquet"), columns=["date", "symbol", "t10", "has_label", "s1", "s1_pert"])
    fr.append(d[(d.t10 == 1) & (d.has_label == 1)])
my = pd.concat(fr, ignore_index=True)
my["symbol"] = my.symbol.astype(str)
df = dev.merge(my[["date", "symbol", "s1", "s1_pert"]], on=["date", "symbol"], how="left", validate="one_to_one")
log(f"rows {len(df):,}; validator score coverage {df.s1.notna().mean():.5f}")
ud, di = dense(df.date); nd = len(ud)
B = MBB(nd, seed=22)
tk = alpha_tiekey(df.symbol.to_numpy())
U = {k: universe_mean(di, nd, df[k].to_numpy()) for k in ("y_co", "y_cc", "y_oo")}
out = {"rows": int(len(df)), "dates": nd, "scores": {}, "paired": {}}
daily = {}
for col in ("X6", "s1", "s1_pert"):
    sc = df[col].to_numpy(np.float64)
    ic = daily_ic(di, nd, sc, df.y_co.to_numpy())
    r = {"ic_y_co": B.ci(ic), "ic_nw_t": nw_t(ic), "ic_y_cc": B.ci(daily_ic(di, nd, sc, df.y_cc.to_numpy())),
         "ic_by_year": {int(y): float(np.nanmean(ic[ud.year == y])) for y in YEARS}, "books": {}}
    o, p = ranked(di, sc, tk)
    for N in NS:
        pk = o[p < N]
        exco = day_mean(di, nd, pk, df.y_co) - U["y_co"]
        r["books"][N] = {"ex_co": B.ci(exco, 1e4), "net20": B.ci(exco - 0.002, 1e4),
                         "ex_cc": B.ci(day_mean(di, nd, pk, df.y_cc) - U["y_cc"], 1e4),
                         "ex_oo": B.ci(day_mean(di, nd, pk, df.y_oo) - U["y_oo"], 1e4)}
        daily[(col, N)] = exco
    out["scores"][col] = r
    log(f"{col}: IC {r['ic_y_co']['est']:+.4f}; top10 ex co {r['books'][10]['ex_co']['est']:+.1f}, net20 {r['books'][10]['net20']['est']:+.1f}")
for N in NS:
    out["paired"][f"pert_minus_s1_top{N}"] = B.ci(daily[("s1_pert", N)] - daily[("s1", N)], 1e4)
    out["paired"][f"s1_minus_dev_top{N}"] = B.ci(daily[("s1", N)] - daily[("X6", N)], 1e4)
out["rank_rho_s1_vs_dev_X6"] = float(np.nanmean(daily_ic(di, nd, df.s1.to_numpy(), df.X6.to_numpy())))
out["rank_rho_pert_vs_s1"] = float(np.nanmean(daily_ic(di, nd, df.s1_pert.to_numpy(), df.s1.to_numpy())))
o1, p1 = ranked(di, df.s1.to_numpy(np.float64), tk); o2, p2 = ranked(di, df.s1_pert.to_numpy(np.float64), tk)
a = set(zip(di[o1[p1 < 10]], o1[p1 < 10])); b = set(zip(di[o2[p2 < 10]], o2[p2 < 10]))
out["top10_overlap_pert_vs_s1"] = len(a & b) / len(a)
ic_s1 = out["scores"]["s1"]["ic_y_co"]["est"]; ic_p = out["scores"]["s1_pert"]["ic_y_co"]["est"]
out["ic_loss_share"] = 1 - ic_p / ic_s1
out["top10_ex_loss_share"] = 1 - out["scores"]["s1_pert"]["books"][10]["ex_co"]["est"] / out["scores"]["s1"]["books"][10]["ex_co"]["est"]
log(f"rho s1~dev {out['rank_rho_s1_vs_dev_X6']:.4f}; IC loss {out['ic_loss_share']:.2%}; top10 loss {out['top10_ex_loss_share']:.2%}; "
    f"overlap {out['top10_overlap_pert_vs_s1']:.2f}")
dump(out, "v2_timing.json")
