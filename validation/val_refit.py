"""LANE_VAL refits (validator's own X6): seed 1 on all 9 folds (+ the 15:40-proxy rescoring), seeds 2/3 on 2023-2025,
shuffled-label control and shifted-label test on the 2024 fold. Never loads rows dated >= 2026-01-01."""
import os, sys, json, time
import numpy as np
import pandas as pd
from val_common import SCR, VAL, YEARS, log, dump, daily_ic, dense
from val_x6 import build, bounds, split_rows, fit, predict, FEATS, LATE

os.environ.setdefault("OMP_NUM_THREADS", "6")
X, XL, aux, cal = build(include_acceptance=False)
late_idx = [FEATS.index(c) for c in LATE]
di_all = aux["di"]


def t10_ic(rows, score, ycol="y_co"):
    m = (aux["t10"][rows] == 1) & np.isfinite(aux[ycol][rows])
    r = rows[m]
    _, d = dense(di_all[r])
    nd = int(d.max()) + 1
    ic = daily_ic(d, nd, score[m], aux[ycol][r])
    return float(np.nanmean(ic))


runs = {"features": FEATS, "late_features": LATE, "folds": {}}
for Y in YEARS:
    t0 = time.time()
    i0, i1, lt = bounds(aux, cal, f"{Y}-01-01", f"{Y}-12-31", purge=1)
    y = aux["y_co_x"]
    fr, vr, te, b = split_rows(aux, y, i0, i1, lt)
    b.update({"fit_first": str(cal[di_all[fr[0]]].date()), "fit_last": str(cal[b["fit_last_di"]].date()),
              "val_first": str(cal[b["val_first_di"]].date()), "train_last": str(cal[lt].date()),
              "test_first": str(cal[i0].date()), "test_last": str(cal[i1].date())})
    out = pd.DataFrame({"date": aux["date"][te], "symbol": aux["symbol"][te], "t10": aux["t10"][te],
                        "has_label": np.isfinite(aux["y_co"][te]).astype(np.int8),
                        "is_last_bar": aux["is_last_bar"][te].astype(np.int8)})
    rec = {"bounds": b, "seeds": {}}
    seeds = [1, 2, 3] if Y in (2023, 2024, 2025) else [1]
    for s in seeds:
        bst, info = fit(X, y, fr, vr, seed=s)
        sc = predict(bst, X[te])
        out[f"s{s}"] = sc
        info["test_ic_t10"] = t10_ic(te, sc)
        if s == 1:
            Xp = X[te].copy()
            Xp[:, late_idx] = XL[te]
            out["s1_pert"] = predict(bst, Xp)
            del Xp
            info["test_ic_t10_pert"] = t10_ic(te, out["s1_pert"].to_numpy())
            info["val_ic_t10"] = t10_ic(vr, predict(bst, X[vr]))
            info["test_ic_vs_y_co_next"] = t10_ic(te, sc, "y_co_next")
        rec["seeds"][s] = info
        log(f"fold {Y} seed {s}: best it {info['best_iteration']}, test IC {info['test_ic_t10']:+.4f} "
            f"({info['seconds']}s)" + (f", pert IC {info['test_ic_t10_pert']:+.4f}, val IC {info['val_ic_t10']:+.4f}" if s == 1 else ""))
        del bst
    if Y == 2024:
        # V3a shuffled-label control: permute y_co_x within date over the training rows
        rng = np.random.default_rng(20241)
        tr = np.r_[fr, vr]
        tr.sort()
        yp = y.copy()
        perm = tr[np.lexsort((rng.random(len(tr)), di_all[tr]))]
        yp[tr] = y[perm]
        assert np.array_equal(di_all[tr], di_all[perm])
        bst, info = fit(X, yp, fr, vr, seed=1)
        out["shuf"] = predict(bst, X[te])
        info["test_ic_t10"] = t10_ic(te, out["shuf"].to_numpy())
        rec["shuffled"] = info
        log(f"fold 2024 shuffled: best it {info['best_iteration']}, test IC {info['test_ic_t10']:+.4f}")
        del bst
        # V3b shifted label (t+1 -> t+2 overnight), 2-session purge
        ys = aux["y_co_x_next"]
        i0s, i1s, lts = bounds(aux, cal, "2024-01-01", "2024-12-31", purge=2)
        fr2, vr2, te2, b2 = split_rows(aux, ys, i0s, i1s, lts)
        assert np.array_equal(te2, te)
        bst, info = fit(X, ys, fr2, vr2, seed=1)
        out["shift"] = predict(bst, X[te])
        info["test_ic_t10_vs_y_co_next"] = t10_ic(te, out["shift"].to_numpy(), "y_co_next")
        info["test_ic_t10_vs_y_co"] = t10_ic(te, out["shift"].to_numpy(), "y_co")
        info["bounds"] = b2
        rec["shifted"] = info
        log(f"fold 2024 shifted: best it {info['best_iteration']}, IC vs y_co(t+1) {info['test_ic_t10_vs_y_co_next']:+.4f}, "
            f"vs y_co(t) {info['test_ic_t10_vs_y_co']:+.4f}")
        del bst
    out.to_parquet(os.path.join(SCR, f"my_x6_fold_{Y}.parquet"), index=False)
    runs["folds"][Y] = rec
    dump(runs, "refit_runs.json")
    log(f"fold {Y} done in {time.time() - t0:.0f}s")
open(os.path.join(SCR, "REFIT_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
log("all refits done")
