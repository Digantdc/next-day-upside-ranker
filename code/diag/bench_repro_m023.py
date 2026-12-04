#!/usr/bin/env python3
"""Diagnostic: why do B5/B6 (compA/compB) top-10 close->close excess differ from probe Section 5?
Part P: the probe's own code on its own panel (sp500-dashboard ohlcv.parquet), variants: as probe / + >=120-session history /
restricted to symbols in the growth-model panel.  Part M: the M-023 cache, variants: as built / delisted names removed /
restricted to symbols in the probe panel.  Output: state/bench_repro.json (2017-2025 pooled, top-5 and top-10, bp/day)."""
import importlib.util, json, os, sys
import numpy as np, pandas as pd, duckdb
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("probe", os.path.join(ROOT, "probe", "probe_base_rates.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
sys.path.insert(0, os.path.join(ROOT, "code")); import wf_m023 as W

def books(di, sid, rcc, rco, parts, nd, mask):
    di, sid, rcc, rco = di[mask], sid[mask], rcc[mask], rco[mask]
    parts = [(v[mask], s) for v, s in parts]
    ok = np.ones(len(di), bool)
    for v, _ in parts: ok &= np.isfinite(v)
    acc = np.zeros(int(ok.sum()))
    for v, s in parts:
        acc += pd.Series(s * v[ok]).groupby(di[ok], sort=False).rank(pct=True).to_numpy()
    sc = np.full(len(di), np.nan); sc[ok] = acc / len(parts)
    cnt = np.bincount(di, minlength=nd).astype(float)
    U = {k: np.bincount(di, v.astype(float), nd) / cnt for k, v in (("cc", rcc), ("co", rco))}
    tk = W.tie_key(sid, di)
    order, rank = W.top_ranks(sc, di, tk)
    out = {}
    for N in (5, 10):
        pk = order[rank < N]; dd = di[pk]
        c = np.bincount(dd, minlength=nd).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[N] = {f"ex_{k}": float(np.nanmean(np.bincount(dd, v.astype(float)[pk], nd) / c - U[k]) * 1e4)
                      for k, v in (("cc", rcc), ("co", rco))}
    return out

import time
T0 = time.time()
def tick(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)
res = {}
# ---------------- Part P: the probe's pipeline on its panel
tick("start"); syms, df = P.load_bars(P.OHLCV, True, P.LOAD_FROM, "2026-12-31"); tick(f"loaded {len(df)}")
cal, G, present, ginfo = P.build_grid(df); del df; tick("grid")
P.clean_ohlc(G, present); del present
F, T = P.compute_features(G, full=True); F.pop("vol_ratio_diag"); tick("features")
F["pos"] = G["pos"].astype(np.float64)
A, dates, _ = P.build_analysis(cal, G, F, T, P.START, P.END, P.FEAT_COLS + ["pos"], P.MIN_T10_NAMES)
del G, F, T; tick("analysis frame")
m10 = A["t10"] & np.isfinite(A["atr_pct14"])
yrs = pd.DatetimeIndex(dates).year.to_numpy()[A["di"]]
sel = m10 & (yrs >= 2017) & (yrs <= 2025)
di = A["di"]; sid = A["sid"]; nd = len(dates)
gm = duckdb.sql("SELECT DISTINCT symbol FROM read_parquet('%s') WHERE padded = 0" % os.path.join(os.path.dirname(ROOT), "growth-model", "data", "ohlcv_repaired.parquet")).df().symbol
gmset = set(gm.tolist())
in_gm = np.array([x in gmset for x in syms])[sid]
compA = [(A["r_1d"], -1), (A["vol_z_1d"], 1), (A["clv_1d"], -1)]
compB = [(A["r_5d"], -1), (A["atr_pct14"], 1)]
for nm, mask in (("probe_as_is", sel), ("probe_hist120", sel & (A["pos"] >= 120)), ("probe_in_growth_panel", sel & in_gm),
                 ("probe_hist120_in_growth_panel", sel & (A["pos"] >= 120) & in_gm)):
    res["P_" + nm] = {"compA": books(di, sid, A["r_cc"], A["r_co"], compA, nd, mask),
                      "compB": books(di, sid, A["r_cc"], A["r_co"], compB, nd, mask), "rows": int(mask.sum())}
    print(nm, res["P_" + nm], flush=True)
probe_syms = set(syms)
del A
# ---------------- Part M: the M-023 cache
X, aux, meta = W.load_data()
ud = meta["udates"]; yrs = ud.year.to_numpy()[aux["di"]]
sel = aux["t10"] & (yrs >= 2017) & (yrs <= 2025) & np.isfinite(aux["y_co"])
in_probe = np.array([x in probe_syms for x in meta["sym_names"]])[aux["sym"]]
compA = [(aux["r_1d"].astype(float), -1), (aux["vol_z_1d"].astype(float), 1), (aux["clv_1d"].astype(float), -1)]
compB = [(aux["r_5d"].astype(float), -1), (aux["atr_pct14"].astype(float), 1)]
for nm, mask in (("m023_as_built", sel), ("m023_no_delisted", sel & (aux["delisted"] == 0)), ("m023_in_probe_panel", sel & in_probe)):
    res["M_" + nm] = {"compA": books(aux["di"], aux["sym"], aux["y_cc"], aux["y_co"], compA, len(ud), mask),
                      "compB": books(aux["di"], aux["sym"], aux["y_cc"], aux["y_co"], compB, len(ud), mask), "rows": int(mask.sum())}
    print(nm, res["M_" + nm], flush=True)
json.dump(res, open(os.path.join(ROOT, "state", "bench_repro.json"), "w"), indent=1)
