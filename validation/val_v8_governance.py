"""V8 Governance: pre-registration timestamps vs experiments.log; '+3-10%' characterisation of X6 top-10 picks
(up-band and down-band rates vs ATR-decile-matched rates); feature count vs effective sample."""
import os, re, json
import numpy as np
import pandas as pd
from val_common import (P, log, dump, load_preds, dense, MBB, alpha_tiekey, ranked, day_mean, matched_rate)

out = {}
# ---- timestamps
spec = open(os.path.join(P, "SPEC.md")).read()
ts_spec = re.findall(r"(pre-registered 2026-10-06 \d\d:\d\d SGT[^)]*)", spec)
ts_v01 = re.findall(r"SPEC v0\.1 \(refined brief, (2026-10-06 \d\d:\d\d SGT)", spec)
log_lines = open(os.path.join(P, "experiments.log")).read().splitlines()
entries = []
for ln in log_lines:
    m = re.match(r"(2026-\d\d-\d\d \d\d:\d\d:\d\d) \| (config=\S+|fold=\S+ \S+|NOTE)", ln)
    if m:
        entries.append({"ts": m.group(1), "what": m.group(2), "retro": "RETRO-LOGGED" in ln})
first_model = next(e for e in entries if any(k in e["what"] for k in ("X1", "X2", "X3", "X4", "X5", "X6", "L1")))
out["timestamps"] = {"spec_v01": ts_v01, "spec_preregistration_marks": ts_spec,
                     "first_log_entry": entries[0], "first_model_entry": first_model,
                     "retro_logged_entries": [e for e in entries if e["retro"]],
                     "spec_mtime": pd.Timestamp(os.path.getmtime(os.path.join(P, "SPEC.md")), unit="s", tz="UTC").tz_convert("Asia/Singapore").strftime("%Y-%m-%d %H:%M"),
                     "probe_results_mtime": pd.Timestamp(os.path.getmtime(os.path.join(P, "probe", "PROBE_RESULTS.md")), unit="s", tz="UTC").tz_convert("Asia/Singapore").strftime("%Y-%m-%d %H:%M"),
                     "n_entries": len(entries)}
# ---- '+3-10%' characterisation for X6 top-10 picks
df = load_preds(["y_co", "y_cc", "X6", "atr_pct14"])
ud, di = dense(df.date); nd = len(ud)
B = MBB(nd, seed=81)
tk = alpha_tiekey(df.symbol.to_numpy())
o, p = ranked(di, df.X6.to_numpy(np.float64), tk)
pk = o[p < 10]
atr = df.atr_pct14.to_numpy()
bands = {}
for leg in ("y_cc", "y_co"):
    y = df[leg].to_numpy(np.float64)
    for nm, f in (("ge3", y >= 0.03), ("3to10", (y >= 0.03) & (y < 0.10)), ("ge10", y >= 0.10), ("le_m3", y <= -0.03)):
        h = np.where(np.isfinite(y), f.astype(float), np.nan)
        mr = matched_rate(di, nd, atr, h)
        hb, mb = day_mean(di, nd, pk, h), day_mean(di, nd, pk, mr)
        r = B.ratio(hb, mb)
        bands[f"{leg}_{nm}"] = {"picks_rate": float(np.nanmean(hb)), "atr_matched_rate": float(np.nanmean(mb)),
                                "ratio": r["est"], "ratio_ci": [r["lo"], r["hi"]], "universe_rate": float(np.nanmean(h))}
out["bands_top10"] = bands
log({k: (round(v["picks_rate"], 4), round(v["atr_matched_rate"], 4), round(v["ratio"], 2)) for k, v in bands.items()})
# ---- effective sample
fd = json.load(open(os.path.join(P, "results", "feature_dictionary.json")))
nfeat = sum(1 for v in fd.values() if v.get("block") in ("S", "A"))
out["effective_sample"] = {"features_S_A": nfeat, "test_dates": nd, "t10_rows": int(len(df)),
                           "note": "labels are 1-session and cross-sectionally correlated; the effective sample for the daily IC/book "
                                   "is the number of dates (2,262 OOS), not rows; min_child_weight 200 and depth 4 bound leaf size"}
dump(out, "v8_governance.json")
