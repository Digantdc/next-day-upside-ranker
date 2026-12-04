"""LANE_VAL shared helpers for the independent validation of M-023 (validator's own code; nothing imported from code/).

Conventions: daily series indexed by a dense date index `di` (0..nd-1); bp = 1e-4; CIs are 21-session moving-block
bootstrap percentiles (1,000 resamples) over dates; p-values from the re-centred bootstrap (two-sided).
"""
import os, json, math, time, resource
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = os.path.expanduser("~/Trading View/next-day-upside-ranker")
DS = os.path.join(P, "data", "dataset_m023.parquet")
PRED_DIR = os.path.join(P, "results", "preds")
VAL = os.path.join(P, "validation")
SCR = "/private/tmp/claude-501/-Users-digant-Trading-View/da538403-8fd1-474b-a79c-9480f15cd5b7/scratchpad/val"
RAW = os.path.expanduser("~/Trading View/growth-model/data/ohlcv_repaired.parquet")
COCKPIT_OHLCV = os.path.expanduser("~/Trading View/sp500-dashboard/data/ohlcv.parquet")
UNIVERSE = os.path.expanduser("~/Trading View/sp500-dashboard/data/universe.csv")
ACC = pd.Timestamp("2026-01-01")
YEARS = list(range(2017, 2026))
NS = (3, 5, 10, 20)
COSTS = (0.0010, 0.0020, 0.0040)
BLOCK, NBOOT = 21, 1000
os.makedirs(SCR, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  (rss {rss_gb():.2f} GB)", flush=True)


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if r > 1e7 else r / 1e6  # macOS reports bytes


def dump(obj, name):
    path = os.path.join(VAL, name)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_js)
    os.replace(tmp, path)
    log(f"wrote {path}")


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return str(o)


# ------------------------------------------------------------------------------------------ data
def load_preds(cols, t10_only=True):
    """Developer's out-of-sample prediction files (2017..2025). Returns rows sorted by (date, symbol)."""
    base = ["date", "symbol", "t10"]
    fr = []
    for y in YEARS:
        d = pd.read_parquet(os.path.join(PRED_DIR, f"fold_{y}.parquet"), columns=list(dict.fromkeys(base + cols)))
        if t10_only:
            d = d[d.t10 == 1]
        fr.append(d)
    df = pd.concat(fr, ignore_index=True)
    assert df.date.max() < ACC, "acceptance rows present in preds"
    df["symbol"] = df.symbol.astype(str)
    df = df.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    return df


def read_dataset(cols, date_min=None, date_max_excl=ACC, extra_filters=None):
    """Read selected dataset columns; by default never touches rows dated >= 2026-01-01."""
    filt = []
    if date_min is not None:
        filt.append(("date", ">=", pd.Timestamp(date_min)))
    if date_max_excl is not None:
        filt.append(("date", "<", pd.Timestamp(date_max_excl)))
    if extra_filters:
        filt += extra_filters
    t = pq.read_table(DS, columns=list(dict.fromkeys(["date", "symbol"] + cols)), filters=filt or None)
    df = t.to_pandas()
    df["symbol"] = df.symbol.astype(str)
    if date_max_excl is not None:
        assert df.date.max() < pd.Timestamp(date_max_excl)
    return df


def attach(df, ds, cols):
    """Left-join dataset columns onto df by (date, symbol)."""
    m = df[["date", "symbol"]].merge(ds[["date", "symbol"] + cols], on=["date", "symbol"], how="left", validate="one_to_one")
    for c in cols:
        df[c] = m[c].to_numpy()
    return df


def dense(dates):
    ud, di = np.unique(np.asarray(dates), return_inverse=True)
    return pd.DatetimeIndex(ud), di.astype(np.int64)


# ------------------------------------------------------------------------------------------ statistics
def rank_within(di, x, pct=True):
    return pd.Series(np.asarray(x, np.float64)).groupby(di, sort=False).rank(method="average", pct=pct).to_numpy()


def daily_ic(di, nd, x, y, min_n=20):
    """Per-date Spearman correlation of x and y over rows where both are finite."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    d = di[m]
    rx = rank_within(d, x[m], pct=False)
    ry = rank_within(d, y[m], pct=False)
    n = np.bincount(d, minlength=nd).astype(np.float64)
    sx, sy = np.bincount(d, rx, nd), np.bincount(d, ry, nd)
    sxx, syy, sxy = np.bincount(d, rx * rx, nd), np.bincount(d, ry * ry, nd), np.bincount(d, rx * ry, nd)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        ic = cov / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
    ic[(n < min_n) | ~np.isfinite(ic)] = np.nan
    return ic


def nw_t(x, L=5):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 20:
        return float("nan")
    e = x - x.mean()
    s = e @ e / T
    for l in range(1, L + 1):
        s += 2.0 * (1.0 - l / (L + 1.0)) * (e[l:] @ e[:-l]) / T
    return float(x.mean() / math.sqrt(s / T))


class MBB:
    """Moving-block bootstrap over a daily series (block 21, 1,000 resamples)."""
    def __init__(self, n, seed=4242, block=BLOCK, nb=NBOOT):
        rng = np.random.default_rng(seed)
        b = max(1, min(block, n))
        k = -(-n // b)
        st = rng.integers(0, n - b + 1, size=(nb, k))
        self.idx = (st[:, :, None] + np.arange(b)).reshape(nb, -1)[:, :n]
        self.n = n

    def ci(self, x, scale=1.0):
        x = np.asarray(x, np.float64)
        ok = np.isfinite(x)
        if ok.sum() < 5:
            return {"est": None, "lo": None, "hi": None, "n_days": int(ok.sum())}
        xs, w = np.where(ok, x, 0.0), ok.astype(np.float64)
        est = xs.sum() / w.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = xs[self.idx].sum(1) / w[self.idx].sum(1)
        bs = bs[np.isfinite(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = float(max((np.abs(bs - est) >= abs(est)).mean(), 1.0 / len(bs)))
        return {"est": est * scale, "lo": lo * scale, "hi": hi * scale, "p": p, "n_days": int(ok.sum())}

    def ratio(self, num, den):
        num = np.asarray(num, np.float64); den = np.asarray(den, np.float64)
        ok = np.isfinite(num) & np.isfinite(den)
        a, b = np.where(ok, num, 0.0), np.where(ok, den, 0.0)
        est = a.sum() / b.sum()
        bs = a[self.idx].sum(1) / b[self.idx].sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"est": est, "lo": lo, "hi": hi, "n_days": int(ok.sum())}


def bpci(c, d=1):
    """Format a ci dict (already in bp) as '+x.x [+lo, +hi]'."""
    if c is None or c.get("est") is None:
        return "n/a"
    return f"{c['est']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}]"


# ------------------------------------------------------------------------------------------ books
def alpha_tiekey(symbols):
    """Validator's deterministic tie rule: alphabetical symbol order (ascending)."""
    cats = pd.Categorical(np.asarray(symbols, dtype=object))
    order = np.argsort(np.asarray(cats.categories, dtype=object))
    rank_of_cat = np.empty(len(order), np.int64)
    rank_of_cat[order] = np.arange(len(order))
    return rank_of_cat[cats.codes]


def ranked(di, score, tiekey, eligible=None):
    """Rows with finite score ordered by (date, -score, tiekey); returns (row index, within-date position 0..)."""
    s = np.asarray(score, np.float64)
    ok = np.isfinite(s)
    if eligible is not None:
        ok &= eligible
    idx = np.flatnonzero(ok)
    order = idx[np.lexsort((tiekey[idx], -s[idx], di[idx]))]
    d = di[order]
    first = np.r_[True, d[1:] != d[:-1]]
    pos = np.arange(len(d)) - np.maximum.accumulate(np.where(first, np.arange(len(d)), 0))
    return order, pos


def day_mean(di, nd, rows, v):
    v = np.asarray(v, np.float64)[rows]
    d = di[rows]
    ok = np.isfinite(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(d[ok], v[ok], nd) / np.bincount(d[ok], minlength=nd)


def universe_mean(di, nd, v, eligible=None):
    v = np.asarray(v, np.float64)
    ok = np.isfinite(v)
    if eligible is not None:
        ok &= eligible
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(di[ok], v[ok], nd) / np.bincount(di[ok], minlength=nd)


def matched_rate(di, nd, atr, hit, eligible=None, bins=10):
    """Same-day hit rate of each row's ATR-percentile bin (bins within the eligible universe of that date)."""
    atr = np.asarray(atr, np.float64); hit = np.asarray(hit, np.float64)
    ok = np.isfinite(atr) & np.isfinite(hit)
    if eligible is not None:
        ok &= eligible
    out = np.full(len(atr), np.nan)
    idx = np.flatnonzero(ok)
    pct = rank_within(di[idx], atr[idx], pct=True)
    b = np.clip(np.ceil(pct * bins) - 1, 0, bins - 1).astype(np.int64)
    key = di[idx] * bins + b
    s = np.bincount(key, hit[idx], nd * bins)
    c = np.bincount(key, minlength=nd * bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = s / c
    out[idx] = rate[key]
    return out


def max_drawdown(x):
    x = np.asarray(x, np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    eq = np.cumsum(np.log1p(x))
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    dd = eq - peak
    i = int(np.argmin(dd))
    j = int(np.argmax(eq[: i + 1])) if i > 0 else 0
    return float(np.expm1(dd[i])), j, i


def longest_losing_streak(x):
    best = cur = 0
    for v in np.asarray(x, np.float64):
        if np.isfinite(v) and v < 0:
            cur += 1
            best = max(best, cur)
        elif np.isfinite(v):
            cur = 0
    return best
