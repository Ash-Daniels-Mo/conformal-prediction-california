"""Metrics, pipeline and plots."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error

from . import data as D
from . import models as M

METHODS = ["Split conformal", "CQR", "Mondrian split (income)", "Mondrian CQR (income)"]


def cover(y, lo, hi):
    return (y >= lo) & (y <= hi)


def summarize(y, lo, hi, mask=None):
    c, w = cover(y, lo, hi), hi - lo
    if mask is not None:
        c, w = c[mask], w[mask]
    return {"coverage": c.mean(), "mean_width": w.mean(), "median_width": np.median(w), "n": len(c)}


def regression_table(models, X, y):
    rows = {n: {"RMSE": mean_squared_error(y, m.predict(X)) ** 0.5, "MAE": mean_absolute_error(y, m.predict(X))}
            for n, m in models.items()}
    return pd.DataFrame(rows).T


def run_pipeline(df, seed=D.SEED, alpha=M.ALPHA):
    """Fit everything for one split and return intervals + subgroup labels."""
    train, cal, test = D.split(df, seed)
    Xtr, ytr = D.xy(train); Xc, yc = D.xy(cal); Xt, yt = D.xy(test)
    cap = D.cap_value(df)
    inc_e = D.train_edges(train, "MedInc", 5)
    lat_e = D.train_edges(train, "Latitude", 4)
    g_inc_c, g_inc_t = D.assign(cal["MedInc"], inc_e), D.assign(test["MedInc"], inc_e)
    g_lat_t = D.assign(test["Latitude"], lat_e)

    gbr = M.fit_gbr(Xtr, ytr, seed)
    lo_m, hi_m = M.fit_quantiles(Xtr, ytr, alpha, seed)
    iv = {
        "Split conformal": M.split_conformal(gbr, Xc, yc, Xt, alpha),
        "CQR": M.cqr(lo_m, hi_m, Xc, yc, Xt, alpha),
        "Mondrian split (income)": M.mondrian_split(gbr, Xc, yc, g_inc_c, Xt, g_inc_t, alpha),
        "Mondrian CQR (income)": M.mondrian_cqr(lo_m, hi_m, Xc, yc, g_inc_c, Xt, g_inc_t, alpha),
    }
    return dict(train=train, cal=cal, test=test, yt=yt, Xt=Xt, iv=iv, gbr=gbr, qmodels=(lo_m, hi_m),
                g_inc=g_inc_t, g_lat=g_lat_t, capped=(yt >= cap - 1e-6), cap=cap,
                inc_edges=inc_e, lat_edges=lat_e, n_cal=len(cal))


def subgroup_table(res):
    rows = []
    yt = res["yt"]
    for m, (lo, hi) in res["iv"].items():
        rows.append({"method": m, "subgroup": "ALL", **summarize(yt, lo, hi)})
        for g in range(5):
            rows.append({"method": m, "subgroup": f"income Q{g+1}", **summarize(yt, lo, hi, res["g_inc"] == g)})
        for g in range(4):
            rows.append({"method": m, "subgroup": f"lat band {g+1}", **summarize(yt, lo, hi, res["g_lat"] == g)})
        rows.append({"method": m, "subgroup": "capped rows", **summarize(yt, lo, hi, res["capped"])})
    return pd.DataFrame(rows)


def plot_subgroup_coverage(tab, alpha=0.1, ax=None):
    subs = [s for s in tab.subgroup.unique()]
    fig, ax = plt.subplots(figsize=(12, 5)) if ax is None else (ax.figure, ax)
    w = 0.2
    for i, m in enumerate(METHODS):
        t = tab[tab.method == m].set_index("subgroup").loc[subs]
        ax.bar(np.arange(len(subs)) + (i - 1.5) * w, t.coverage, w, label=m)
    ax.axhline(1 - alpha, color="k", ls="--", lw=1, label="90% target")
    ax.set_xticks(range(len(subs))); ax.set_xticklabels(subs, rotation=30, ha="right")
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("empirical coverage"); ax.legend(ncol=3, fontsize=8)
    ax.set_title("Coverage by subgroup (test set, one split)")
    return fig


def plot_width_vs_income(res, ax=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    inc = res["test"]["MedInc"].to_numpy()
    for ax, m in zip(axes, ["Split conformal", "CQR"]):
        lo, hi = res["iv"][m]
        ax.scatter(inc, hi - lo, s=3, alpha=0.3)
        bins = pd.qcut(inc, 20)
        mid = pd.Series(hi - lo).groupby(bins, observed=True).mean()
        ax.plot([b.mid for b in mid.index], mid.values, color="r", label="binned mean")
        ax.set_xlabel("MedInc"); ax.set_title(m); ax.legend()
    axes[0].set_ylabel("interval width ($100k)")
    return fig


def repeated_splits(df, n_rep=20, alpha=M.ALPHA, base_seed=42):
    rows = []
    for r in range(n_rep):
        res = run_pipeline(df, seed=base_seed + r, alpha=alpha)
        for m, (lo, hi) in res["iv"].items():
            s = summarize(res["yt"], lo, hi)
            low_inc = summarize(res["yt"], lo, hi, res["g_inc"] == 0)["coverage"]
            rows.append({"rep": r, "method": m, "coverage": s["coverage"], "width": s["mean_width"],
                         "cov_income_Q1": low_inc, "n_cal": res["n_cal"]})
    return pd.DataFrame(rows)


def plot_repeated(rep, alpha=M.ALPHA):
    n = int(rep.n_cal.iloc[0]); k = int(np.ceil((n + 1) * (1 - alpha)))
    beta = stats.beta(k, n + 1 - k)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    data = [rep[rep.method == m].coverage for m in METHODS]
    ax.boxplot(data, tick_labels=[m.replace(" (", "\n(") for m in METHODS])
    ax.axhspan(beta.ppf(0.05), beta.ppf(0.95), color="C1", alpha=0.2, label="Beta(k, n+1-k) 5-95%")
    ax.axhline(1 - alpha, color="k", ls="--", lw=1)
    ax.set_ylabel("test coverage"); ax.set_title("Coverage over 20 random splits"); ax.legend(fontsize=8)
    ax = axes[1]
    x = np.linspace(0.87, 0.93, 400)
    ax.hist(rep[rep.method == "Split conformal"].coverage, bins=8, density=True, alpha=0.6, label="split conformal (20 splits)")
    ax.hist(rep[rep.method == "CQR"].coverage, bins=8, density=True, alpha=0.6, label="CQR (20 splits)")
    ax.plot(x, beta.pdf(x), "k", label=f"Beta({k}, {n+1-k})")
    ax.set_xlabel("coverage"); ax.legend(fontsize=8); ax.set_title("Against theoretical coverage distribution")
    return fig


def run_block(df, mask, seed=D.SEED, alpha=M.ALPHA):
    """Stretch: test = a geographic block; train/calibration = random 75/25 of everything outside it."""
    from sklearn.model_selection import train_test_split
    out_df, blk = df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)
    train, cal = train_test_split(out_df, test_size=0.25, random_state=seed)
    Xtr, ytr = D.xy(train); Xc, yc = D.xy(cal); Xt, yt = D.xy(blk)
    gbr = M.fit_gbr(Xtr, ytr, seed)
    lo_m, hi_m = M.fit_quantiles(Xtr, ytr, alpha, seed)
    iv = {"Split conformal": M.split_conformal(gbr, Xc, yc, Xt, alpha), "CQR": M.cqr(lo_m, hi_m, Xc, yc, Xt, alpha)}
    rmse = float(np.sqrt(np.mean((yt - gbr.predict(Xt)) ** 2)))
    return {m: summarize(yt, lo, hi) for m, (lo, hi) in iv.items()}, rmse, len(blk)


def block_table(df, n_lat=3, n_lon=3):
    """Hold out each cell of an n_lat x n_lon grid (quantile edges on all coordinates; cells with <300 rows skipped)."""
    la = np.quantile(df.Latitude, np.linspace(0, 1, n_lat + 1)[1:-1]); lo = np.quantile(df.Longitude, np.linspace(0, 1, n_lon + 1)[1:-1])
    gl, gn = np.digitize(df.Latitude, la), np.digitize(df.Longitude, lo)
    rows = []
    for i in range(n_lat):
        for j in range(n_lon):
            m = ((gl == i) & (gn == j)).to_numpy() if hasattr(gl, "to_numpy") else (gl == i) & (gn == j)
            if m.sum() < 300:
                continue
            s, rmse, n = run_block(df, m)
            rows.append({"lat cell": i, "lon cell": j, "n_test": n, "RMSE": rmse,
                         "split coverage": s["Split conformal"]["coverage"], "CQR coverage": s["CQR"]["coverage"],
                         "split width": s["Split conformal"]["mean_width"], "CQR width": s["CQR"]["mean_width"]})
    return pd.DataFrame(rows)
