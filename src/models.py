"""Baselines and conformal methods."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.1


def fit_ridge(X, y):
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)


def fit_gbr(X, y, seed=42):
    return HistGradientBoostingRegressor(random_state=seed).fit(X, y)


def fit_quantiles(X, y, alpha=ALPHA, seed=42):
    lo = HistGradientBoostingRegressor(loss="quantile", quantile=alpha / 2, random_state=seed).fit(X, y)
    hi = HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha / 2, random_state=seed).fit(X, y)
    return lo, hi


def conformal_q(scores, alpha=ALPHA):
    """k-th smallest score, k = ceil((n+1)(1-alpha)); inf if k > n."""
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def split_scores(model, X, y):
    return np.abs(y - model.predict(X))


def cqr_scores(lo, hi, X, y):
    return np.maximum(lo.predict(X) - y, y - hi.predict(X))


def split_conformal(model, Xcal, ycal, Xte, alpha=ALPHA):
    q = conformal_q(split_scores(model, Xcal, ycal), alpha)
    p = model.predict(Xte)
    return p - q, p + q


def cqr(lo, hi, Xcal, ycal, Xte, alpha=ALPHA):
    q = conformal_q(cqr_scores(lo, hi, Xcal, ycal), alpha)
    return lo.predict(Xte) - q, hi.predict(Xte) + q


def mondrian_q(scores, groups, alpha=ALPHA):
    return {g: conformal_q(scores[groups == g], alpha) for g in np.unique(groups)}


def mondrian_split(model, Xcal, ycal, gcal, Xte, gte, alpha=ALPHA):
    qs = mondrian_q(split_scores(model, Xcal, ycal), gcal, alpha)
    q = np.array([qs[g] for g in gte])
    p = model.predict(Xte)
    return p - q, p + q


def mondrian_cqr(lo, hi, Xcal, ycal, gcal, Xte, gte, alpha=ALPHA):
    qs = mondrian_q(cqr_scores(lo, hi, Xcal, ycal), gcal, alpha)
    q = np.array([qs[g] for g in gte])
    return lo.predict(Xte) - q, hi.predict(Xte) + q
