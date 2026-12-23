"""Model performance measures used by credit risk teams.

Conventions: `y` is 1 for a default (bad) and 0 for repaid (good).
`pd_` is a predicted probability of default (higher = riskier).
`score` is a scorecard score (higher = safer).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def auc(y, pd_) -> float:
    return float(roc_auc_score(np.asarray(y), np.asarray(pd_)))


def pr_auc(y, pd_) -> float:
    """Area under the precision-recall curve (average precision). A model with no skill
    scores about the default rate, so read it against that, not against 0.5."""
    return float(average_precision_score(np.asarray(y), np.asarray(pd_)))


def gini(auc_value: float) -> float:
    """Gini (accuracy ratio) = 2 * AUC - 1. 0 = coin toss, 1 = perfect."""
    return 2.0 * auc_value - 1.0


def brier(y, pd_) -> float:
    """Mean squared gap between predicted PD and the 0/1 outcome (lower is better)."""
    return float(np.mean((np.asarray(pd_, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def roc(y, pd_):
    fpr, tpr, _ = roc_curve(np.asarray(y), np.asarray(pd_))
    return fpr, tpr


def ks_curve(y, score) -> pd.DataFrame:
    """Cumulative share of bads and goods at or below each score.

    Because bads should have LOW scores, their curve rises faster.
    """
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    thresholds = np.unique(s)
    bad_sorted = np.sort(s[y == 1])
    good_sorted = np.sort(s[y == 0])
    cdf_bad = np.searchsorted(bad_sorted, thresholds, side="right") / max(len(bad_sorted), 1)
    cdf_good = np.searchsorted(good_sorted, thresholds, side="right") / max(len(good_sorted), 1)
    return pd.DataFrame({"threshold": thresholds, "cdf_bad": cdf_bad, "cdf_good": cdf_good,
                         "gap": np.abs(cdf_bad - cdf_good)})


def ks_statistic(y, score) -> dict:
    """Kolmogorov-Smirnov: the largest vertical gap between the two cumulative
    curves, and the score at which it happens."""
    c = ks_curve(y, score)
    i = int(c["gap"].to_numpy().argmax())
    return {"ks": float(c["gap"].iloc[i]), "at_score": float(c["threshold"].iloc[i])}


def _bands(values: np.ndarray, n: int) -> np.ndarray:
    """Equal-sized groups 1..n by rank (ties broken by order), smallest values in group 1."""
    ranks = pd.Series(values).rank(method="first").to_numpy()
    return np.ceil(ranks * n / len(values)).astype(int)


def gains_table(y, score, n: int = 10) -> pd.DataFrame:
    """Decile table ordered from riskiest (lowest score) to safest."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    d = pd.DataFrame({"y": y, "s": s, "band": _bands(s, n)})
    t = d.groupby("band").agg(min_score=("s", "min"), max_score=("s", "max"), count=("y", "size"), bads=("y", "sum"))
    t["goods"] = t["count"] - t["bads"]
    t["bad_rate"] = t["bads"] / t["count"]
    t["cum_bads_pct"] = t["bads"].cumsum() / t["bads"].sum()
    t["cum_goods_pct"] = t["goods"].cumsum() / t["goods"].sum()
    t["ks"] = t["cum_bads_pct"] - t["cum_goods_pct"]
    t["lift"] = t["bad_rate"] / y.mean()
    return t.reset_index().rename(columns={"band": "decile"})


def calibration_table(y, pd_, n: int = 10) -> pd.DataFrame:
    """Average predicted PD vs actual default rate in groups of equal size."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(pd_, dtype=float)
    d = pd.DataFrame({"y": y, "p": p, "band": _bands(p, n)})
    t = d.groupby("band").agg(count=("y", "size"), predicted_pd=("p", "mean"), actual_default_rate=("y", "mean"))
    return t.reset_index().rename(columns={"band": "decile"})


def psi(expected, actual, n: int = 10) -> float:
    """Population Stability Index between two score distributions, using decile
    edges from `expected`. Below 0.1: stable; 0.1-0.25: watch; above 0.25: shifted."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, n + 1)[1:-1]))
    ei = np.bincount(np.searchsorted(edges, e, side="right"), minlength=len(edges) + 1) / len(e)
    ai = np.bincount(np.searchsorted(edges, a, side="right"), minlength=len(edges) + 1) / len(a)
    ei, ai = np.clip(ei, 1e-6, None), np.clip(ai, 1e-6, None)
    return float(np.sum((ai - ei) * np.log(ai / ei)))


def cutoff_table(y, score, cutoffs, profit_good: float = 1.0, loss_bad: float = 5.0) -> pd.DataFrame:
    """For each cut-off: approve if score >= cut-off. Shows the trade-off between
    approving more people and letting more defaulters through."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    rows = []
    for c in cutoffs:
        appr = s >= c
        n_appr = int(appr.sum())
        bads_appr = int(y[appr].sum())
        goods_appr = n_appr - bads_appr
        rows.append({
            "cutoff": float(c),
            "approval_rate": n_appr / len(y),
            "approved": n_appr,
            "bad_rate_approved": bads_appr / n_appr if n_appr else float("nan"),
            "bads_rejected_pct": 1 - bads_appr / max(int(y.sum()), 1),
            "goods_rejected_pct": 1 - goods_appr / max(int((1 - y).sum()), 1),
            "profit_units": goods_appr * profit_good - bads_appr * loss_bad,
        })
    return pd.DataFrame(rows)


def best_cutoff(y, score, profit_good: float = 1.0, loss_bad: float = 5.0) -> float:
    """The cut-off that maximises the illustrative profit."""
    cand = np.unique(np.asarray(score, dtype=float))
    t = cutoff_table(y, score, cand, profit_good, loss_bad)
    return float(t.loc[t["profit_units"].idxmax(), "cutoff"])
