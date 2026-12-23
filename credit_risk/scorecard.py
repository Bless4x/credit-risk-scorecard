"""Turning a WoE logistic regression into a points-based scorecard.

Scaling ("points to double the odds", PDO):
    score = offset + factor * ln(odds of good)
    factor = PDO / ln(2)
    offset = base_score - factor * ln(base_odds)
With base_score 600, base_odds 50 and PDO 20: a score of 600 means 50 goods for
every bad, 620 means 100 : 1, 580 means 25 : 1.

The model gives ln(odds of BAD) = b0 + sum(b_i * WoE_i), and ln(odds of good) is
minus that, so each feature/bin earns
    points = -(b_i * WoE + b0 / n) * factor + offset / n
and the points across the n features add up to the score.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .woe import Binning


def scaling(base_score: float, base_odds: float, pdo: float) -> tuple[float, float]:
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    return factor, offset


def score_from_log_odds_bad(log_odds_bad, factor: float, offset: float):
    return offset - factor * np.asarray(log_odds_bad, dtype=float)


def pd_from_score(score, factor: float, offset: float):
    """Probability of default implied by a score."""
    log_odds_good = (np.asarray(score, dtype=float) - offset) / factor
    return 1.0 / (1.0 + np.exp(log_odds_good))


def points_table(binnings: dict[str, Binning], coefs: dict[str, float], intercept: float,
                 factor: float, offset: float) -> pd.DataFrame:
    n = len(coefs)
    rows = []
    for f, b in coefs.items():
        for label, w in binnings[f].woe.items():
            raw = -(b * w + intercept / n) * factor + offset / n
            rows.append({"feature": f, "bin": label, "woe": w, "coefficient": b,
                         "points_exact": raw, "points": int(round(raw))})
        # neutral points for values never seen in training (WoE 0)
        raw0 = -(intercept / n) * factor + offset / n
        rows.append({"feature": f, "bin": "(unseen value)", "woe": 0.0, "coefficient": b,
                     "points_exact": raw0, "points": int(round(raw0))})
    return pd.DataFrame(rows)


def applicant_points(df: pd.DataFrame, binnings: dict[str, Binning], table: pd.DataFrame) -> pd.DataFrame:
    """Points earned on each feature by each applicant (rounded points, as printed on the scorecard)."""
    out = {}
    for f in table["feature"].unique():
        lookup = table[table["feature"] == f].set_index("bin")["points"].to_dict()
        labels = binnings[f].labels(df[f])
        out[f] = labels.map(lambda l: lookup.get(l, lookup["(unseen value)"])).astype(int)
    pts = pd.DataFrame(out, index=df.index)
    pts["score"] = pts.sum(axis=1)
    return pts


def reason_codes(points_row: pd.Series, table: pd.DataFrame, labels: dict[str, str] | None = None,
                 descriptions: dict[str, str] | None = None, top: int = 3) -> list[dict]:
    """Adverse action reasons: the features where the applicant lost the most
    points compared with the best possible bin for that feature."""
    best = table[table["bin"] != "(unseen value)"].groupby("feature")["points"].max()
    lost = []
    for f, max_pts in best.items():
        gap = int(max_pts - points_row[f])
        if gap > 0:
            lost.append({
                "feature": f,
                "description": (descriptions or {}).get(f, f),
                "applicant_bin": (labels or {}).get(f, ""),
                "points": int(points_row[f]),
                "max_points": int(max_pts),
                "points_lost": gap,
            })
    lost.sort(key=lambda r: (-r["points_lost"], r["feature"]))
    return lost[:top]
