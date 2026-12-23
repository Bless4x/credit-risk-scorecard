"""Independent check of the headline numbers in reports/metrics.json.

A model validator does not trust the builder's own metric code. This script
rescores the data with the SAVED scorecard (models/scorecard.json) and
recomputes the headline numbers with different tools:

* AUC with scikit-learn's roc_auc_score
* KS with scipy.stats.ks_2samp on the two score groups (bads vs goods)
* PR-AUC with scikit-learn's average_precision_score
* approval rate, bad rate and profit at the cut-off with a plain Python loop

Then it compares each one with metrics.json and prints PASS or FAIL.

    python scripts/check_metrics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from credit_risk import config  # noqa: E402
from credit_risk.data import clean, load_raw, split  # noqa: E402
from credit_risk.score import Scorecard  # noqa: E402

# AUC can differ in the 7th decimal place because the saved model recomputes
# PDs in a different order of floating-point operations, which can break ties
# differently. Everything else should agree to rounding error.
TOL_AUC = 1e-6
TOL = 1e-9


def main() -> int:
    m = json.loads((config.REPORTS / "metrics.json").read_text(encoding="utf-8"))
    card = Scorecard.load()
    df, _ = clean(load_raw())
    train, valid, test = split(df)
    failures = 0

    def check(name: str, ours: float, reported: float, tol: float) -> None:
        nonlocal failures
        ok = abs(ours - reported) <= tol
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<42} independent {ours:.10f}   metrics.json {reported:.10f}")

    for split_name, d in (("train", train), ("validation", valid), ("test", test)):
        rep = m["performance"]["main_scorecard"][split_name]
        scored = card.score(d)
        y = d[config.TARGET].to_numpy()
        score = scored["score"].to_numpy()
        pd_ = scored["probability_of_default"].to_numpy()
        check(f"{split_name}: AUC (sklearn)", roc_auc_score(y, pd_), rep["auc"], TOL_AUC)
        check(f"{split_name}: Gini = 2 x AUC - 1", 2 * roc_auc_score(y, pd_) - 1, rep["gini"], 2 * TOL_AUC)
        check(f"{split_name}: KS on score (scipy ks_2samp)", ks_2samp(score[y == 1], score[y == 0]).statistic,
              rep["ks"], TOL)
        check(f"{split_name}: PR-AUC (sklearn)", average_precision_score(y, pd_), rep["pr_auc"], TOL_AUC)

    # The cut-off, counted by hand on the test set
    cut = m["cutoff"]["chosen"]
    y = test[config.TARGET].tolist()
    score = card.score(test)["score"].tolist()
    approved = bads = 0
    for yi, si in zip(y, score):
        if si >= cut:
            approved += 1
            bads += yi
    goods = approved - bads
    rep = m["cutoff"]["test"]
    check(f"test: approval rate at cut-off {cut:g}", approved / len(y), rep["approval_rate"], TOL)
    check(f"test: bad rate among approved at {cut:g}", bads / approved, rep["bad_rate_approved"], TOL)
    check("test: profit units (+1 good, -5 bad)", goods * config.PROFIT_GOOD - bads * config.LOSS_BAD,
          rep["profit_units"], TOL)

    print(f"\n{'All checks passed.' if failures == 0 else f'{failures} check(s) failed.'}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
