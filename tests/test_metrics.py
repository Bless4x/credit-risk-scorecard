import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk import metrics


def test_auc_and_gini_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert metrics.auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.gini(1.0) == 1.0
    assert metrics.gini(0.5) == 0.0


def test_auc_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = rng.random(500) + 0.3 * y
    assert math.isclose(metrics.auc(y, p), roc_auc_score(y, p))


def test_ks_hand_example():
    # bads score 1,2,5; goods score 3,4,6. At score 2: 2/3 of bads vs 0 goods -> KS = 2/3,
    # and no other score gives as big a gap.
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([1, 2, 5, 3, 4, 6])
    r = metrics.ks_statistic(y, s)
    assert math.isclose(r["ks"], 2 / 3)
    assert r["at_score"] == 2.0


def test_ks_perfect_separation_and_no_separation():
    y = np.array([1, 1, 0, 0])
    assert metrics.ks_statistic(y, [1, 2, 3, 4])["ks"] == 1.0
    assert metrics.ks_statistic(y, [1, 2, 1, 2])["ks"] == 0.0


def test_ks_agrees_with_scipy():
    from scipy.stats import ks_2samp
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    s = rng.normal(0, 1, 400) - y
    assert math.isclose(metrics.ks_statistic(y, s)["ks"], ks_2samp(s[y == 1], s[y == 0]).statistic)


def test_gains_table_totals():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 1000)
    s = rng.normal(600, 30, 1000) - 40 * y
    t = metrics.gains_table(y, s)
    assert len(t) == 10 and t["count"].sum() == 1000 and t["bads"].sum() == y.sum()
    assert t["cum_bads_pct"].iloc[-1] == pytest.approx(1.0)
    assert t["bad_rate"].iloc[0] > t["bad_rate"].iloc[-1]  # riskiest decile first


def test_calibration_of_a_perfectly_calibrated_model():
    rng = np.random.default_rng(4)
    p = rng.random(50_000)
    y = (rng.random(50_000) < p).astype(int)
    t = metrics.calibration_table(y, p)
    assert np.allclose(t["predicted_pd"], t["actual_default_rate"], atol=0.02)


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 5000)
    assert metrics.psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert metrics.psi(a, a + 1.0) > 0.25


def test_cutoff_table_and_best_cutoff():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([400, 450, 500, 550, 600, 650])
    t = metrics.cutoff_table(y, s, [400, 500], profit_good=1, loss_bad=5)
    assert t.loc[0, "approval_rate"] == 1.0 and t.loc[0, "bad_rate_approved"] == pytest.approx(2 / 6)
    assert t.loc[1, "bad_rate_approved"] == 0.0 and t.loc[1, "profit_units"] == 4
    assert metrics.best_cutoff(y, s, 1, 5) == 500


def test_brier():
    assert metrics.brier([0, 1], [0.0, 1.0]) == 0.0
    assert metrics.brier([0, 1], [0.5, 0.5]) == 0.25


def test_pr_auc_hand_example_and_no_skill_level():
    # ranked riskiest first: bad, good, bad -> precision at each bad = 1/1 and 2/3
    y = np.array([1, 0, 1])
    assert math.isclose(metrics.pr_auc(y, [0.9, 0.5, 0.1]), (1.0 + 2 / 3) / 2)
    rng = np.random.default_rng(3)
    y = (rng.random(20000) < 0.2).astype(int)
    assert abs(metrics.pr_auc(y, rng.random(20000)) - 0.2) < 0.02  # no skill = the default rate
