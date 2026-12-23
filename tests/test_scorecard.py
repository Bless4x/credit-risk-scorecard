import math

import numpy as np
import pandas as pd
import pytest

from credit_risk.scorecard import (applicant_points, pd_from_score, points_table, reason_codes, scaling,
                                   score_from_log_odds_bad)
from credit_risk.woe import Binning


def test_scaling_anchors_600_at_50_to_1_and_pdo_20():
    factor, offset = scaling(600, 50, 20)
    assert factor == pytest.approx(20 / math.log(2))
    # odds of good 50:1 -> ln(odds of bad) = -ln 50
    assert score_from_log_odds_bad(-math.log(50), factor, offset) == pytest.approx(600)
    assert score_from_log_odds_bad(-math.log(100), factor, offset) == pytest.approx(620)
    assert score_from_log_odds_bad(-math.log(25), factor, offset) == pytest.approx(580)
    assert pd_from_score(600, factor, offset) == pytest.approx(1 / 51)


@pytest.fixture
def toy_card():
    b1 = Binning("a", "categorical", groups={"x": "x", "y": "y"}, woe={"x": -0.5, "y": 0.8})
    b2 = Binning("b", "numeric", edges=[10.0], woe={"<= 10": 0.4, "> 10": -0.3})
    binnings = {"a": b1, "b": b2}
    coefs, intercept = {"a": 0.9, "b": 1.1}, -1.2
    factor, offset = scaling(600, 50, 20)
    return binnings, coefs, intercept, factor, offset, points_table(binnings, coefs, intercept, factor, offset)


def test_points_add_up_to_the_model_score(toy_card):
    binnings, coefs, intercept, factor, offset, table = toy_card
    df = pd.DataFrame({"a": ["x", "y", "y"], "b": [5.0, 20.0, 5.0]})
    exact = table.set_index(["feature", "bin"])["points_exact"]
    for _, row in df.iterrows():
        la, lb = binnings["a"].labels(pd.Series([row.a])).iloc[0], binnings["b"].labels(pd.Series([row.b])).iloc[0]
        log_odds_bad = intercept + coefs["a"] * binnings["a"].woe[la] + coefs["b"] * binnings["b"].woe[lb]
        assert exact[("a", la)] + exact[("b", lb)] == pytest.approx(score_from_log_odds_bad(log_odds_bad, factor, offset))
    pts = applicant_points(df, binnings, table)
    assert (pts["score"] == pts["a"] + pts["b"]).all()


def test_riskier_bin_earns_fewer_points(toy_card):
    table = toy_card[-1].set_index(["feature", "bin"])["points"]
    assert table[("a", "y")] < table[("a", "x")]
    assert table[("b", "<= 10")] < table[("b", "> 10")]


def test_reason_codes_rank_by_points_lost(toy_card):
    binnings, *_, table = toy_card
    df = pd.DataFrame({"a": ["y"], "b": [5.0]})
    pts = applicant_points(df, binnings, table).iloc[0]
    reasons = reason_codes(pts, table, top=3)
    assert [r["feature"] for r in reasons] == ["a", "b"]  # a loses more points (bigger coef x WoE gap)
    assert all(r["points_lost"] > 0 for r in reasons)
    best = applicant_points(pd.DataFrame({"a": ["x"], "b": [50.0]}), binnings, table).iloc[0]
    assert reason_codes(best, table) == []


def test_logit_on_woe_recovers_positive_coefficients(synthetic_loans):
    from credit_risk.modelling import select_and_fit
    from credit_risk.woe import fit_all, transform_all
    df = synthetic_loans
    feats = ["person_income", "loan_percent_income", "person_home_ownership"]
    b = fit_all(df, df["loan_status"], feats, ["person_home_ownership"])
    res, kept, _ = select_and_fit(transform_all(df, b), df["loan_status"])
    assert set(kept) == set(feats)
    assert (res.params.drop("const") > 0).all()
    # with WoE inputs each coefficient should be close to 1 when the feature is the only driver of its own effect
    assert np.all(np.abs(res.params.drop("const") - 1) < 0.5)
