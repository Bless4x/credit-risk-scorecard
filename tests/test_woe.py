import math

import numpy as np
import pandas as pd

from credit_risk.woe import MISSING, Binning, fit_binning, iv_strength, numeric_labels, woe_iv_table


def test_woe_matches_hand_calculation():
    # 2 bins. Bin A: 10 bads, 90 goods. Bin B: 30 bads, 70 goods. Totals 40 bads, 160 goods.
    labels = pd.Series(["A"] * 100 + ["B"] * 100)
    y = pd.Series([1] * 10 + [0] * 90 + [1] * 30 + [0] * 70)
    t = woe_iv_table(labels, y).set_index("bin")
    exp_a = math.log(((10 + 0.5) / 40) / ((90 + 0.5) / 160))
    exp_b = math.log(((30 + 0.5) / 40) / ((70 + 0.5) / 160))
    assert math.isclose(t.loc["A", "woe"], exp_a, rel_tol=1e-12)
    assert math.isclose(t.loc["B", "woe"], exp_b, rel_tol=1e-12)
    # risky bin has positive WoE, safe bin negative (our sign convention)
    assert t.loc["B", "woe"] > 0 > t.loc["A", "woe"]
    iv = ((t["dist_bad"] - t["dist_good"]) * t["woe"]).sum()
    assert math.isclose(t["iv"].sum(), iv) and iv > 0


def test_iv_is_zero_when_feature_has_no_signal():
    labels = pd.Series(["A"] * 200 + ["B"] * 200)
    y = pd.Series(([1] * 50 + [0] * 150) * 2)
    assert woe_iv_table(labels, y)["iv"].sum() < 1e-3


def test_iv_strength_labels():
    assert iv_strength(0.01) == "not useful"
    assert iv_strength(0.05) == "weak"
    assert iv_strength(0.2) == "medium"
    assert iv_strength(0.4) == "strong"
    assert iv_strength(0.9) == "suspiciously strong"


def test_numeric_binning_is_monotonic_and_respects_min_size(synthetic_loans):
    df = synthetic_loans
    b = fit_binning(df["loan_percent_income"], df["loan_status"], "loan_percent_income", categorical=False,
                    max_bins=10, min_share=0.05)
    t = b.table
    assert (t["share"] >= 0.05).all()
    rates = t["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) > 0), "risk should rise with loan-to-income"
    assert np.all(np.diff(t["woe"].to_numpy()) > 0)


def test_missing_values_get_their_own_bin(synthetic_loans):
    df = synthetic_loans
    b = fit_binning(df["person_emp_length"], df["loan_status"], "person_emp_length", categorical=False)
    assert MISSING in b.woe
    out = b.labels(pd.Series([np.nan, 3.0]))
    assert out.iloc[0] == MISSING


def test_rare_category_is_merged(synthetic_loans):
    df = synthetic_loans
    b = fit_binning(df["person_home_ownership"], df["loan_status"], "person_home_ownership", categorical=True,
                    min_share=0.05)
    assert "OTHER" not in b.woe  # 2% of rows, merged into a larger group
    assert any("OTHER" in k for k in b.woe)
    assert b.groups["OTHER"] in b.woe


def test_unseen_category_gets_neutral_woe(synthetic_loans):
    df = synthetic_loans
    b = fit_binning(df["person_home_ownership"], df["loan_status"], "person_home_ownership", categorical=True)
    assert b.transform(pd.Series(["SHARED_HOUSING"])).iloc[0] == 0.0


def test_binning_learned_on_train_is_applied_unchanged():
    """No leakage: test data must be cut at the training edges, whatever its own distribution."""
    b = Binning("x", "numeric", edges=[1.0, 2.0], woe={"<= 1": -1.0, "(1, 2]": 0.0, "> 2": 1.0})
    x = pd.Series([0.5, 1.0, 1.5, 2.0, 99.0])
    assert b.labels(x).tolist() == ["<= 1", "<= 1", "(1, 2]", "(1, 2]", "> 2"]
    assert b.transform(x).tolist() == [-1.0, -1.0, 0.0, 0.0, 1.0]


def test_binning_round_trips_through_dict(synthetic_loans):
    df = synthetic_loans
    b = fit_binning(df["person_income"], df["loan_status"], "person_income", categorical=False)
    b2 = Binning.from_dict(b.to_dict())
    assert np.allclose(b.transform(df["person_income"]), b2.transform(df["person_income"]))


def test_numeric_labels():
    assert numeric_labels([5, 10]) == ["<= 5", "(5, 10]", "> 10"]
    assert numeric_labels([]) == ["All"]
