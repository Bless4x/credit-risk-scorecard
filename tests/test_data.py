import numpy as np
import pandas as pd

from credit_risk.data import clean, split


def _raw():
    rows = [
        # age, income, home, emp, intent, grade, amount, rate, status, pct, default, hist
        (25, 50000, "RENT", 3.0, "EDUCATION", "A", 5000, 10.0, 0, 0.10, "N", 3),
        (25, 50000, "RENT", 3.0, "EDUCATION", "A", 5000, 10.0, 0, 0.10, "N", 3),  # duplicate
        (144, 60000, "OWN", 5.0, "MEDICAL", "B", 6000, 11.0, 0, 0.10, "N", 4),     # impossible age
        (22, 59000, "RENT", 123.0, "PERSONAL", "D", 35000, 16.0, 1, 0.59, "Y", 3),  # impossible employment
        (30, 40000, "MORTGAGE", np.nan, "VENTURE", "C", 4000, np.nan, 1, 0.10, "N", 5),  # missing kept
    ]
    cols = ["person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent", "loan_grade",
            "loan_amnt", "loan_int_rate", "loan_status", "loan_percent_income", "cb_person_default_on_file",
            "cb_person_cred_hist_length"]
    return pd.DataFrame(rows, columns=cols)


def test_clean_removes_only_impossible_rows_and_logs_counts():
    df, log = clean(_raw())
    assert len(df) == 2
    removed = {s["step"]: s["rows_removed"] for s in log}
    assert removed["Exact duplicates"] == 1
    assert removed["Impossible age"] == 1
    assert removed["Impossible employment length"] == 1
    assert df["person_emp_length"].isna().sum() == 1  # missing values are kept for later treatment
    for s in log:
        assert s["rows_before"] - s["rows_removed"] == s["rows_after"]


def test_split_is_stratified_disjoint_and_reproducible():
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame({"id": np.arange(n), "loan_status": (rng.random(n) < 0.22).astype(int)})
    tr, va, te = split(df, seed=42)
    assert (len(tr), len(va), len(te)) == (3000, 1000, 1000)
    assert not (set(tr["id"]) & set(te["id"])) and not (set(va["id"]) & set(te["id"]))
    rates = [d["loan_status"].mean() for d in (tr, va, te)]
    assert max(rates) - min(rates) < 0.005
    tr2, _, _ = split(df, seed=42)
    assert tr["id"].tolist() == tr2["id"].tolist()


def test_missing_value_check_compares_default_rates():
    from credit_risk.data import missing_value_check

    df = pd.DataFrame({"person_emp_length": [1.0, np.nan, np.nan, 3.0], "loan_status": [0, 1, 0, 0]})
    (row,) = missing_value_check(df, ["person_emp_length"])
    assert row["missing"] == 2
    assert row["default_rate_missing"] == 0.5 and row["default_rate_present"] == 0.0
