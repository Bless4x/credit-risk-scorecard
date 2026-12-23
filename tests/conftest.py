import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_loans():
    """Small made-up loan book where risk rises with loan-to-income and falls with income."""
    rng = np.random.default_rng(0)
    n = 4000
    income = rng.lognormal(10.8, 0.5, n)
    lti = np.clip(rng.normal(0.18, 0.1, n), 0.01, 0.8)
    home = rng.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], n, p=[0.5, 0.1, 0.38, 0.02])
    emp = rng.integers(0, 20, n).astype(float)
    emp[rng.random(n) < 0.05] = np.nan
    z = -2.0 + 6 * lti - 0.8 * (np.log(income) - 10.8) + 0.8 * (home == "RENT") - 0.5 * (home == "OWN")
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"person_income": income, "loan_percent_income": lti, "person_home_ownership": home,
                         "person_emp_length": emp, "loan_status": y})
