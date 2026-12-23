"""Model fitting: WoE logistic regression (the scorecard) and a one-hot baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor


def fit_logit(X: pd.DataFrame, y: pd.Series):
    """Unpenalised logistic regression with statsmodels, so we get standard errors and p-values."""
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    return sm.Logit(np.asarray(y, dtype=float), Xc).fit(disp=False, maxiter=200)


def select_and_fit(X: pd.DataFrame, y: pd.Series, p_max: float = 0.05):
    """Fit, then repeatedly drop the worst offending feature until every
    coefficient is positive (as it must be with our WoE sign convention) and
    statistically significant. Returns the final fit and a log of what was dropped."""
    features = list(X.columns)
    log = []
    while True:
        res = fit_logit(X[features], y)
        params = res.params.drop("const")
        pvals = res.pvalues.drop("const")
        wrong_sign = params[params <= 0]
        if len(wrong_sign):
            f = wrong_sign.idxmin()
            log.append({"feature": f, "reason": f"coefficient {params[f]:.4f} is not positive (sign flipped, "
                        "usually because another correlated feature already carries the same information)"})
            features.remove(f)
            continue
        weak = pvals[pvals > p_max]
        if len(weak):
            f = weak.idxmax()
            log.append({"feature": f, "reason": f"p-value {pvals[f]:.4f} above {p_max}"})
            features.remove(f)
            continue
        return res, features, log


def coefficient_table(res) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({
        "coefficient": res.params,
        "std_error": res.bse,
        "z": res.tvalues,
        "p_value": res.pvalues,
        "ci_low": ci[0],
        "ci_high": ci[1],
    })
    t["odds_ratio"] = np.exp(t["coefficient"])
    return t.reset_index().rename(columns={"index": "term"})


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Variance Inflation Factor: how much each feature is explained by the others.
    Above about 5 suggests the features overlap heavily."""
    Xc = sm.add_constant(X.astype(float), has_constant="add").to_numpy()
    return pd.DataFrame({
        "feature": X.columns,
        "vif": [float(variance_inflation_factor(Xc, i + 1)) for i in range(X.shape[1])],
    })


def predict_logit(res, X: pd.DataFrame, features: list[str]) -> np.ndarray:
    Xc = sm.add_constant(X[features].astype(float), has_constant="add")
    return np.asarray(res.predict(Xc))


class CapLog(BaseEstimator, TransformerMixin):
    """Cap a column at a percentile learned on the training data, then take log(1 + x)."""

    def __init__(self, quantile: float = 0.995):
        self.quantile = quantile

    def fit(self, X, y=None):
        self.cap_ = np.nanquantile(np.asarray(X, dtype=float), self.quantile, axis=0)
        return self

    def transform(self, X):
        return np.log1p(np.minimum(np.asarray(X, dtype=float), self.cap_))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


def onehot_baseline(numeric: list[str], categorical: list[str], seed: int) -> Pipeline:
    """A plain logistic regression on raw (cleaned) features, no WoE.

    Numeric: income capped at the train 99.5th percentile and logged; missing
    values filled with the train median plus a 0/1 "was missing" flag; scaled.
    Categorical: one column per category.
    """
    income = [c for c in numeric if c == "person_income"]
    other = [c for c in numeric if c != "person_income"]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler())])
    inc_pipe = Pipeline([("caplog", CapLog(0.995)), ("scale", StandardScaler())])
    ct = ColumnTransformer([
        ("income", inc_pipe, income),
        ("num", num_pipe, other),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", ct), ("model", LogisticRegression(max_iter=2000, random_state=seed))])
