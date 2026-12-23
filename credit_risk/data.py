"""Loading, auditing, cleaning and splitting the loan data.

Every cleaning step is written to a log (with row counts) so the report can
show exactly what was removed and why.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path or config.DATA_RAW)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found at {path}. Run `python scripts/download_data.py` first "
            "(see README), or set CREDIT_RISK_DATA to the CSV's location."
        )
    return pd.read_csv(path)


def _step(log: list, step: str, reason: str, before: int, after: int, note: str = "") -> None:
    log.append(
        {
            "step": step,
            "reason": reason,
            "rows_before": int(before),
            "rows_removed": int(before - after),
            "rows_after": int(after),
            "note": note,
        }
    )


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Remove rows that cannot be real; record (but keep) other oddities.

    Rules that need statistics from the data (imputation, income caps) are NOT
    applied here, because they must be learned from the training split only.
    """
    log: list[dict] = []
    df = df.copy()
    n = len(df)
    _step(log, "Load", "Raw file as downloaded from Kaggle", n, n)

    dup = df.duplicated()
    df = df.loc[~dup]
    _step(
        log, "Exact duplicates", "Identical rows on every column. They add no information and, if one copy "
        "lands in training and the other in test, the test score is flattered.", n, len(df),
    )
    n = len(df)

    df = df.loc[df["person_age"] <= config.MAX_PLAUSIBLE_AGE]
    _step(log, "Impossible age", f"Age above {config.MAX_PLAUSIBLE_AGE} years (e.g. 123, 144) is a data entry error.", n, len(df))
    n = len(df)

    too_long = df["person_emp_length"] > (df["person_age"] - config.MIN_WORKING_AGE)
    df = df.loc[~too_long.fillna(False)]
    _step(
        log, "Impossible employment length",
        f"Employment length longer than (age - {config.MIN_WORKING_AGE}), e.g. 123 years for a 22-year-old.",
        n, len(df),
    )
    n = len(df)

    # Checks that do not remove rows: recorded so a reader knows they were looked at.
    hist_too_long = int((df["cb_person_cred_hist_length"] > df["person_age"] - config.MIN_WORKING_AGE).sum())
    _step(log, "Credit history longer than age allows", "Checked; no rows affected" if hist_too_long == 0
          else f"{hist_too_long} rows flagged, kept", n, n)

    implied = df["loan_amnt"] / df["person_income"]
    mismatch = int(((implied - df["loan_percent_income"]).abs() > 0.011).sum())
    _step(
        log, "loan_percent_income consistency",
        "Compared the supplied loan_percent_income with loan_amnt / person_income.", n, n,
        note=f"{mismatch} rows differ by more than 1 percentage point (supplied value always lower). "
        "Kept as supplied: we cannot tell which field is wrong.",
    )

    treatment = {
        "person_emp_length": "Kept. Missing values get their own bin in the WoE model and a train-median fill "
        "plus a 0/1 missing flag in the one-hot baseline. Whether missingness predicts default is checked on "
        "the training split only (see the missing-value check below).",
        "loan_int_rate": "Kept. Only used by the comparison model, where missing values get their own bin. "
        "Checked on the training split only.",
    }
    for col, how in treatment.items():
        miss = df[col].isna()
        _step(log, f"Missing {col}", how, n, n, note=f"{int(miss.sum())} missing ({miss.mean():.2%}).")

    q999 = df["person_income"].quantile(0.999)
    big = int((df["person_income"] > q999).sum())
    _step(
        log, "Income outliers", "Kept. Binning puts very high incomes in the top bin, so they cannot dominate "
        "the WoE model. The one-hot baseline caps income at the training 99.5th percentile and takes logs.",
        n, n, note=f"{big} rows above the 99.9th percentile ({q999:,.0f}); maximum {df['person_income'].max():,.0f}.",
    )
    return df.reset_index(drop=True), log


def missing_value_check(train: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Does a missing value carry information? Compare the default rate of rows with and
    without a value. Done on the TRAINING split only, because it informs a modelling choice."""
    rows = []
    for col in columns:
        miss = train[col].isna()
        rows.append({
            "feature": col,
            "missing": int(miss.sum()),
            "missing_share": float(miss.mean()),
            "default_rate_missing": float(train.loc[miss, config.TARGET].mean()) if miss.any() else float("nan"),
            "default_rate_present": float(train.loc[~miss, config.TARGET].mean()),
        })
    return rows


def split(df: pd.DataFrame, seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 split so each part has the same default rate."""
    y = df[config.TARGET]
    train, rest = train_test_split(df, test_size=config.VALID_SHARE + config.TEST_SHARE, stratify=y, random_state=seed)
    rel_test = config.TEST_SHARE / (config.VALID_SHARE + config.TEST_SHARE)
    valid, test = train_test_split(rest, test_size=rel_test, stratify=rest[config.TARGET], random_state=seed)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def split_summary(parts: dict[str, pd.DataFrame]) -> list[dict]:
    return [
        {"split": k, "rows": int(len(v)), "defaults": int(v[config.TARGET].sum()),
         "default_rate": float(v[config.TARGET].mean())}
        for k, v in parts.items()
    ]


def as_numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
