"""Settings shared by the whole pipeline.

Everything a reviewer might want to change (paths, seed, feature lists,
scorecard scaling) lives here so it is decided in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The raw Kaggle file. Override with the CREDIT_RISK_DATA environment variable.
DATA_RAW = Path(os.environ.get("CREDIT_RISK_DATA", ROOT / "data" / "raw" / "credit_risk_dataset.csv"))

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
MODELS = ROOT / "models"
MODEL_FILE = MODELS / "scorecard.json"

SEED = 42
TARGET = "loan_status"  # 1 = the borrower defaulted, 0 = repaid

# Share of rows for each split (stratified on the target).
TRAIN_SHARE, VALID_SHARE, TEST_SHARE = 0.60, 0.20, 0.20

# Youngest age at which we accept someone could have started working.
MIN_WORKING_AGE = 14
MAX_PLAUSIBLE_AGE = 100

# What the applicant tells us, or what the credit bureau says about them.
APPLICANT_FEATURES = [
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

# Decided by the lender AFTER its own risk assessment: using them to predict
# risk is circular. Only used in the comparison model.
LENDER_FEATURES = ["loan_grade", "loan_int_rate"]

# Protected characteristic. Measured for information only, never used.
PROTECTED_FEATURES = ["person_age"]

CATEGORICAL = ["person_home_ownership", "loan_intent", "cb_person_default_on_file", "loan_grade"]

# Plain-English names used in reports and adverse action reasons.
DESCRIPTIONS = {
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership status",
    "person_emp_length": "Years in current employment",
    "loan_intent": "Purpose of the loan",
    "loan_amnt": "Loan amount requested",
    "loan_percent_income": "Loan amount as a share of income",
    "cb_person_default_on_file": "Previous default on credit bureau file",
    "cb_person_cred_hist_length": "Length of credit history (years)",
    "loan_grade": "Lender's internal loan grade",
    "loan_int_rate": "Interest rate set by the lender",
    "person_age": "Age",
}

# Binning and variable selection
MAX_BINS = 10          # starting number of quantile bins for numeric features
MIN_BIN_SHARE = 0.05   # every bin must hold at least 5% of the training rows
IV_MIN = 0.02          # below this a feature is "not useful"
IV_SUSPICIOUS = 0.5    # above this a feature is "too good to be true"
P_VALUE_MAX = 0.05

# Scorecard scaling: 600 points = odds of 50 good : 1 bad; 20 points doubles the odds.
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# Illustrative economics used only to suggest a cut-off:
# a repaid loan earns 1 unit of profit, a default loses 5 units.
PROFIT_GOOD = 1.0
LOSS_BAD = 5.0
