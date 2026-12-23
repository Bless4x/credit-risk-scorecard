# Credit risk scorecard

**Try it live:** https://blessedmasai-credit-risk-demo.vercel.app (runs in your browser, no install).

An explainable model that predicts whether a personal loan will default, built the way retail banks build
application scorecards: clean the data, bin every feature with **Weight of Evidence (WoE)**, select features with
**Information Value (IV)**, fit a **logistic regression**, turn it into a **points-based scorecard**, and give every
declined applicant the **reasons** for their score.

> In lending, a model you can't explain is a model you can't use.

New to credit risk? Start with [LEARN.md](LEARN.md), a beginner's guide to every idea used here.
The full generated results are in [reports/REPORT.md](reports/REPORT.md).

## Why this project

A lender has to answer three questions for every application: *how likely is this person to default, should we
lend, and if not, why not?* A black-box model can answer the first two. Only an explainable one answers the third,
which customers, auditors and regulators all ask. This project answers all three and is honest about the
choices that make a model fair and usable, not just accurate.

## Results (test set: 6,482 loans never used for fitting or tuning)

| Model | AUC | Gini | KS | Brier | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **Applicant-only WoE scorecard (main model)** | **0.8125** | **0.6250** | **0.4730** | **0.1209** | **0.6529** |
| One-hot logistic regression baseline | 0.8092 | 0.6183 | 0.4781 | 0.1236 | 0.6328 |
| Comparison only: + lender's grade and interest rate | 0.8736 | 0.7472 | 0.6055 | 0.0996 | 0.7441 |

Rounded to 4 decimal places from [reports/metrics.json](reports/metrics.json). Brier: lower is better.
PR-AUC should be compared with the test default rate of 0.2186, the level a model with no skill would get.
KS for the main model is measured on its whole-number points score; on its unrounded PD it is 0.4739.
`python scripts/check_metrics.py` recomputes these numbers independently (scipy and scikit-learn) and
compares them with metrics.json.

* The binned WoE scorecard performs about the same as a plain one-hot logistic regression on the same
  features (AUC 0.8125 vs 0.8092, KS 0.4730 vs 0.4781), so the readable points format costs very little
  ranking power here. Neither is clearly better.
* Train AUC 0.8182 vs test AUC 0.8125: no sign of overfitting. Score stability (PSI) train vs test: 0.0019.
* Cut-off **537 points** (chosen on the validation set with an illustrative "1 unit profit per good loan,
  5 units lost per default" rule) approves **55.57%** of test applicants with a **8.47%** default rate among
  them, against 21.86% if everyone were approved.
* The comparison model looks better, but it cheats: grade and interest rate are set by the lender *after* its own
  risk assessment, so the model is partly reading back the old decision. It is shown only to make that point.

| ROC curve | KS chart |
|---|---|
| ![ROC](reports/figures/roc.png) | ![KS](reports/figures/ks.png) |
| **Score distribution** | **Calibration** |
| ![Scores](reports/figures/score_distribution.png) | ![Calibration](reports/figures/calibration.png) |

![Information value](reports/figures/information_value.png)

### What drives the score

All seven coefficients are positive and significant (p < 0.0001), as they must be for the scorecard to make
sense. From the safest bin to the riskiest, holding everything else equal, the odds of default are multiplied by:

| Feature | Safest bin | Riskiest bin | Odds multiplied by |
|---|---|---|---:|
| Loan amount as a share of income | <= 0.05 | > 0.32 | 13.52 |
| Annual income | > 110,000 | <= 28,800 | 5.01 |
| Home ownership | OWN | RENT + OTHER | 4.53 |
| Previous default on bureau file | N | Y | 2.98 |
| Loan purpose | VENTURE | DEBTCONSOLIDATION | 2.57 |
| Loan amount | <= 8,000 | > 18,695 | 1.85 |
| Years employed | > 10 | Missing | 1.47 |

### An explained decision

```text
$ python -m credit_risk.score --example
Applicant 1
    Loan amount as a share of income           0.22
    Annual income                              45000
    Home ownership status                      RENT
    Previous default on credit bureau file     Y
    Purpose of the loan                        MEDICAL
    Loan amount requested                      10000
    Years in current employment                not given
    Actual outcome (known only in hindsight)   repaid
  Score: 477   Probability of default: 0.5927   Decision at cut-off 537: DECLINE
  Main reasons the score is lower (adverse action reasons):
    1. Home ownership status (RENT + OTHER): 62 points, 44 below the best possible 106
    2. Previous default on credit bureau file (Y): 50 points, 32 below the best possible 82
    3. Purpose of the loan (MEDICAL): 66 points, 24 below the best possible 90
```

This applicant was declined but in fact repaid. A PD of 0.59 means roughly 4 in 10 applicants like this one
still repay: a scorecard is right about groups, not certain about individuals.

## Key decisions

| Decision | Why |
|---|---|
| Removed 165 duplicates, 5 ages over 100, 2 impossible employment lengths (32,581 -> 32,409 rows) | Rows that cannot be real; duplicates could sit in both train and test and flatter results |
| Kept missing employment length as its own bin | In the training split, missing rows default at 33.5% vs 21.5%: the gap is information |
| Kept high incomes | WoE binning puts them in the top bin, so they cannot distort the model |
| No `loan_grade` or `loan_int_rate` in the main model | Set by the lender after assessing risk: circular, and not known for a new applicant |
| No `person_age` | Protected characteristic in many jurisdictions (its IV was only 0.0107 anyway) |
| WoE binning fitted on training data only, monotonic, each bin >= 5% of rows | No test leakage; risk that moves in one direction is easy to defend |
| Variables kept only with IV >= 0.02, positive coefficient and p < 0.05 | Each feature must carry signal and push the score the way its bins say |
| 600 points = 50:1 odds, 20 points to double the odds | Common industry scaling |

## How to run

```bash
pip install -r requirements.txt

# 1. Get the data (needs a Kaggle token, see the top of the script)
python scripts/download_data.py
#    or, if you already have the CSV:
python scripts/download_data.py --from path/to/credit_risk_dataset.csv

# 2. Run the whole pipeline: writes reports/, figures and models/scorecard.json
python -m credit_risk.train          # or: python scripts/run_all.py

# 3. Score applicants and see their reason codes
python -m credit_risk.score --example
python -m credit_risk.score --input examples/applicants.json --cutoff 550

# 4. Optional: recompute the headline numbers independently and compare with metrics.json
python scripts/check_metrics.py

# 5. Tests (synthetic data, no download needed)
pytest
```

The data set is [laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (CC0).
It is not stored in this repository. Results are reproducible: every random step uses seed 42.

## Project structure

```text
credit_risk/
  config.py       paths, seed, feature lists, scorecard scaling
  data.py         loading, audit and cleaning (with a row-count log), stratified 60/20/20 split
  woe.py          WoE binning (monotonic, minimum bin size, missing bin) and Information Value
  modelling.py    statsmodels logistic regression, sign/p-value selection, VIF, one-hot baseline
  scorecard.py    PDO scaling, points table, reason codes
  metrics.py      AUC, Gini, KS, gains table, calibration, PSI, cut-off trade-off
  plots.py        charts
  report.py       writes reports/REPORT.md
  train.py        the end-to-end pipeline
  score.py        command-line scorer with reason codes
scripts/          download_data.py, run_all.py, check_metrics.py (independent metric check)
tests/            pytest tests on small synthetic data
models/           scorecard.json (bins, WoE, coefficients, points: human-readable)
reports/          REPORT.md, metrics.json, figures/, tables/ (CSV)
examples/         three made-up applicants for the scorer
```

## Limitations

* **Only approved loans.** The data contains loans that were granted, so we never see how rejected applicants
  would have behaved. Real scorecards correct for this with *reject inference*.
* **Public data of unclear origin.** The Kaggle page does not document where the loans come from, when they
  were made, what currency is used or how "default" was defined (for example, how many days late). The data
  may be partly simulated. Results show the method working, not how a model would perform at a real lender.
  No dates, no currency and no applicant IDs. In 374 rows the supplied
  `loan_percent_income` is more than 1 percentage point below `loan_amnt / person_income`; the cause is unknown.
* **No time dimension.** The split is random, not out-of-time, so it cannot show how the model ages.
* **Calibration is good, not perfect.** In the test set the model over-predicts in deciles 8 and 9
  (0.3098 predicted vs 0.2562 actual; 0.4667 vs 0.3781) and under-predicts in decile 3 (0.0574 vs 0.0972)
  and in the riskiest decile 10 (0.7477 vs 0.8197).
* **Variable selection used the training data's p-values** (drop, refit, repeat). That is standard for
  scorecards but makes the final p-values look a little more certain than they are.
* **Illustrative economics.** The 1 : 5 profit-to-loss ratio behind the cut-off is an assumption.
* **Fairness checked only partly.** Age is excluded, but home ownership, loan purpose and credit history length
  may act as proxies for protected groups; the data has no group labels to test this.

## What a bank would do next

1. Build on its own applications, including rejected ones (reject inference), with an out-of-time test period.
2. Add bureau data (CRB reports in Kenya), mobile money and bank statement behaviour.
3. Calibrate PDs to the long-run default rate and validate independently before use.
4. Test for disparate impact across protected groups and document the result.
5. Monitor monthly: score PSI, characteristic stability, actual vs expected default by score band.
6. Set the cut-off from real margins, loss given default and risk appetite, and review it regularly.

## Licence

MIT, see [LICENSE](LICENSE).
