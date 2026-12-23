# Learning credit risk from this project

A beginner's guide, about a 20-minute read. It assumes you know basic statistics (averages, percentages,
a little regression) and nothing about lending. Each section ends with **In the code**, pointing to where
the idea lives in this repository. Numbers quoted come from [reports/metrics.json](reports/metrics.json).

---

## 1. What is credit risk?

When a bank, SACCO or mobile lender gives you money today in exchange for repayments later, it takes a risk:
you might not pay it back. **Credit risk** is the risk of losing money because a borrower does not repay.

Think of a Nairobi SACCO lending KES 50,000 to a member. If the member repays with interest, the SACCO earns
perhaps KES 6,000. If the member stops paying after two instalments, the SACCO may lose KES 40,000 or more.
One bad loan can wipe out the profit from several good ones. That lopsidedness is why lenders spend so much
effort predicting who will repay.

## 2. Default

A loan **defaults** when the borrower fails to meet the agreed terms, usually defined as being a certain number
of days late (90 days past due is a common definition). In this data set the column `loan_status` is already
labelled for us: **1 = defaulted ("bad")**, **0 = repaid ("good")**. About 21.87% of the loans defaulted.
The data set does not say which definition of default was used. A real bank always writes its definition down
first, because everything else depends on it.

Credit people say "bad" and "good" a lot. It is not a judgement of the person, just shorthand for the outcome.

## 3. Probability of default (PD)

We cannot know in advance whether one particular person will default. What we can estimate is the
**probability of default (PD)**: out of 100 applicants who look like this one, how many would we expect to
default? A PD of 0.08 means "about 8 in 100".

PD is one of three numbers banks use to estimate expected losses:

> Expected loss = PD x LGD x EAD

* **PD**: how likely the borrower is to default.
* **LGD** (loss given default): the share of the money lost if they do default, after recoveries.
* **EAD** (exposure at default): how much is owed at the moment of default.

This project only models PD.

**In the code:** `Scorecard.probability_of_default` in [credit_risk/score.py](credit_risk/score.py).

## 4. Why logistic regression?

### Odds and log-odds

Probabilities live between 0 and 1, which makes them awkward to model with a straight line. So we change the
scale twice.

* **Odds** = PD / (1 - PD). A PD of 0.20 is odds of 0.20 / 0.80 = 0.25, "1 bad for every 4 goods".
* **Log-odds** = ln(odds). ln(0.25) = -1.386. Log-odds can be any number from minus to plus infinity, so a
  straight line can model them.

Logistic regression says:

> log-odds of default = b0 + b1 x feature1 + b2 x feature2 + ...

and to get back to a probability we use the **sigmoid** function:

> PD = 1 / (1 + e^(-log-odds))

The sigmoid squeezes any number into the range 0 to 1: very negative log-odds give a PD near 0, zero gives
0.5, very positive gives a PD near 1.

### A worked example

Suppose a tiny model is:

> log-odds of default = -1.2 + 0.8 x (1 if the applicant has a previous default, else 0)

* **No previous default:** log-odds = -1.2. Odds = e^-1.2 = 0.301. PD = 1 / (1 + e^1.2) = **0.2315**.
* **Previous default:** log-odds = -1.2 + 0.8 = -0.4. Odds = e^-0.4 = 0.670. PD = **0.4013**.

The coefficient 0.8 does not mean "PD goes up by 0.8". It means the **odds** are multiplied by
e^0.8 = **2.23**. That multiplier is called the **odds ratio**. Check it: 0.670 / 0.301 = 2.23.

### Why banks like it

1. **Every coefficient has a meaning** you can say out loud: "a previous default multiplies the odds of default
   by 2.2".
2. It produces a genuine **probability**, which feeds pricing, provisioning and capital.
3. It is **stable** and hard to overfit with a sensible number of features.
4. Regulators and model-validation teams know it well.

More complex models (gradient boosting, neural networks) can be a little more accurate, but explaining each
decision is much harder. In this project the plain logistic regression and the scorecard reach a test AUC of
0.8092 and 0.8125 respectively.

**In the code:** `fit_logit` and `select_and_fit` in [credit_risk/modelling.py](credit_risk/modelling.py) use
statsmodels, which reports standard errors and p-values for every coefficient.

## 5. Cleaning the data first

Before modelling, check that each row could be real. This project:

* removed **165 exact duplicate** rows (otherwise one copy can land in training and the other in test, and
  the model gets marked on an exam it has already seen);
* removed **5 rows with ages over 100** (123 and 144 years);
* removed **2 rows** where years of employment (123) were longer than the person had been alive minus 14;
* kept missing employment length, because in the training data applicants who left it blank defaulted at
  33.46% vs 21.55%: the gap is information, not noise. (This comparison uses the training split only, because
  it drives a modelling choice; the test set must not influence any choice);
* kept very high incomes, because binning (next section) stops them from distorting anything.

32,581 rows became 32,409. Every step and its row counts are in the cleaning table of
[reports/REPORT.md](reports/REPORT.md).

The data is then split, **stratified** so each part has the same default rate: 60% **train** (fit the model),
20% **validation** (make choices such as the cut-off), 20% **test** (marked once, at the end).

**In the code:** `clean` and `split` in [credit_risk/data.py](credit_risk/data.py).

## 6. Weight of Evidence (WoE) and Information Value (IV)

### Binning

Instead of feeding raw income into the model, scorecards first cut each feature into **bins** (groups), such as
"income up to 28,800", "28,800 to 35,000", and so on. Binning handles outliers, missing values and curved
relationships, and makes the final scorecard readable.

### Weight of Evidence

For each bin we ask: does this bin have more than its fair share of bads?

> WoE = ln( share of all bads that fall in this bin / share of all goods that fall in this bin )

* WoE > 0: riskier than average.
* WoE < 0: safer than average.
* WoE = 0: no evidence either way.

(Many textbooks flip the fraction, goods over bads. Then every sign below flips too. Nothing else changes.)

### A tiny hand calculation

Imagine 1,000 past loans: 200 bad, 800 good, split by home ownership.

| Home | Loans | Bads | Goods | Bad rate | Share of bads | Share of goods | WoE | IV part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OWN | 100 | 8 | 92 | 8.0% | 8 / 200 = 0.040 | 92 / 800 = 0.115 | ln(0.040 / 0.115) = -1.056 | (0.040 - 0.115) x -1.056 = 0.079 |
| MORTGAGE | 400 | 50 | 350 | 12.5% | 0.250 | 0.4375 | -0.560 | 0.105 |
| RENT | 500 | 142 | 358 | 28.4% | 0.710 | 0.4475 | +0.462 | 0.121 |
| **Total** | 1,000 | 200 | 800 | 20.0% | 1 | 1 | | **IV = 0.305** |

Renters hold 71% of the bads but only 45% of the goods, so their WoE is positive (riskier). Owners are the
safest.

### Information Value

IV adds up how strongly the bins differ:

> IV = sum over bins of (share of bads - share of goods) x WoE

Common rules of thumb: below 0.02 not useful; 0.02 to 0.1 weak; 0.1 to 0.3 medium; 0.3 to 0.5 strong;
**above 0.5 suspiciously strong**: a warning sign that the feature may contain leakage (it "knows the answer"),
so you must find out where it comes from. It is not proof: sometimes a feature is simply very predictive. Our toy example
(0.305) would count as strong.

In the real data, loan amount as a share of income had IV 0.8844. We checked it: it is the applicant's own loan
amount over their own income, known before any decision, so it is genuine. Affordability is just very
predictive here. The lender's grade (0.8539) and interest rate (0.6858) were also "too good", and for those the
suspicion is justified (section 10).

### Rules used in this project

* Start with up to 10 equal-sized bins for numbers; each bin must hold at least 5% of training rows.
* Merge neighbouring bins until the default rate moves in **one direction only** (monotonic). "More income,
  lower risk" is defensible; a zig-zag is not.
* Missing values get their own bin. A value never seen in training gets WoE 0 (neutral).
* Categories with fewer than 5% of rows join the category with the closest default rate (OTHER joined RENT).
* All bins are fitted on the **training set only**, then applied unchanged to validation and test.

![WoE by bin](reports/figures/woe_bins.png)

**In the code:** `woe_iv_table`, `fit_numeric`, `fit_categorical` in [credit_risk/woe.py](credit_risk/woe.py).

## 7. Logistic regression on WoE

Each feature is replaced by its bin's WoE, and the logistic regression is fitted on those WoE values. Because
WoE is already "evidence of risk" on the log-odds scale, every coefficient **should be positive**. If one comes
out negative, the model is using that feature backwards to correct for another feature that carries similar
information. That breaks the "riskier bin, fewer points" logic, so the feature is dropped and the model refitted.
The same happens to any feature with p-value above 0.05.

In the main model all seven coefficients were positive and significant. For example, loan amount as a share of
income has coefficient 0.8369 (odds ratio 2.3092). In plain words: moving from the safest bin (5% of income or
less) to the riskiest (more than 32%) multiplies the odds of default by 13.52, all else equal.

We also check **VIF** (variance inflation factor), which measures how much a feature overlaps with the others.
All were below 2.1, so each coefficient can be read on its own.

**In the code:** `select_and_fit`, `coefficient_table`, `vif_table` in
[credit_risk/modelling.py](credit_risk/modelling.py).

## 8. Measuring how good the model is

### ROC curve and AUC

Pick any threshold and flag everyone with a PD above it as risky. The **true positive rate** is the share of
defaulters you caught; the **false positive rate** is the share of good borrowers you wrongly flagged. Slide the
threshold from strict to lenient and plot one against the other: that is the **ROC curve**.

**AUC** (area under that curve) has a friendly meaning: pick one random defaulter and one random good borrower;
AUC is the probability that the model gives the defaulter the higher risk. 0.5 is a coin toss, 1.0 is perfect.
Our test AUC is **0.8125**.

### Gini

Banks often quote **Gini = 2 x AUC - 1**, which rescales AUC so 0 = coin toss and 1 = perfect. Ours is **0.6250**.

### KS statistic

Sort applicants by score. Draw two cumulative lines: the share of all bads at or below each score, and the share
of all goods at or below each score. Because bads score lower, their line climbs earlier. **KS** is the biggest
vertical gap between the two lines. Ours is **0.4730**, at a score of **524**: at that point 47 percentage points
more of the bads than of the goods are at or below that score. As a rough rule of thumb, a KS of 0.4 to 0.5
is often called good for an application scorecard, but what counts as good depends on the product and data.

Note that KS is not the same as "the best cut-off". KS finds the score where the two groups are most
separated; the cut-off a lender uses also depends on what a default costs (section 13).

![KS chart](reports/figures/ks.png)

### Calibration

AUC and KS only check the **ranking**. A model can rank perfectly and still say "PD 50%" for a group that
defaults 10% of the time. **Calibration** checks the PD values themselves: split applicants into ten equal groups
by predicted PD and compare the average prediction with the actual default rate. Ours tracks the diagonal
fairly well but over-predicts in deciles 8 and 9 (e.g. 0.4667 predicted vs 0.3781 actual in decile 9) and
under-predicts in the riskiest decile (0.7477 vs 0.8197). Before using these PDs for pricing or provisions, a
bank would recalibrate.

### Precision, recall and PR-AUC

Two more words you will meet, especially in fraud work. Suppose you decline everyone the model calls risky.
**Recall** is the share of all real defaulters you declined. **Precision** is the share of the people you
declined who really would have defaulted. Moving the threshold trades one against the other. **PR-AUC**
(average precision) summarises that trade-off in one number. Unlike AUC, a no-skill model does not get 0.5: it
gets the default rate (0.2186 on our test set). Our scorecard gets 0.6529. PR-AUC matters most when bads are
rare, as with fraud; with 22% defaults, AUC and KS remain the usual credit measures.

### Checking the checker

A validator re-computes the headline numbers with different code. `python scripts/check_metrics.py` rescores
the data with the saved scorecard, recomputes AUC with scikit-learn, KS with `scipy.stats.ks_2samp` and the
cut-off results with a plain loop, and confirms they match metrics.json.

![Calibration](reports/figures/calibration.png)

**In the code:** `auc`, `gini`, `ks_statistic`, `pr_auc`, `calibration_table`, `gains_table` in
[credit_risk/metrics.py](credit_risk/metrics.py).

## 9. Overfitting

A model **overfits** when it memorises the training data instead of learning patterns that carry over to new
people. The check is simple: compare training performance with test performance. Our AUC is 0.8182 on train,
0.8161 on validation and 0.8125 on test: almost no drop, so no overfitting. Binning and a small number of
features both help here.

We also compute the **Population Stability Index (PSI)**, which compares two score distributions. Train vs test
gave 0.0019 (below 0.1 is stable). In real life PSI is tracked every month to spot when today's applicants no
longer look like the ones the model was built on.

## 10. Leakage

**Leakage** is when a feature contains information you would not have at the moment of the decision, often
because it was created by the outcome or by the decision itself.

This data set has a classic case. `loan_grade` and `loan_int_rate` were set by the lender **after** it assessed
each applicant. If we feed them in:

* the model is partly learning the lender's old decision, including any of its biases and mistakes (circular);
* for a brand-new applicant they do not exist yet, because we are the ones deciding the grade.

So the main model leaves them out. A comparison model that includes them reaches test AUC 0.8736 against 0.8125.
That higher number is not usable. A nice detail: once grade is in, the "previous default" flag flips to a
negative coefficient and is dropped, which suggests the grade was already built partly from it.

**In the code:** `LENDER_FEATURES` in [credit_risk/config.py](credit_risk/config.py) and the comparison model in
[credit_risk/train.py](credit_risk/train.py).

## 11. Fairness and protected attributes

Some characteristics, such as age, sex, ethnicity, religion or marital status, are **protected** in many
jurisdictions: lenders must not discriminate on them, and using them directly in a credit model is usually
unacceptable. This project does not use **age** (its IV was only 0.0107 anyway).

Leaving a column out is not the end of the story. Other features can act as **proxies**. Length of credit history
is strongly tied to age (correlation about 0.88 in this data). Home ownership and loan purpose might also differ
across groups. A bank would test outcomes across protected groups (disparate impact testing). This data has no
such labels, so that test cannot be done here, and the README says so.

## 12. Scorecards and PDO

Customers and loan officers find "score 542" easier to work with than "log-odds -1.9". A **scorecard** turns the
model into points:

* Pick an anchor: **600 points = odds of 50 goods to 1 bad** (PD about 2%).
* Pick **PDO**, "points to double the odds": **20**. So 620 means 100 : 1, 580 means 25 : 1.
* Factor = PDO / ln 2 = 28.8539. Offset = 600 - factor x ln 50 = 487.1229.
* Score = offset + factor x ln(odds of good).

Because the logistic regression is a sum, the score can be split into points per feature per bin. Each
applicant's score is just the points from one row per feature added up. Applicant 1 in the example output:

| Feature | Applicant's bin | Points |
|---|---|---:|
| Loan as share of income | 0.21 to 0.25 | 78 |
| Annual income | 42,000 to 48,996 | 75 |
| Home ownership | RENT + OTHER | 62 |
| Previous default | Y | 50 |
| Loan purpose | MEDICAL | 66 |
| Loan amount | 8,000 to 10,000 | 78 |
| Years employed | Missing | 68 |
| **Score** | | **477** |

Converting 477 back gives a PD of about 0.587; the model's exact PD is 0.5927. The small gap comes from rounding
each bin's points to whole numbers, which every printed scorecard does.

Most test applicants score between 396 and 628, so very few reach the 600 anchor: that only means few applicants
in this data are as safe as 50 : 1.

**In the code:** `scaling` and `points_table` in [credit_risk/scorecard.py](credit_risk/scorecard.py); the full
points table is in [reports/tables/scorecard_points.csv](reports/tables/scorecard_points.csv).

## 13. Choosing a cut-off

A score alone does not decide anything. The lender sets a **cut-off**: approve at or above, decline below.
Raising it approves fewer people and lets fewer defaulters through. The trade-off table in the report shows
this on the test set, e.g. 520 approves 68.81% with a 10.25% bad rate, 560 approves 32.60% with 6.06%.

We picked 537 on the validation set by maximising an illustrative profit: +1 for each good loan approved, -5 for
each default approved. On test it approves 55.57% of applicants with an 8.47% bad rate. A real lender would use
its actual margins, losses and risk appetite.

![Cut-off trade-off](reports/figures/cutoff_tradeoff.png)

**In the code:** `cutoff_table` and `best_cutoff` in [credit_risk/metrics.py](credit_risk/metrics.py).

## 14. Reason codes and why regulators care

When an application is declined, the applicant usually deserves to know why, and in many countries the law
requires it. In the United States, lenders must send **adverse action notices** listing the main reasons. In
Europe, data-protection law gives people rights around decisions made by automated processing.

In Kenya, the **Central Bank of Kenya (CBK)** supervises banks, licenses and regulates digital credit providers,
and oversees the Credit Reference Bureaus (CRBs) that hold borrowers' repayment histories. The **Data Protection
Act, 2019** and the **Office of the Data Protection Commissioner** govern how personal data, including credit
data, is collected and used, and the Act includes provisions on automated decision-making. The exact obligations
depend on the type of lender and change over time, so a real project would confirm them with the compliance
team. The general direction everywhere is the same: **if a model makes a decision about a person, you must be
able to explain it.**

A scorecard makes this easy. For each feature, compare the applicant's points with the best possible points for
that feature. The features where they lost the most points are the **reason codes**:

```text
Score: 477   Probability of default: 0.5927   Decision at cut-off 537: DECLINE
  1. Home ownership status (RENT + OTHER): 62 points, 44 below the best possible 106
  2. Previous default on credit bureau file (Y): 50 points, 32 below the best possible 82
  3. Purpose of the loan (MEDICAL): 66 points, 24 below the best possible 90
```

**In the code:** `reason_codes` in [credit_risk/scorecard.py](credit_risk/scorecard.py); try
`python -m credit_risk.score --example`.

## 15. Talking about this project in an interview

A 60-second version:

> "I built an application scorecard on a public Kaggle loan data set of about 32,000 loans. I cleaned it with a
> logged audit, then deliberately left out the lender's grade and interest rate because they come from the
> lender's own risk assessment, which would be circular, and left out age because it is protected. I binned each
> feature with Weight of Evidence, selected features by Information Value, and fitted a logistic regression where
> every coefficient is positive and significant. On a held-out test set it has an AUC of 0.81, a Gini of 0.62 and
> a KS of 0.47, with almost no gap to training. I converted it to a points scorecard, 600 points at 50 to 1 odds
> and 20 points to double, and every decision comes with the top three reasons. A version including the lender's
> grade scores 0.87, and I can explain why I would not use it."

Then be ready to go deeper on whichever part they pick, and to name the limitations (only approved loans, no
dates, calibration not perfect).

### Ten interview questions with short answers

1. **Why logistic regression and not XGBoost?**
   It is explainable coefficient by coefficient, gives real probabilities, is stable, and regulators know it.
   Here it matched a plain one-hot logistic baseline. Boosting was not tested; it might gain a little
   accuracy but each decision would be much harder to explain.

2. **What is WoE and why use it?**
   ln(share of bads / share of goods) per bin. It puts every feature on the log-odds scale, handles missing
   values and outliers, captures non-linear effects, and makes the points table easy to read.

3. **What does an IV above 0.5 tell you?**
   Possibly leakage, so investigate where the feature comes from. Here the lender's grade and rate are outputs
   of the lender's own decision (circular, and not available for a new applicant), so they were kept out;
   loan-to-income comes from the applicant and was genuine.

4. **What is KS and what did you get?**
   The maximum gap between the cumulative score distributions of bads and goods: 0.4730 at score 524 on test.

5. **AUC vs Gini?**
   Gini = 2 x AUC - 1. Same information, different scale; banks often quote Gini.

6. **How do you know it is not overfitting?**
   Train AUC 0.8182, test 0.8125, PSI 0.0019. Binning and few features keep the model simple.

7. **Why must all WoE coefficients be positive?**
   With WoE defined as bads over goods, higher WoE already means riskier. A negative coefficient means the
   feature is being used backwards to offset a correlated one, so the bin-level explanation breaks.

8. **What is PDO?**
   Points to double the odds. With 20, every 20 extra points doubles the odds of being good.

9. **How do you choose a cut-off?**
   From the trade-off between approval rate and bad rate, priced with real margins and losses and the
   lender's risk appetite, chosen on validation data and confirmed on test.

10. **What would you do next with real bank data?**
    Reject inference, an out-of-time test, bureau and mobile money data, calibration, fairness testing and
    monthly monitoring.

## Glossary

| Term | Meaning |
|---|---|
| AUC | Probability that a random defaulter is ranked riskier than a random good borrower |
| Bad / good | Defaulted / repaid |
| Binning | Cutting a feature into groups |
| Calibration | Whether predicted PDs match actual default rates |
| Cut-off | Minimum score to approve |
| Default | Failure to repay as agreed, e.g. 90 days past due |
| EAD | Exposure at default: amount owed when default happens |
| Gini | 2 x AUC - 1 |
| IV | Information Value: how well a feature separates bads from goods |
| KS | Largest gap between the cumulative score distributions of bads and goods |
| Leakage | Using information not available at decision time |
| LGD | Loss given default: share of the exposure lost |
| Log-odds | ln(PD / (1 - PD)) |
| Monotonic | Moving in one direction only |
| Odds | PD / (1 - PD), or goods per bad when talking about scores |
| Odds ratio | e^coefficient: how much the odds are multiplied by |
| Overfitting | Learning the training data's noise rather than general patterns |
| PD | Probability of default |
| PDO | Points to double the odds |
| PR-AUC | Area under the precision-recall curve; a no-skill model scores the default rate |
| Precision / recall | Of those flagged, the share truly bad / of all the bad, the share flagged |
| Protected attribute | A characteristic the law protects from discrimination, e.g. age |
| PSI | Population Stability Index: how much a distribution has shifted |
| Reason codes | The features that lowered an applicant's score the most |
| Reject inference | Estimating how declined applicants would have behaved |
| Scorecard | A table of points per bin per feature; the score is the sum |
| Sigmoid | 1 / (1 + e^-x): turns log-odds into a probability |
| Stratified split | A split that keeps the same default rate in each part |
| VIF | Variance Inflation Factor: overlap between features |
| WoE | Weight of Evidence: ln(share of bads / share of goods) in a bin |
