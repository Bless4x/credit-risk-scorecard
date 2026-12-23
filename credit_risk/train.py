"""End-to-end pipeline: clean -> split -> WoE/IV -> models -> scorecard -> evaluation -> reports.

Run with:  python -m credit_risk.train
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, metrics, modelling, plots, report
from .data import clean, load_raw, missing_value_check, split, split_summary
from .score import Scorecard, example_applicants
from .scorecard import applicant_points, points_table, scaling
from .woe import fit_all, iv_strength, transform_all


def _plain(v):
    """Convert numpy/pandas scalars to plain Python; NaN becomes None (valid JSON)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [_plain(r) for r in df.to_dict(orient="records")]


def _eval(y, pd_, score=None) -> dict:
    a = metrics.auc(y, pd_)
    if score is None:  # KS on the probability itself (higher = riskier)
        ks = metrics.ks_statistic(y, -np.asarray(pd_))
        ks = {"ks": ks["ks"], "at_pd": -ks["at_score"]}
    else:
        ks = metrics.ks_statistic(y, score)
    return {"auc": a, "gini": metrics.gini(a), **ks, "brier": metrics.brier(y, pd_),
            "pr_auc": metrics.pr_auc(y, pd_), "rows": int(len(y)), "default_rate": float(np.mean(y))}


def run() -> dict:
    for p in (config.FIGURES, config.TABLES, config.MODELS):
        p.mkdir(parents=True, exist_ok=True)
    np.random.seed(config.SEED)

    # 1. data -----------------------------------------------------------------
    raw = load_raw()
    df, cleaning_log = clean(raw)
    train, valid, test = split(df)
    parts = {"train": train, "validation": valid, "test": test}
    T = config.TARGET
    ytr, yva, yte = train[T], valid[T], test[T]
    missing_check = missing_value_check(train, ["person_emp_length", "loan_int_rate"])

    # 2. WoE binning and IV for every candidate feature (fitted on TRAIN only) --
    candidates = config.APPLICANT_FEATURES + config.LENDER_FEATURES + config.PROTECTED_FEATURES
    binnings = fit_all(train, ytr, candidates, config.CATEGORICAL, config.MAX_BINS, config.MIN_BIN_SHARE)
    iv_rows = []
    for f in candidates:
        iv = binnings[f].iv
        if f in config.PROTECTED_FEATURES:
            status = "excluded: protected"
        elif f in config.LENDER_FEATURES:
            status = "excluded: lender-set"
        elif iv < config.IV_MIN:
            status = "dropped: IV < 0.02"
        else:
            status = "selected"
        flag = "IV > 0.5: checked for leakage" if iv > config.IV_SUSPICIOUS else ""
        iv_rows.append({"feature": f, "label": config.DESCRIPTIONS[f], "iv": iv, "strength": iv_strength(iv),
                        "bins": len(binnings[f].woe), "status": status, "flag": flag})
    iv_table = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    iv_table.to_csv(config.TABLES / "information_value.csv", index=False)

    woe_tables = []
    for f in candidates:
        t = binnings[f].table.copy()
        t.insert(0, "feature", f)
        woe_tables.append(t)
    pd.concat(woe_tables).to_csv(config.TABLES / "woe_bins.csv", index=False)

    selected = iv_table.loc[iv_table["status"] == "selected", "feature"].tolist()
    Wtr, Wva, Wte = (transform_all(d, binnings) for d in (train, valid, test))

    # 3. Main model: applicant-only WoE logistic regression ---------------------
    main_res, main_feats, main_drops = modelling.select_and_fit(Wtr[selected], ytr, config.P_VALUE_MAX)
    coef_tab = modelling.coefficient_table(main_res)
    coef_tab.to_csv(config.TABLES / "coefficients_main.csv", index=False)
    vif = modelling.vif_table(Wtr[main_feats])

    # 4. Comparison model: + lender-set grade and interest rate ----------------
    lender_ok = [f for f in config.LENDER_FEATURES if binnings[f].iv >= config.IV_MIN]
    cmp_res, cmp_feats, cmp_drops = modelling.select_and_fit(Wtr[selected + lender_ok], ytr, config.P_VALUE_MAX)
    cmp_coef = modelling.coefficient_table(cmp_res)
    cmp_coef.to_csv(config.TABLES / "coefficients_with_lender_features.csv", index=False)

    # 5. Baseline: plain one-hot logistic regression on the applicant features --
    num = [f for f in config.APPLICANT_FEATURES if f not in config.CATEGORICAL]
    cat = [f for f in config.APPLICANT_FEATURES if f in config.CATEGORICAL]
    base = modelling.onehot_baseline(num, cat, config.SEED).fit(train[num + cat], ytr)

    pred = {
        "main": {k: modelling.predict_logit(main_res, W, main_feats) for k, W in zip(parts, (Wtr, Wva, Wte))},
        "with_lender": {k: modelling.predict_logit(cmp_res, W, cmp_feats) for k, W in zip(parts, (Wtr, Wva, Wte))},
        "onehot": {k: base.predict_proba(d[num + cat])[:, 1] for k, d in parts.items()},
    }

    # 6. Scorecard -------------------------------------------------------------
    factor, offset = scaling(config.BASE_SCORE, config.BASE_ODDS, config.PDO)
    coefs = {f: float(main_res.params[f]) for f in main_feats}
    intercept = float(main_res.params["const"])
    pts_table = points_table(binnings, coefs, intercept, factor, offset)
    pts_table.to_csv(config.TABLES / "scorecard_points.csv", index=False)
    scores = {k: applicant_points(d, binnings, pts_table)["score"].to_numpy() for k, d in parts.items()}

    # 7. Evaluation ------------------------------------------------------------
    ys = {"train": ytr, "validation": yva, "test": yte}
    perf = {
        "main_scorecard": {k: {**_eval(ys[k], pred["main"][k], scores[k]),
                               "auc_of_rounded_score": metrics.auc(ys[k], -scores[k]),
                               "ks_of_exact_pd": metrics.ks_statistic(ys[k], -pred["main"][k])["ks"]} for k in parts},
        "with_lender_features": {k: _eval(ys[k], pred["with_lender"][k]) for k in parts},
        "onehot_baseline": {k: _eval(ys[k], pred["onehot"][k]) for k in parts},
    }
    gains = metrics.gains_table(yte, scores["test"])
    gains.to_csv(config.TABLES / "gains_test.csv", index=False)
    calib = metrics.calibration_table(yte, pred["main"]["test"])
    calib.to_csv(config.TABLES / "calibration_test.csv", index=False)
    stability = {"psi_train_vs_validation": metrics.psi(scores["train"], scores["validation"]),
                 "psi_train_vs_test": metrics.psi(scores["train"], scores["test"])}

    # 8. Cut-off: chosen on VALIDATION, reported on TEST ------------------------
    cutoff = metrics.best_cutoff(yva, scores["validation"], config.PROFIT_GOOD, config.LOSS_BAD)
    grid = sorted(set(list(range(520, 681, 10)) + [cutoff]))
    cut_tab = metrics.cutoff_table(yte, scores["test"], grid, config.PROFIT_GOOD, config.LOSS_BAD)
    cut_tab.to_csv(config.TABLES / "cutoff_tradeoff_test.csv", index=False)
    fine = metrics.cutoff_table(yte, scores["test"], np.unique(scores["test"]), config.PROFIT_GOOD, config.LOSS_BAD)
    at_cut = cut_tab.loc[cut_tab["cutoff"] == cutoff].iloc[0]

    # 9. Save the model --------------------------------------------------------
    model = {
        "description": "Applicant-only WoE logistic regression scorecard (no age, no lender grade or rate).",
        "features": main_feats,
        "coefficients": coefs,
        "intercept": intercept,
        "scaling": {"base_score": config.BASE_SCORE, "base_odds": config.BASE_ODDS, "pdo": config.PDO,
                    "factor": factor, "offset": offset},
        "cutoff": cutoff,
        "binnings": {f: binnings[f].to_dict() for f in main_feats},
        "points_table": _records(pts_table),
    }
    config.MODEL_FILE.write_text(json.dumps(model, indent=1), encoding="utf-8")

    # 10. Example applicants with reason codes --------------------------------
    card = Scorecard(model)
    ex = example_applicants(test, card)
    ex_scored = card.score(ex)
    ex_reasons = card.reasons(ex)
    examples = []
    for n, (i, row) in enumerate(ex.iterrows()):
        examples.append({
            "inputs": {f: _plain(row[f]) for f in main_feats},
            "actual_outcome": int(row[T]),
            "score": int(ex_scored.loc[i, "score"]),
            "probability_of_default": float(ex_scored.loc[i, "probability_of_default"]),
            "decision": ex_scored.loc[i, "decision"],
            "reasons": ex_reasons[n],
        })

    # 11. Charts ---------------------------------------------------------------
    F = config.FIGURES
    plots.roc_chart({
        "Applicant-only scorecard": (yte, pred["main"]["test"], perf["main_scorecard"]["test"]["auc"]),
        "With lender grade and rate": (yte, pred["with_lender"]["test"], perf["with_lender_features"]["test"]["auc"]),
        "One-hot baseline": (yte, pred["onehot"]["test"], perf["onehot_baseline"]["test"]["auc"]),
    }, F / "roc.png")
    plots.ks_chart(yte, scores["test"], F / "ks.png")
    plots.score_distribution(yte, scores["test"], cutoff, F / "score_distribution.png")
    plots.calibration_chart(calib, F / "calibration.png")
    plots.iv_chart(iv_table, F / "information_value.png", config.IV_MIN, config.IV_SUSPICIOUS)
    plots.woe_grid({f: binnings[f].table for f in main_feats}, config.DESCRIPTIONS, F / "woe_bins.png")
    plots.cutoff_chart(fine, cutoff, F / "cutoff_tradeoff.png")

    # 12. metrics.json and REPORT.md -----------------------------------------
    results = {
        "data": {"raw_rows": int(len(raw)), "clean_rows": int(len(df)), "cleaning_log": cleaning_log,
                 "splits": split_summary(parts),
                 "missing_value_check_train": missing_check},
        "information_value": _records(iv_table),
        "main_model": {
            "features_considered": selected, "features_final": main_feats, "dropped_during_fit": main_drops,
            "coefficients": _records(coef_tab), "vif": _records(vif),
            "all_coefficients_positive": bool((main_res.params.drop("const") > 0).all()),
            "pseudo_r2": float(main_res.prsquared), "n_train": int(main_res.nobs),
        },
        "comparison_model": {"features_final": cmp_feats, "dropped_during_fit": cmp_drops,
                             "coefficients": _records(cmp_coef)},
        "baseline": {"description": "sklearn LogisticRegression (L2, C=1.0) on one-hot categoricals, "
                     "median-imputed + missing flags, income capped at train 99.5th pct and logged, standardised.",
                     "features": num + cat},
        "performance": perf,
        "stability": stability,
        "scorecard": {"base_score": config.BASE_SCORE, "base_odds": config.BASE_ODDS, "pdo": config.PDO,
                      "factor": factor, "offset": offset,
                      "test_score_min": int(scores["test"].min()), "test_score_max": int(scores["test"].max())},
        "cutoff": {"chosen": cutoff, "chosen_on": "validation set",
                   "rule": f"maximise profit with +{config.PROFIT_GOOD} per repaid loan and -{config.LOSS_BAD} per default (illustrative)",
                   "test": {k: (float(v) if not isinstance(v, str) else v) for k, v in at_cut.items()},
                   "table_test": _records(cut_tab)},
        "gains_test": _records(gains),
        "calibration_test": _records(calib),
        "examples": examples,
    }
    results = _plain(results)
    (config.REPORTS / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    report.write_report(results, binnings, pts_table, config.REPORTS / "REPORT.md")
    return results


def main() -> None:
    r = run()
    p = r["performance"]
    for name in p:
        t = p[name]["test"]
        print(f"{name:<22} test AUC {t['auc']:.4f}  Gini {t['gini']:.4f}  KS {t['ks']:.4f}")
    print(f"cut-off {r['cutoff']['chosen']:g}: approval {r['cutoff']['test']['approval_rate']:.4f}, "
          f"bad rate approved {r['cutoff']['test']['bad_rate_approved']:.4f}")
    print(f"Wrote {config.REPORTS / 'metrics.json'} and {config.REPORTS / 'REPORT.md'}")


if __name__ == "__main__":
    main()
