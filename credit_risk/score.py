"""Score applicants with the saved scorecard and explain each decision.

Examples:
    python -m credit_risk.score --example
    python -m credit_risk.score --input examples/applicants.json
    python -m credit_risk.score --example --cutoff 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .scorecard import applicant_points, reason_codes
from .woe import Binning


class Scorecard:
    def __init__(self, model: dict):
        self.model = model
        self.features: list[str] = model["features"]
        self.binnings = {f: Binning.from_dict(model["binnings"][f]) for f in self.features}
        self.coefs: dict[str, float] = model["coefficients"]
        self.intercept: float = model["intercept"]
        self.table = pd.DataFrame(model["points_table"])
        self.cutoff: float = model["cutoff"]

    @classmethod
    def load(cls, path: Path | str = config.MODEL_FILE) -> "Scorecard":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def probability_of_default(self, df: pd.DataFrame) -> np.ndarray:
        z = self.intercept + sum(self.coefs[f] * self.binnings[f].transform(df[f]).to_numpy() for f in self.features)
        return 1.0 / (1.0 + np.exp(-z))

    def score(self, df: pd.DataFrame, cutoff: float | None = None) -> pd.DataFrame:
        cutoff = self.cutoff if cutoff is None else cutoff
        pts = applicant_points(df, self.binnings, self.table)
        out = pts.copy()
        out["probability_of_default"] = self.probability_of_default(df)
        out["decision"] = np.where(out["score"] >= cutoff, "APPROVE", "DECLINE")
        return out

    def reasons(self, df: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        pts = applicant_points(df, self.binnings, self.table)
        labels = {f: self.binnings[f].labels(df[f]) for f in self.features}
        result = []
        for i in df.index:
            row_labels = {f: labels[f].loc[i] for f in self.features}
            result.append(reason_codes(pts.loc[i], self.table, row_labels, config.DESCRIPTIONS, top=top))
        return result


def example_applicants(test: pd.DataFrame, card: Scorecard) -> pd.DataFrame:
    """Three real test-set applicants: low, middle and high score (10th, 50th, 90th percentile)."""
    scores = card.score(test)["score"].sort_values(kind="stable")
    picks = [scores.index[int(q * (len(scores) - 1))] for q in (0.10, 0.50, 0.90)]
    return test.loc[picks]


def _load_examples() -> tuple[pd.DataFrame, str]:
    try:
        from .data import clean, load_raw, split
        _, _, test = split(clean(load_raw())[0])
        return test, "test set"
    except FileNotFoundError:
        path = config.ROOT / "examples" / "applicants.json"
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))), f"{path.name} (made-up applicants)"


def format_applicant(row: pd.Series, scored: pd.Series, reasons: list[dict], card: Scorecard, cutoff: float) -> str:
    lines = []
    for f in card.features:
        value = "not given" if pd.isna(row[f]) else row[f]
        lines.append(f"    {config.DESCRIPTIONS.get(f, f):<42} {value}")
    if config.TARGET in row.index:
        outcome = "defaulted" if int(row[config.TARGET]) == 1 else "repaid"
        lines.append(f"    {'Actual outcome (known only in hindsight)':<42} {outcome}")
    lines.append(f"  Score: {int(scored['score'])}   Probability of default: {scored['probability_of_default']:.4f}   "
                 f"Decision at cut-off {cutoff:g}: {scored['decision']}")
    if reasons:
        lines.append("  Main reasons the score is lower (adverse action reasons):")
        for k, r in enumerate(reasons, 1):
            lines.append(f"    {k}. {r['description']} ({r['applicant_bin']}): {r['points']} points, "
                         f"{r['points_lost']} below the best possible {r['max_points']}")
    else:
        lines.append("  No reasons: the applicant is in the best bin for every feature.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score loan applicants with the credit scorecard.")
    ap.add_argument("--example", action="store_true", help="score 3 applicants from the test set")
    ap.add_argument("--input", type=Path, help="JSON list or CSV of applicants to score")
    ap.add_argument("--cutoff", type=float, help="approve if score >= cutoff (default: the saved cut-off)")
    ap.add_argument("--model", type=Path, default=config.MODEL_FILE)
    args = ap.parse_args(argv)

    card = Scorecard.load(args.model)
    cutoff = card.cutoff if args.cutoff is None else args.cutoff
    if args.input:
        df = pd.read_csv(args.input) if args.input.suffix == ".csv" else pd.DataFrame(json.loads(args.input.read_text(encoding="utf-8")))
        source = str(args.input)
    elif args.example:
        pool, source = _load_examples()
        df = example_applicants(pool, card) if len(pool) > 3 else pool
    else:
        ap.error("use --example or --input FILE")

    scored = card.score(df, cutoff)
    reasons = card.reasons(df)
    print(f"Scorecard: {card.model['scaling']['base_score']} points = odds {card.model['scaling']['base_odds']}:1, "
          f"{card.model['scaling']['pdo']} points to double the odds. Applicants from: {source}\n")
    for n, (i, row) in enumerate(df.iterrows(), 1):
        print(f"Applicant {n}")
        print(format_applicant(row, scored.loc[i], reasons[n - 1], card, cutoff))
        print()


if __name__ == "__main__":
    main()
