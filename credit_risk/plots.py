"""Charts written to reports/figures/. Static PNGs, light background."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import ks_curve, roc  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, TEXT, TEXT2 = "#b8b8b8", "#191919", "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 110,
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def roc_chart(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path: Path) -> Path:
    """curves: name -> (y, pd, auc)."""
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for (name, (y, p, a)), colour in zip(curves.items(), [BLUE, ORANGE, AQUA]):
        fpr, tpr = roc(y, p)
        ax.plot(fpr, tpr, color=colour, label=f"{name} (AUC {a:.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="Coin toss (AUC 0.5)")
    ax.set_xlabel("False positive rate: share of good borrowers flagged as risky")
    ax.set_ylabel("True positive rate: share of defaulters caught")
    ax.set_title("ROC curve on the test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    return _save(fig, path)


def ks_chart(y, score, path: Path) -> Path:
    c = ks_curve(y, score)
    i = int(c["gap"].to_numpy().argmax())
    s, b, g = c["threshold"].iloc[i], c["cdf_bad"].iloc[i], c["cdf_good"].iloc[i]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.step(c["threshold"], c["cdf_bad"], where="post", color=ORANGE, label="Defaulters (bad)")
    ax.step(c["threshold"], c["cdf_good"], where="post", color=BLUE, label="Repaid (good)")
    ax.vlines(s, g, b, color=TEXT, linewidth=1.2, linestyle=":")
    ax.annotate(f"KS = {b - g:.3f}\nat score {s:g}", xy=(s, (b + g) / 2),
                xytext=(c["threshold"].quantile(0.75), 0.15), va="center", color=TEXT,
                arrowprops={"arrowstyle": "-", "color": TEXT2})
    ax.set_xlabel("Score (higher = safer)")
    ax.set_ylabel("Cumulative share at or below this score")
    ax.set_title("KS chart on the test set")
    ax.set_ylim(0, 1.01)
    ax.legend(loc="upper left")
    return _save(fig, path)


def score_distribution(y, score, cutoff: float, path: Path) -> Path:
    y = np.asarray(y)
    s = np.asarray(score, dtype=float)
    bins = np.arange(np.floor(s.min() / 10) * 10, np.ceil(s.max() / 10) * 10 + 10, 10)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for val, colour, name in [(0, BLUE, "Repaid (good)"), (1, ORANGE, "Defaulted (bad)")]:
        h, e = np.histogram(s[y == val], bins=bins)
        ax.stairs(h / h.sum(), e, color=colour, linewidth=2, label=name)
    ax.axvline(cutoff, color=TEXT, linestyle=":", linewidth=1.2)
    ax.annotate(f"cut-off {cutoff:g}: decline left, approve right", xy=(cutoff, ax.get_ylim()[1] * 0.97),
                xytext=(-4, 0), textcoords="offset points", color=TEXT, ha="right", fontsize=9)
    ax.set_xlabel("Score (10-point bands)")
    ax.set_ylabel("Share of the group in each band")
    ax.set_title("Score distribution by outcome (test set)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    return _save(fig, path)


def calibration_chart(cal: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5.4))
    top = max(cal["predicted_pd"].max(), cal["actual_default_rate"].max()) * 1.08
    ax.plot([0, top], [0, top], color=GREY, linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(cal["predicted_pd"], cal["actual_default_rate"], color=BLUE, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=2, label="Scorecard (one dot per decile)")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Average predicted probability of default")
    ax.set_ylabel("Actual default rate")
    ax.set_title("Calibration on the test set")
    ax.legend(loc="upper left")
    return _save(fig, path)


def iv_chart(iv: pd.DataFrame, path: Path, iv_min: float, iv_susp: float) -> Path:
    """iv: columns feature, iv, status ('used', 'dropped', 'excluded: ...')."""
    d = iv.sort_values("iv")
    colours = [BLUE if s == "selected" else GREY for s in d["status"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(d["label"], d["iv"], color=colours, height=0.6)
    for yi, (v, s) in enumerate(zip(d["iv"], d["status"])):
        ax.text(v + 0.01, yi, f"{v:.3f}  {s}", va="center", color=TEXT if s == "selected" else TEXT2, fontsize=9)
    ax.axvline(iv_min, color=TEXT2, linestyle=":", linewidth=1)
    ax.axvline(iv_susp, color=TEXT2, linestyle=":", linewidth=1)
    ax.text(iv_min, len(d) - 0.4, f" {iv_min} useful", color=TEXT2, fontsize=8)
    ax.text(iv_susp, len(d) - 0.4, f" {iv_susp} too good?", color=TEXT2, fontsize=8)
    ax.set_xlim(0, max(d["iv"].max() * 1.55, iv_susp * 1.3))
    ax.set_xlabel("Information Value (training set)")
    ax.set_title("Information Value by feature")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def woe_grid(tables: dict[str, pd.DataFrame], titles: dict[str, str], path: Path) -> Path:
    n = len(tables)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (f, t) in zip(axes, tables.items()):
        colours = [ORANGE if w > 0 else BLUE for w in t["woe"]]
        ax.bar(range(len(t)), t["woe"], color=colours, width=0.7)
        ax.axhline(0, color=TEXT2, linewidth=0.8)
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels(t["bin"], rotation=30, ha="right", fontsize=8)
        ax.set_title(titles.get(f, f), fontsize=10)
        ax.set_ylabel("WoE", fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.18)
        for xi, (w, br) in enumerate(zip(t["woe"], t["bad_rate"])):
            ax.text(xi, w, f"{br:.0%}", ha="center", va="bottom" if w > 0 else "top", fontsize=7, color=TEXT2)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Weight of Evidence by bin (training set). Orange = riskier than average, "
                 "blue = safer. Labels show the bin's default rate.", fontsize=10, color=TEXT, x=0.01, ha="left")
    return _save(fig, path)


def cutoff_chart(table: pd.DataFrame, chosen: float, path: Path, min_approved: int = 100) -> Path:
    """Very strict cut-offs approve only a handful of people, so their bad rate is noise: hide them."""
    table = table[table["approved"] >= min_approved]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(table["approval_rate"], table["bad_rate_approved"], color=BLUE)
    row = table.iloc[(table["cutoff"] - chosen).abs().argmin()]
    ax.plot(row["approval_rate"], row["bad_rate_approved"], "o", color=ORANGE, markersize=9,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"cut-off {chosen:g}: approve {row['approval_rate']:.1%},\nbad rate {row['bad_rate_approved']:.1%}",
                xy=(row["approval_rate"], row["bad_rate_approved"]), xytext=(-150, 25),
                textcoords="offset points", color=TEXT, arrowprops={"arrowstyle": "-", "color": TEXT2})
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Approval rate (share of applicants approved)")
    ax.set_ylabel("Default rate among approved loans")
    ax.set_title("The approval trade-off (test set)")
    ax.text(0.99, 0.02, f"cut-offs approving fewer than {min_approved} applicants not shown", transform=ax.transAxes,
            ha="right", color=TEXT2, fontsize=8)
    return _save(fig, path)
