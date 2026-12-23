"""Weight of Evidence (WoE) binning and Information Value (IV).

Sign convention used throughout this project:

    WoE = ln( share of all bads in the bin / share of all goods in the bin )

so a POSITIVE WoE means the bin holds more than its fair share of defaulters
(riskier than average) and a NEGATIVE WoE means safer than average. With this
convention every coefficient in the default model should come out positive.
(Many textbooks use goods/bads instead; then every sign simply flips.)

All binning is learned from the training data only and then applied unchanged
to validation, test and new applicants.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "Missing"
SMOOTHING = 0.5  # added to bad and good counts so an empty cell never gives log(0)


def woe_iv_table(labels: pd.Series, y: pd.Series, order: list[str] | None = None) -> pd.DataFrame:
    """Count goods and bads per bin and compute WoE and the IV contribution of each bin."""
    y = pd.Series(np.asarray(y, dtype=int), index=labels.index)
    g = pd.DataFrame({"bin": labels.astype(str), "y": y}).groupby("bin", sort=False)["y"]
    t = pd.DataFrame({"count": g.size(), "bads": g.sum()})
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    t["goods"] = t["count"] - t["bads"]
    total_bads, total_goods = t["bads"].sum(), t["goods"].sum()
    t["share"] = t["count"] / t["count"].sum()
    t["bad_rate"] = t["bads"] / t["count"]
    t["dist_bad"] = (t["bads"] + SMOOTHING) / total_bads
    t["dist_good"] = (t["goods"] + SMOOTHING) / total_goods
    t["woe"] = np.log(t["dist_bad"] / t["dist_good"])
    t["iv"] = (t["dist_bad"] - t["dist_good"]) * t["woe"]
    return t.reset_index().rename(columns={"index": "bin"})


def information_value(table: pd.DataFrame) -> float:
    return float(table["iv"].sum())


def iv_strength(iv: float) -> str:
    """Rule-of-thumb labels widely used in credit scoring."""
    if iv < 0.02:
        return "not useful"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspiciously strong"


@dataclass
class Binning:
    feature: str
    kind: str  # "numeric" or "categorical"
    edges: list[float] = field(default_factory=list)          # numeric: inner cut points, bins are (a, b]
    groups: dict[str, str] = field(default_factory=dict)      # categorical: category -> bin label
    woe: dict[str, float] = field(default_factory=dict)       # bin label -> WoE
    table: pd.DataFrame | None = None

    # ---- applying the binning -------------------------------------------------
    def labels(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
            names = numeric_labels(self.edges)
            idx = np.searchsorted(np.asarray(self.edges, dtype=float), v, side="left")
            out = np.array([names[i] for i in np.clip(idx, 0, len(names) - 1)], dtype=object)
            out[np.isnan(v)] = MISSING
            return pd.Series(out, index=x.index)
        s = x.astype(object).where(x.notna(), MISSING).astype(str)
        return s.map(lambda c: self.groups.get(c, c))

    def transform(self, x: pd.Series) -> pd.Series:
        """Map values to WoE. A bin never seen in training (e.g. a new category,
        or a missing value when training had none) gets WoE 0: neutral evidence."""
        return self.labels(x).map(lambda b: self.woe.get(b, 0.0)).astype(float)

    @property
    def iv(self) -> float:
        return information_value(self.table) if self.table is not None else float("nan")

    @property
    def bin_order(self) -> list[str]:
        return list(self.woe.keys())

    # ---- saving / loading -------------------------------------------------------
    def to_dict(self) -> dict:
        return {"feature": self.feature, "kind": self.kind, "edges": self.edges,
                "groups": self.groups, "woe": self.woe}

    @classmethod
    def from_dict(cls, d: dict) -> "Binning":
        return cls(feature=d["feature"], kind=d["kind"], edges=list(d["edges"]),
                   groups=dict(d["groups"]), woe=dict(d["woe"]))


def _fmt(v: float) -> str:
    return f"{v:g}"


def numeric_labels(edges: list[float]) -> list[str]:
    if not edges:
        return ["All"]
    names = [f"<= {_fmt(edges[0])}"]
    names += [f"({_fmt(a)}, {_fmt(b)}]" for a, b in zip(edges[:-1], edges[1:])]
    names.append(f"> {_fmt(edges[-1])}")
    return names


def _counts(v: np.ndarray, y: np.ndarray, edges: list[float]) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(np.asarray(edges, dtype=float), v, side="left")
    k = len(edges) + 1
    n = np.bincount(idx, minlength=k).astype(float)
    b = np.bincount(idx, weights=y, minlength=k).astype(float)
    return n, b


def fit_numeric(x: pd.Series, y: pd.Series, max_bins: int, min_share: float, monotonic: bool = True) -> list[float]:
    """Choose cut points for one numeric feature.

    1. Start from up to `max_bins` equal-population (quantile) bins.
    2. Merge any bin with fewer than `min_share` of the rows into the neighbour
       whose default rate is closest.
    3. If `monotonic`, merge neighbours until the default rate only rises (or
       only falls) from bin to bin. Monotonic bins are easier to defend: "more
       income, lower risk" rather than a zig-zag nobody can explain.
    """
    v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    yy = np.asarray(y, dtype=float)
    keep = ~np.isnan(v)
    v, yy = v[keep], yy[keep]
    qs = np.quantile(v, np.linspace(0, 1, max_bins + 1)[1:-1])
    edges = sorted(set(float(q) for q in qs if v.min() <= q < v.max()))
    total = len(v)

    def merge(edges: list[float], left_bin: int) -> list[float]:
        # merging bin i with bin i+1 removes edge i
        return edges[:left_bin] + edges[left_bin + 1:]

    # step 2: minimum size
    while edges:
        n, b = _counts(v, yy, edges)
        small = np.where(n / total < min_share)[0]
        if len(small) == 0:
            break
        i = int(small[np.argmin(n[small])])
        rate = b / np.maximum(n, 1)
        if i == 0:
            edges = merge(edges, 0)
        elif i == len(n) - 1:
            edges = merge(edges, i - 1)
        else:
            left_gap, right_gap = abs(rate[i] - rate[i - 1]), abs(rate[i] - rate[i + 1])
            edges = merge(edges, i - 1 if left_gap <= right_gap else i)

    # step 3: monotonic default rate
    if monotonic and edges:
        direction = np.sign(np.corrcoef(v, yy)[0, 1]) or 1.0
        while edges:
            n, b = _counts(v, yy, edges)
            rate = b / np.maximum(n, 1)
            diffs = np.diff(rate) * direction
            bad = np.where(diffs <= 0)[0]
            if len(bad) == 0:
                break
            # merge the pair whose rates are closest (smallest violation first)
            i = int(bad[np.argmin(np.abs(diffs[bad]))])
            edges = merge(edges, i)
    return edges


def fit_categorical(x: pd.Series, y: pd.Series, min_share: float) -> dict[str, str]:
    """Each category is its own bin, except rare ones (< min_share of rows), which
    join the large category with the closest default rate."""
    s = x.astype(object).where(x.notna(), MISSING).astype(str)
    stats = pd.DataFrame({"c": s, "y": np.asarray(y, dtype=float)}).groupby("c")["y"].agg(["size", "mean"])
    share = stats["size"] / stats["size"].sum()
    big = stats[share >= min_share]
    groups = {}
    for cat, row in stats.iterrows():
        if share[cat] >= min_share or big.empty:
            groups[cat] = cat
        else:
            target = (big["mean"] - row["mean"]).abs().idxmin()
            groups[cat] = target
    # Give merged bins a readable name, e.g. "RENT + OTHER".
    members: dict[str, list[str]] = {}
    for cat, tgt in groups.items():
        members.setdefault(tgt, []).append(cat)
    names = {tgt: " + ".join(sorted(cats, key=lambda c: (c != tgt, c))) for tgt, cats in members.items()}
    return {cat: names[tgt] for cat, tgt in groups.items()}


def fit_binning(x: pd.Series, y: pd.Series, feature: str, categorical: bool,
                max_bins: int = 10, min_share: float = 0.05, monotonic: bool = True) -> Binning:
    if categorical:
        bn = Binning(feature, "categorical", groups=fit_categorical(x, y, min_share))
        labels = bn.labels(x)
        # order categorical bins from safest to riskiest for readability
        order = None
    else:
        bn = Binning(feature, "numeric", edges=fit_numeric(x, y, max_bins, min_share, monotonic))
        labels = bn.labels(x)
        order = numeric_labels(bn.edges) + [MISSING]
    table = woe_iv_table(labels, y, order)
    if categorical:
        table = table.sort_values("woe").reset_index(drop=True)
    bn.table = table
    bn.woe = {str(r.bin): float(r.woe) for r in table.itertuples()}
    return bn


def fit_all(df: pd.DataFrame, y: pd.Series, features: list[str], categorical: list[str],
            max_bins: int = 10, min_share: float = 0.05) -> dict[str, Binning]:
    return {
        f: fit_binning(df[f], y, f, f in categorical, max_bins=max_bins, min_share=min_share)
        for f in features
    }


def transform_all(df: pd.DataFrame, binnings: dict[str, Binning]) -> pd.DataFrame:
    return pd.DataFrame({f: b.transform(df[f]) for f, b in binnings.items()}, index=df.index)
