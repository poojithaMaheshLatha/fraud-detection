"""Every figure in the report, in one quiet, consistent style."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
BLUE, ORANGE, GREEN, RED = SERIES[0], SERIES[1], "#008a17", "#ec4647"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
        "lines.linewidth": 2,
    })


def save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def fraud_over_time(df: pd.DataFrame, time_col: str, target: str, path: Path, splits=None) -> str:
    style()
    week = (df[time_col] // (7 * 86400)).astype(int)
    g = df.groupby(week)[target].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(g.index, 100 * g["mean"], color=BLUE, marker="o", markersize=4)
    ax.set_ylabel("Fraud rate (%)")
    ax.set_xlabel("Week")
    for name, t in (splits or {}).items():
        ax.axvline(t / (7 * 86400), color=INK_2, linewidth=1, linestyle="--")
        ax.text(t / (7 * 86400), ax.get_ylim()[1], f" {name}", va="top", color=INK_2, fontsize=9)
    ax.set_title("Fraud rate by week, with the time-based split")
    return save(fig, path)


def missingness(df: pd.DataFrame, path: Path, top: int = 25) -> str:
    style()
    miss = df.isna().mean().sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(miss) + 1.2))
    ax.barh(miss.index, 100 * miss.to_numpy(), color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share missing (%)")
    ax.set_title(f"Most-missing columns (top {len(miss)})")
    return save(fig, path)


def model_comparison(table: pd.DataFrame, path: Path) -> str:
    style()
    t = table.sort_values("valid_pr_auc")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(t) + 1.4))
    ax.barh(y - 0.19, t["valid_pr_auc"], height=0.36, color=BLUE, label="Validation")
    ax.barh(y + 0.19, t["test_pr_auc"], height=0.36, color=ORANGE, label="Test (most recent)")
    ax.set_yticks(y, t["model"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("PR-AUC (higher is better)")
    ax.legend(loc="lower right")
    ax.set_title("Model comparison")
    return save(fig, path)


def pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], base_rate: float, path: Path) -> str:
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for (name, (rec, prec)), c in zip(curves.items(), SERIES, strict=False):
        ax.plot(rec, prec, color=c, label=name)
    ax.axhline(base_rate, color=INK_2, linestyle="--", linewidth=1)
    ax.text(0.99, base_rate, f"fraud rate {base_rate:.1%}", ha="right", va="bottom", color=INK_2, fontsize=9)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    ax.set_title("Precision-recall on the test period")
    return save(fig, path)


def calibration(rel_raw: pd.DataFrame, rel_cal: pd.DataFrame, method: str, path: Path) -> str:
    style()
    fig, ax = plt.subplots(figsize=(5.2, 5))
    lim = max(rel_raw["pred"].max(), rel_raw["obs"].max(), rel_cal["pred"].max(), rel_cal["obs"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=INK_2, linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(rel_raw["pred"], rel_raw["obs"], marker="o", color=ORANGE, label="Raw model scores")
    ax.plot(rel_cal["pred"], rel_cal["obs"], marker="o", color=BLUE, label=f"Calibrated ({method})")
    ax.set_xlabel("Predicted fraud probability")
    ax.set_ylabel("Observed fraud rate")
    ax.legend(loc="upper left")
    ax.set_title("Calibration on the test period")
    return save(fig, path)


def cost_curve(curve: pd.DataFrame, chosen: float, baseline: float, path: Path) -> str:
    style()
    c = curve[curve["threshold"] > 0].sort_values("threshold")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(c["threshold"], c["cost"] / 1000, color=BLUE)
    ax.axhline(baseline / 1000, color=INK_2, linestyle="--", linewidth=1)
    ax.text(c["threshold"].min(), baseline / 1000, " no model", va="bottom", color=INK_2, fontsize=9)
    best = c.loc[(c["threshold"] - chosen).abs().idxmin()]
    ax.scatter([best["threshold"]], [best["cost"] / 1000], s=60, color=ORANGE, zorder=3)
    ax.annotate(f"cost-optimal threshold {chosen:.3f}", (best["threshold"], best["cost"] / 1000),
                xytext=(12, 12), textcoords="offset points", color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Threshold on calibrated fraud probability (log scale)")
    ax.set_ylabel("Total cost ($ thousands)")
    ax.set_title("Total business cost vs. threshold (validation)")
    return save(fig, path)


def policy_costs(table: pd.DataFrame, path: Path) -> str:
    style()
    t = table.iloc[::-1]
    colors = [GREEN if i == t["total_cost"].idxmin() else BLUE for i in t.index]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(t) + 1.3))
    ax.barh(t["policy"], t["total_cost"] / 1000, color=colors, height=0.6)
    for yv, v in enumerate(t["total_cost"] / 1000):
        ax.text(v, yv, f" ${v:,.1f}k", va="center", fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Total cost on the test period ($ thousands): lost fraud + chargebacks + reviews")
    ax.set_title("What each decision policy would have cost")
    return save(fig, path)


def importance(imp: pd.Series, method: str, path: Path, top: int = 20) -> str:
    style()
    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(s) + 1.2))
    ax.barh(s.index, s.to_numpy(), color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP value|" if method == "mean_abs_shap" else "Drop in PR-AUC when shuffled")
    ax.set_title(f"Top {len(s)} features")
    return save(fig, path)


def segments(seg: pd.DataFrame, path: Path, which=("Product", "Amount", "Card history", "Device")) -> str:
    style()
    parts = [seg[seg["segment"] == w] for w in which if (seg["segment"] == w).any()]
    if not parts:
        return ""
    t = pd.concat(parts)
    t["label"] = t["segment"] + ": " + t["value"]
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.2))
    ax.barh(t["label"], t["recall"], color=[SERIES[list(which).index(s) % 6] for s in t["segment"]], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall: share of fraud caught by the deployed policy")
    ax.set_title("Where the model catches fraud, and where it misses")
    return save(fig, path)


def drift(slices: pd.DataFrame, path: Path) -> str:
    style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    x = np.arange(len(slices))
    a1.plot(x, slices["pr_auc"], marker="o", color=BLUE)
    a1.set_xticks(x, slices["slice"], rotation=20)
    a1.set_ylabel("PR-AUC")
    a1.set_title("Performance by time slice")
    a2.bar(x, slices["score_psi"], color=ORANGE, width=0.6)
    a2.axhline(0.1, color=INK_2, linestyle="--", linewidth=1)
    a2.axhline(0.25, color=RED, linestyle="--", linewidth=1)
    a2.set_xticks(x, slices["slice"], rotation=20)
    a2.set_ylabel("PSI of model scores vs. training")
    a2.set_title("Score drift (0.1 watch, 0.25 act)")
    return save(fig, path)
