#!/usr/bin/env python3
"""Plot classifier-based category results and the paired reference-label sensitivity."""
import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd

STYLE = Path(__file__).resolve().parents[2] / "RQ1/scripts/publication.mplstyle"
BLUE = "#24668e"
ORANGE = "#a04222"


def category_names(series):
    return series.str.replace("_", " ").str.capitalize()


def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}")
    plt.close(fig)


def interval_chart(data, value, lower, upper, title, xlabel, formatter, show_missing=False):
    data = data.sort_values(value, kind="stable", na_position="first")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(8.6, 6), layout="constrained")
    ax.barh(y, data[value].fillna(0), color=BLUE, height=.63)
    for index, (_, row) in enumerate(data.iterrows()):
        estimate = row[value]
        low = row[lower]
        high = row[upper]
        if np.isfinite(estimate) and np.isfinite(low) and np.isfinite(high):
            ax.errorbar(estimate, index,
                        xerr=[[max(0, estimate - low)], [max(0, high - estimate)]],
                        fmt="none", ecolor="#243548", capsize=3)
        elif show_missing:
            text = "CI not estimable" if np.isfinite(estimate) else "No repositories"
            ax.annotate(text, (0, index), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#405167")
    ax.set(yticks=y, yticklabels=category_names(data.category), xlabel=xlabel, title=title)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_xlim(left=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x")
    return fig


def draw_sensitivity(data, output):
    data = data[data.category.ne("ALL")].sort_values("reuse_difference_pp")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(8.6, 6), layout="constrained")
    ax.barh(y - .18, data.reuse_rate_human, .32, color=ORANGE, label="Reference labels")
    ax.barh(y + .18, data.reuse_rate_predicted, .32, color=BLUE, label="Predicted categories")
    ax.set(yticks=y, yticklabels=category_names(data.category), xlabel="Unique contents shared in the sample",
           title="Sensitivity of reuse to category assignment")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right")
    save(fig, output, "label_sensitivity")

    fig, ax = plt.subplots(figsize=(8.6, 6), layout="constrained")
    delta = data.reuse_difference_pp.to_numpy()
    ax.scatter(delta, y, color=BLUE, zorder=3)
    for index, (estimate, low, high) in enumerate(zip(
        delta, data.paired_delta_ci_low_pp, data.paired_delta_ci_high_pp
    )):
        if np.isfinite(low) and np.isfinite(high):
            ax.plot([low, high], [index, index], color=BLUE)
        else:
            ax.annotate("CI not estimable" if np.isfinite(estimate) else "No comparison",
                        (0, index), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color="#677485", ls="--", lw=1)
    ax.set(yticks=y, yticklabels=category_names(data.category),
           xlabel="Prediction-based minus reference-based reuse (percentage points)",
           title="Paired delete-one sensitivity intervals")
    save(fig, output, "label_sensitivity_delta")


def draw_pipeline(total, output):
    fig, ax = plt.subplots(figsize=(9.7, 4), layout="constrained")
    ax.set_axis_off()
    stages = [
        (.14, .5, "GitSkills snapshot"),
        (.39, .73, "Group exact hashes\nby repository"),
        (.73, .73, "Full-dataset reuse\nand concentration"),
        (.39, .27, f"Fixed sample\n{total:,} repositories"),
        (.64, .27, "Classify repository\npurpose"),
        (.89, .27, "Category reuse,\nintervals and projections"),
    ]
    for x, y, label in stages:
        ax.text(x, y, label, transform=ax.transAxes, ha="center", va="center", size=10,
                bbox={"boxstyle": "round,pad=.60", "facecolor": "#ebf3f8", "edgecolor": BLUE})
    arrows = [
        ((.22, .54), (.28, .71)), ((.22, .46), (.30, .29)),
        ((.49, .73), (.62, .73)), ((.46, .27), (.54, .27)), ((.73, .27), (.785, .27)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, xycoords=ax.transAxes,
                    arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.4})
    ax.text(.89, .07, "Reference labels support evaluation\nand sensitivity analysis.",
            transform=ax.transAxes, ha="center", va="center", color="#405167", fontsize=8.5)
    save(fig, output, "pipeline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.results / "predicted_category_rq1.csv")
    data = table[table.category.ne("ALL")]
    total = int(table.loc[table.category.eq("ALL"), "repositories"].item())
    with plt.style.context(STYLE):
        save(interval_chart(data, "sample_share", "share_ci_low", "share_ci_high",
                            f"Predicted category distribution ({total:,} repositories)",
                            "Share of repositories (95% Wilson intervals)", PercentFormatter(1)),
             args.output, "category_distribution")
        save(interval_chart(data, "reuse_rate", "reuse_ci_low", "reuse_ci_high",
                            f"Reuse across the {total:,}-repository sample",
                            "Share of unique hashes reused (95% repository jackknife intervals)",
                            PercentFormatter(1), show_missing=True),
             args.output, "category_reuse")
        for column in data.columns:
            match = re.fullmatch(r"projected_count_(\d+)", column)
            if match:
                n = match[1]
                save(interval_chart(data, column, f"projected_low_{n}", f"projected_high_{n}",
                                    f"Projected classifier assignments ({int(n):,} records)",
                                    "Projected repository count (95% Wilson intervals)",
                                    StrMethodFormatter("{x:,.0f}")),
                     args.output, f"projection_{n}")
        comparison = args.results / "label_sensitivity_comparison.csv"
        if comparison.exists():
            draw_sensitivity(pd.read_csv(comparison), args.output)
        historical = args.results / "historical_scope_rates.csv"
        if historical.exists():
            data = pd.read_csv(historical)
            save(interval_chart(data, "within_category_reuse", "within_ci_low", "within_ci_high",
                                "Historical reference-label reuse within categories",
                                "Shared hashes within the category (95% jackknife intervals)",
                                PercentFormatter(1), show_missing=True),
                 args.output, "historical_within_category_reuse")
            save(interval_chart(data, "mean_repo_full_reference_reuse", "full_ci_low", "full_ci_high",
                                "Historical reference-label reuse against the full dataset",
                                "Mean per-repository share of hashes shared in the full release",
                                PercentFormatter(1), show_missing=True),
                 args.output, "historical_fixed_full_reference")

        size_matched = args.results / "historical_size_matched.csv"
        if size_matched.exists():
            data = pd.read_csv(size_matched).rename(columns={"scope": "category"})
            size = data.subsample_size.iloc[0]
            # Percentiles are empirical ranges. Draw the mean and range separately
            # because a heavy right tail can put the mean beyond the 97.5th percentile.
            data = data.sort_values("mean_fraction_reused")
            y = np.arange(len(data))
            fig, ax = plt.subplots(figsize=(8.6, 4), layout="constrained")
            ax.hlines(y, data.p025, data.p975, color=BLUE, lw=2, label="2.5th to 97.5th percentile")
            ax.scatter(data.mean_fraction_reused, y, color=ORANGE, zorder=3, label="Mean")
            ax.set(yticks=y, yticklabels=category_names(data.category),
                   xlabel="Within-category reuse in reference-label draws",
                   title=f"Historical size-matched sensitivity ({size} repositories per draw)")
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc="lower right")
            save(fig, args.output, "historical_size_matched")

        draw_pipeline(total, args.output)


if __name__ == "__main__":
    main()
