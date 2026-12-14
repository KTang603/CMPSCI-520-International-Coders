#!/usr/bin/env python3
"""Plot classifier evaluation outcomes, category metrics, and confusion matrix."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

STYLE = Path(__file__).resolve().parents[2] / "RQ1/scripts/publication.mplstyle"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.results / "evaluation.json").read_text())
    matrix = pd.read_csv(args.results / "confusion_matrix.csv", index_col=0)
    scores = pd.read_csv(args.results / "per_category_metrics.csv").sort_values("human_support")

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(args.output / f"{name}.{suffix}")
        plt.close(fig)

    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(9.2, 7.6), layout="constrained")
        display = ax.imshow(matrix.to_numpy(), cmap="Blues")
        mid = matrix.to_numpy().max() * .55
        for (i, j), count in np.ndenumerate(matrix.to_numpy()):
            if count:
                ax.text(j, i, str(count), ha="center", va="center",
                        fontsize=8, color="white" if count > mid else "#263248")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns.str.replace("_", " "),
                      rotation=48, ha="right", fontsize=8)
        ax.set_yticks(range(len(matrix.index)), matrix.index.str.replace("_", " "), fontsize=8)
        ax.set(xlabel="Predicted category", ylabel="Reference category",
               title=f'Confusion matrix ({summary["human_adjudicable_repositories"]:,} reference records)')
        fig.colorbar(display, ax=ax, shrink=.72, label="Repositories")
        save(fig, "confusion_matrix")

        fig, ax = plt.subplots(figsize=(7.6, 3), layout="constrained")
        metrics = ["selective_accuracy", "evaluation_coverage", "end_to_end_exact_match_yield"]
        values = [summary[key] for key in metrics]
        labels = ["Selective accuracy", "Coverage", "End-to-end exact-match yield"]
        ax.barh(labels[::-1], values[::-1], color="#24668e", height=.58)
        for y, value in enumerate(values[::-1]):
            ax.annotate(f"{value:.2%}", (value, y), xytext=(5, 0),
                        textcoords="offset points", va="center")
        ax.set(xlim=(0, 1.05), title=summary["scope"])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        save(fig, "classifier_performance")

        fig, ax = plt.subplots(figsize=(7.6, 2.5), layout="constrained")
        groups = [("correct_usable_predictions", "Correct", "#24668e"), ("incorrect_usable_predictions", "Incorrect", "#a04222"),
                  ("classifier_abstentions_on_adjudicable_repositories", "Abstained", "#677485")]
        total = summary["human_adjudicable_repositories"]
        left = 0
        for key, label, color in groups:
            count = summary[key]
            width = count / total
            ax.barh([0], [width], left=left, color=color, height=.45,
                    label=f"{label} {count:,} ({width:.2%})")
            left += width
        ax.set(xlim=(0, 1), ylim=(-.48, .48), yticks=[], title=f"Classifier outcomes ({total:,} reference records)")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncols=3, fontsize=8)
        save(fig, "classifier_outcomes")

        fig, ax = plt.subplots(figsize=(8.2, 6), layout="constrained")
        y = np.arange(len(scores))
        for name, color, marker in (("precision", "#24668e", "o"), ("recall", "#a04222", "^"),
                                    ("f1", "#5a4684", "s")):
            ax.scatter(scores[name], y, label=name.upper() if name == "f1" else name.capitalize(),
                       color=color, marker=marker)
        ax.set(yticks=y, yticklabels=scores.category.str.replace("_", " "), xlim=(-.02, 1.02),
               title="Classifier performance on usable predictions", xlabel="Score")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x")
        ax.legend(loc="upper right")
        save(fig, "category_classification_metrics")

        fig, ax = plt.subplots(figsize=(9.2, 2.7), layout="constrained")
        ax.set_axis_off()
        n = summary["repositories_in_sample"]
        usable = summary["usable_classifier_predictions_on_adjudicable_repositories"]
        excluded = summary["human_unknown_excluded"]
        stages = [
            (.13, f"Snapshot metadata\n{n:,} repositories"),
            (.38, "Repository purpose\nV3 classifier"),
            (.63, "Primary category\nor abstention"),
            (.87, f"Reference comparison\n{usable:,} usable predictions"),
        ]
        for x, label in stages:
            ax.text(x, .58, label, transform=ax.transAxes, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=.55", "facecolor": "#ebf3f8", "edgecolor": "#24668e"})
        for start, end in ((.23, .28), (.47, .53), (.71, .76)):
            ax.annotate("", xy=(end, .58), xytext=(start, .58), xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "->", "color": "#24668e", "lw": 1.4})
        if excluded:
            ax.text(.87, .25, f"{excluded:,} reference abstention excluded",
                    transform=ax.transAxes, ha="center", color="#405167", fontsize=8.5)
        save(fig, "classifier_pipeline")


if __name__ == "__main__":
    main()
