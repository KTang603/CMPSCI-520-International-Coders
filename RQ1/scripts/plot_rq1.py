#!/usr/bin/env python3
"""Draw reuse and concentration figures from an RQ1 result directory."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from itertools import accumulate


def read_histogram(results):
    with (results / "reuse_distribution.csv").open(newline="") as source:
        return [(int(r["distinct_repositories"]), int(r["unique_contents"]))
                for r in csv.DictReader(source)]


def lorenz_points(hist):
    count = sum(contents for _, contents in hist)
    extras = [contents * (repos - 1) for repos, contents in hist]
    total = sum(extras)
    if not total:
        return None
    return (
        [n / count for n in accumulate((contents for _, contents in hist), initial=0)],
        [n / total for n in accumulate(extras, initial=0)],
    )


def plot_reuse(results, output, title, compare_with=None):
    output.mkdir(parents=True, exist_ok=True)
    hist = read_histogram(results)
    repos, contents = zip(*hist)
    count = sum(contents)
    summary = json.loads((results / "summary.json").read_text())["metrics"]

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{name}.{suffix}")
        plt.close(fig)

    with plt.style.context(Path(__file__).with_name("publication.mplstyle")):
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.scatter(repos, contents, s=18, color="#24668e")
        ax.set(xscale="log", yscale="log", xlabel="Distinct repositories per content hash",
               ylabel="Unique skill contents", title=f"{title} reuse distribution")
        ax.grid(alpha=.55)
        save(fig, "reuse_distribution")

        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        survival = [n / count for n in reversed(list(accumulate(reversed(contents))))]
        ax.step(repos, survival, where="pre", color="#24668e")
        ax.set(xscale="log", yscale="log", xlabel="Distinct repositories per content hash",
               ylabel="Fraction of hashes appearing in at least this many repositories",
               title=f"{title} reuse tail")
        ax.grid(alpha=.55)
        save(fig, "reuse_ccdf")

        points = lorenz_points(hist)
        if points is not None:
            fig, ax = plt.subplots(figsize=(6.3, 5), layout="constrained")
            ax.plot(*points, color="#24668e", lw=2.3,
                    label=f'Observed (Gini {summary["gini_extra_placements"]:.3f})')
            ax.plot([0, 1], [0, 1], color="#677485", ls="--", label="Equal distribution")
            ax.set(xlabel="Cumulative share of contents, least reused first",
                   ylabel="Cumulative share of additional placements", title=f"{title} Lorenz curve")
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc="upper left")
            save(fig, "lorenz_curve")

        with (results / "concentration.csv").open(newline="") as source:
            concentration = list(csv.DictReader(source))
        fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
        share = [float(row["share_extra_placements"]) for row in concentration]
        ax.bar([f'{float(p["top_fraction"]):.1%}' for p in concentration], share, color="#24668e")
        ax.set(xlabel="Top fraction of unique hashes", ylabel="Share of additional placements",
               ylim=(0, 1), title=f"{title} reuse concentration")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        save(fig, "reuse_concentration")

        shared = summary["fraction_reused_across_repositories"]
        fig, ax = plt.subplots(figsize=(7, 2.3), layout="constrained")
        labels = [(1 - shared, 0, "#24668e", "One repository"),
                  (shared, 1 - shared, "#a04222", "Multiple repositories")]
        for width, left, color, label in labels:
            ax.barh([0], [width], left=[left], color=color, height=.45,
                    label=f"{label} ({width:.2%})")
        ax.set(xlim=(0, 1), ylim=(-.48, .48), yticks=[], title=f"{title} skill contents by reach")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncols=2)
        save(fig, "reuse_share")

        if compare_with:
            full = read_histogram(compare_with)
            scopes = [(full, "Full dataset", "#24668e"), (hist, title, "#a04222")]
            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            for distribution, label, color in scopes:
                x, sizes = zip(*distribution)
                total = sum(sizes)
                ax.scatter(x, [size / total for size in sizes], s=15, color=color, label=label)
            ax.set(xscale="log", yscale="log", xlabel="Distinct repositories per hash",
                   ylabel="Fraction of unique hashes", title="Reuse frequencies by reference population")
            ax.legend()
            save(fig, "sample_vs_full_distribution")

            fig, ax = plt.subplots(figsize=(6.3, 5), layout="constrained")
            for distribution, label, color in scopes:
                points = lorenz_points(distribution)
                if points is not None:
                    ax.plot(*points, color=color, lw=2, label=label)
            ax.plot([0, 1], [0, 1], color="#677485", ls="--", label="Equal distribution")
            ax.set(xlabel="Cumulative share of contents, least reused first",
                   ylabel="Cumulative share of additional placements",
                   title="Reuse concentration by reference population")
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc="upper left")
            save(fig, "sample_vs_full_lorenz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Full-dataset")
    parser.add_argument("--compare-with", type=Path, help="Full result directory for a sample/census comparison")
    args = parser.parse_args()
    plot_reuse(args.results, args.output, args.title, args.compare_with)


if __name__ == "__main__":
    main()
