# RQ1 confirmation using the original implementation

The included `original_full_rq1.py` is byte-identical to the original saved `full_rq1.py`. The runner constructs temporary SQLite subsets and calls that original script without changing its calculations. It checks the exact 1,100 names, validates one metadata record per repo and nonempty hashes, and compares all core metrics for the sample and the 14 categories against `expected_metrics.csv`. The source database is attached read-only and is not changed. The provided annotation snapshot is the same as the preceding extension run; labels are not independently human-verified by this check.

From the repository root, with the original raw database available:

```bash
python RQ1_Extension/verification/confirm_rq1.py \
  --db data/raw/agent_skills_release.db \
  --output .work/raw/historical-confirmation \
  --no-figures
```

Optional: pass `--rq1-script RQ1/scripts/full_rq1.py` to use the checked-out version, provided it has the same interface. Omit `--no-figures` to draw figures if matplotlib is installed. `--sample-only` runs only the overall sample. The output directory must not exist, to avoid overwrites. If labels change, use `--annotations` and `--expected` for the matching revised annotation and extension metrics.

Read `verification.json` and `comparison.csv`. `all_match: true` means all numeric metrics match, allowing only the explicitly flagged undefined-metric convention (the original uses 0, the extension leaves Gini of extra placements and top-1% extra share undefined when the extra-placement total is zero). The runner exits nonzero on substantive mismatches. The original script's raw logs contain ancillary table counts and representative flags that do not apply to the projected subsets: `artifact_siblings` and `mining_runs` are empty compatibility tables and not used in reuse calculations. `dedup_primary` in raw mode is from the full snapshot, not recomputed. The cleaned summaries omit these ancillary audit fields; no path/location or sibling metrics are claimed here.

## Completed here

The exports and the raw SQLite subsets each matched 175 numeric metrics and 20 undefined-value conventions. The export check reconstructs artifact rows from grouped placement multiplicities and leaves path fields NULL. The original RQ1 script verifies the concentration metrics. The extension code separately computes confidence intervals and full-reference reuse. [Raw comparison](../results/sample_category_confirmation/comparison.csv) · [Export verification](../results/sensitivity/historical_export_verification.json)
