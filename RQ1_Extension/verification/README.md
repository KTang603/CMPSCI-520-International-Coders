# RQ1 confirmation using the original implementation

The included `original_full_rq1.py` is byte-identical to the original saved `full_rq1.py`. The runner constructs temporary SQLite subsets and calls that original script without changing its calculations. It checks the exact 1,100 names, validates one metadata record per repo and nonempty hashes, and compares all core metrics for the sample and the 14 categories against `expected_metrics.csv`. The source database is attached read-only and is not changed. The provided annotation snapshot is the same as the preceding extension run; labels are not independently human-verified by this check.

From the repository root, with the original raw database available:

```bash
python3 RQ1/verification/confirm_rq1.py \
  --db data/raw/agent_skills_release.db \
  --output RQ1/results/sample_category_confirmation \
  --no-figures
```

Optional: pass `--rq1-script RQ1/scripts/full_rq1.py` to use the checked-out version, provided it has the same interface. Omit `--no-figures` to draw figures if matplotlib is installed. `--sample-only` runs only the overall sample. The output directory must not exist, to avoid overwrites. If labels change, use `--annotations` and `--expected` for the matching revised annotation and extension metrics.

Read `verification.json` and `comparison.csv`. `all_match: true` means all numeric metrics match, allowing only the explicitly flagged undefined-metric convention (the original uses 0, the extension leaves Gini of extra placements and top-1% extra share undefined when the extra-placement total is zero). The runner exits nonzero on substantive mismatches. The original script's raw logs contain ancillary table counts and representative flags that do not apply to the projected subsets: `artifact_siblings` and `mining_runs` are empty compatibility tables and not used in reuse calculations. `dedup_primary` in raw mode is from the full snapshot, not recomputed. The cleaned summaries omit these ancillary audit fields; no path/location or sibling metrics are claimed here.

## Completed here

`export_confirmation/` contains the completed check using the original grouped placements export and repository metadata, not the 44 GB source DB. Multiplicities are reconstructed as artifact rows with path-related fields left NULL. 175 numeric metrics match; 20 are undefined-value conventions across categories with no reuse. The raw-subset function was tested on a small SQLite fixture for exact filtering and source preservation. The raw full-dataset extraction itself still needs to run on the machine with the original database. Confidence intervals and full-reference reuse are extension-only metrics and are not verified by the original script.
