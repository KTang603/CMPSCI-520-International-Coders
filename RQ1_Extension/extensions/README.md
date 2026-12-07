# RQ1 — Sample and category extension

This analysis uses the 1,100-repository annotation snapshot supplied by the team and the original full RQ1 GitSkills exports. No new annotation labels are created here. The analysis measures exact byte-identical artifacts using Git blob hashes; it is not an analysis of arbitrary source-code clones or propagation direction.

## Reproduce

From the project root, merge the `RQ1/` contents of this ZIP into the existing repository. The package includes the annotation snapshot, reference summary, Python source, tests and generated results. The two large original RQ1 input exports are intentionally not duplicated. Adjust their paths if your full run is elsewhere.

```bash
python3 -m pip install matplotlib scipy
python3 -m unittest discover -s RQ1/extensions -p 'test_*.py' -v
python3 RQ1/extensions/analyze_sample_rq1.py \
  --annotations RQ1/extensions/inputs/human_annotation_master.csv \
  --placements RQ1/results/full/content_repository_placements.csv.gz \
  --repository-reuse RQ1/results/full/repository_reuse.csv \
  --full-summary RQ1/extensions/inputs/full_summary_reference.json \
  --output RQ1/results/sample_category_rq1
```

The input placement file must have columns `file_sha,repo_full_name,files_in_repository` and be sorted by hash then repository, with one row per pair. The original export meets these requirements. The code checks full-dataset summary metrics and each sampled repository's artifact/hash totals against the repository export. Uses seed 42 for size-matched sampling. To rerun with revised labels, change the annotations input and choose a separate output directory.

## Output files

- `rq1_metrics.csv`: full dataset, sample, all categories, and annotation sensitivity analyses.
- `confidence_intervals.csv`: approximate repository delete-one jackknife intervals; blank values indicate undefined or degenerate estimates, not zero uncertainty.
- `reuse_distribution.csv`: distinct-hash counts by repository frequency in each sample/category scope.
- `content_reuse_by_scope.csv`: exact per-hash counts for each scope, with full-dataset hash frequencies.
- `sample_placements.csv`: all sampled hash/repository pairs with counts, categories and global hash frequency.
- `repository_metrics.csv`: repository-level metrics for all sampled repositories.
- `category_size_matched.csv`: mean within-category reuse and empirical 2.5th/97.5th percentiles over 500 random 50-repository subsets; only categories with at least 50 repositories qualify. These are descriptive subsample ranges, not confidence intervals for category populations.
- `audit.json`: input verification, label counts, SHA-256 of annotation snapshot, exclusion list and run parameters.
- Five PNG charts: full vs sample frequency and Lorenz curves, within-category reuse, fixed full-reference reuse, and size-matched comparison.

## Main results

All 1,100 distinct names matched exactly. The sample contains 10,575 artifacts, 9,505 distinct hashes, 9,647 distinct hash/repository pairs, and 113 hashes appearing in at least two sample repositories (1.19%). The original full-dataset figure is 16.30%. The sample Gini on extra placements is 0.9902 and its top 1% of hashes contribute 88.03% of extra placements. Both measures are sensitive to scope and the small number (142) of sample extra placements.

The main category measure counts hashes shared by two or more repositories **within the given category**. Four categories exhibit such reuse: agent skill collection (59/2,861), application (2/2,198), developer tool (4/1,252), infrastructure/configuration (3/551). Other categories have zero observed within-category sharing; this is not evidence of zero population reuse. There are 55 hashes shared across categories within the sample. Category totals of distinct hashes must not be summed to estimate the sample-wide distinct hash count, since hashes can appear in multiple categories.

The additional fixed-reference measure is the mean, across repositories, of the fraction of each repository's distinct hashes that occur in at least two repositories anywhere in the original full GitSkills snapshot. This measures shared content with equal weight per repository, not a proven act of copying or copying direction. It is 15.38% in the sample (approximate 95% interval 13.55–17.21%) and 26.97% in the full dataset. These are comparable definitions, unlike directly comparing collision rates calculated over different sample sizes. Category comparisons can still be influenced by repository characteristics and selection.

## Interpretation and limitations

- Exact hash matches identify byte-identical artifacts, not copying provenance, reuse direction, semantic similarity, or all code in a repository.
- The annotation snapshot is provided by the team. Labels have not been independently human-verified in this analysis; prior AI assistance must be disclosed when reporting annotation provenance. The primary analysis retains all labels; sensitivity analysis drops 7 low-confidence/insufficient-evidence records, leaving 1,093 repositories (113 shared hashes, 1.1905% within-sample reuse).
- The sample was drawn from an eligible subset with metadata available, not necessarily all 282,200 repository records. Its representativeness and sampling design are not independently established here. No design-based population inference is claimed.
- Repository delete-one jackknife intervals account for repository-level clustering rather than treating artifacts as independent. They are approximate, especially for sparse collision events, bounded ratios and small groups. Degenerate intervals are omitted, not reported as 0–0%. They do not account for selection bias, label errors, fork dependence, or unseen hashes.
- Gini and top-share metrics are undefined in categories with no extra placements. The full dataset is a census of the released snapshot, so no sampling interval is assigned to it.
- Category sizes range from 5 to 277. A 50-repository size-matched comparison is included for six categories; rare categories are reported descriptively. No causal or statistically significant between-category differences are claimed.

## Verification

All original baseline metrics were reproduced from 3,127,142 grouped placements representing 3,797,117 artifact occurrences. All 1,100 repository totals matched the original repository export. Four synthetic unit tests cover exact counts, global versus within-group reuse, zero-reuse behavior and deterministic subsampling.
