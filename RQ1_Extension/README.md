# GitSkills RQ1 research handoff (December 5, 2026)

Start with RQ1_Research_Handoff.pdf or the editable Word document. This handoff contains verified full-dataset and category-level results plus the supplementary recalculated outputs. It is intentionally a compact handoff: the 44 GB database and large full-dataset per-content/placement/repository/metadata exports are not duplicated. Use the original RQ1_Complete_Results.zip or regenerate the full exports with the included original script (commands in the report).

## Evidence status
- Original full and raw confirmation summaries agree except for timestamp; all 14 other outputs match by SHA-256 (decompressed payload for gzip).
- Raw SQLite sample/category confirmation: 15 scopes, 195 comparisons, 175 matches and 20 undefined-value conventions, all_match=true.
- Seven supplementary analytical CSVs reproduced byte-for-byte from the confirmed full exports. Four extension tests passed.
- The exact annotation snapshot is included; its SHA-256 is recorded in audit.json. Prior AI-assisted labels are not independently verified human ground truth.
- Confidence intervals are approximate conditional repository-level jackknife intervals. The size-matched percentiles are descriptive subsample ranges, not population CIs.

## Contents
- RQ1_Research_Handoff.pdf/.docx: report ready to share.
- RQ1/results/full/: original summary and compact outputs.
- RQ1/results/full_confirmation/: confirmed summary, concentration, distribution, top reused hashes, location/fork/filename summaries, two figures and full_reproduction_audit.json.
- RQ1/results/sample_category_confirmation/: original-script verification results and logs for the exact sample and 14 categories.
- RQ1/results/sample_category_rq1/: recalculated extension metrics, confidence intervals, size-matched analysis, sensitivity results, repository/placement tables and five plots.
- RQ1/results/validation/validation_summary.json: original content/export validation status.
- RQ1/verification/: unchanged original script, verifier, expected metrics, annotation snapshot.
- RQ1/extensions/: supplementary analysis source, tests and frozen inputs.

The earlier verification README describes the earlier export-only test; the uploaded December 5 raw confirmation now supersedes that pending status. No classifier evaluation or RQ2 results are claimed.
