# Human annotation protocol

## Why the labels matter

Classifier-generated categories are **not** ground truth. Without independent human verification there is no defensible measurement of precision, recall, F1, or real-world classification accuracy.

## Sampling and avoiding leakage

Run `classify_v2.py sample` to draw a **uniform, repository-ID-deduplicated random sample**. This is the proposed independent population evaluation sample if reviewers label it and keep it outside subsequent training/tuning. For training, choose a **separate** representative sample and supplement rare categories with explicitly stratified examples. If you use the entire random sample for train/validation/test, its held-out test subset is valid as a model test but smaller and with higher sampling uncertainty. Do not reuse that held-out test subset during active learning or tuning.

`active-sample` instead selects difficult examples for improving the model: it is **not** population-representative and must **not** be the sole basis for overall coverage/accuracy estimates.

## Instructions for two reviewers

1. Open the `github_url`. Consider README, repo description, tags, structure, and contents if publicly accessible. If repo is gone or insufficient data, record `unknown`.
2. Each reviewer independently chooses a label from `TAXONOMY.md`. Reviewer 1 uses `reviewer_1_label`; reviewer 2 uses `reviewer_2_label`. Do **not** view model predictions or the other reviewer's label while deciding.
3. Note direct, checkable evidence and ambiguities in `reviewer_notes`; set `evidence_sufficient` to `true` or `false`; set `ambiguity_flag` to `true` or `false`.
4. Resolve disagreements by examining source evidence together. Record the agreed **`adjudicated_label`**; never simply paste an LLM prediction.
5. Keep original independent labels so inter-annotator agreement can be measured. A blank `adjudicated_label` means **not labeled**. `unknown` means intentionally adjudicated as insufficient information.
6. Use `classify_v2.py annotations --input <sheet>` to report reviewer agreement, category counts, and disagreements.

## Suggested label volume

Start with ~1,000 random repositories, then evaluate class counts. If rare classes have too few independently labeled distinct owners/content groups, expand manual annotation with a documented stratified sample. The training command refuses to manufacture train/validation/test splits where this would leak or omit categories. An untrained/skipped category is not evidence of 0% occurrence.

## Evaluation limitations

Precision must be reported **together with automatic coverage** and abstention. Evaluate on a fixed held-out set, preserving `unknown` as unknown rather than forced classification. Classifier-score confidence and Ollama-reported confidence are not guarantees of correctness. Distinguish conditional accuracy among accepted classifications from overall correctness. The sampling design must be stated whenever population-level claims are made.
