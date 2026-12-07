# Final classifier evaluation — adjudicated annotations

## Evaluation decision
Use `human_annotation_adjudicated.csv` as the reviewed annotation set for this sensitivity/adjudication analysis. Keep the original annotation file unchanged.

One repository (`Ensea-upb/compass-v2`) is now human-labeled `unknown`. It is excluded from class-based metric denominators because there is no defensible human category to compare against. The classifier also returned `unknown` for this repository.

The 14 defined, classifiable taxonomy categories remain the metric label set. Classifier `unknown` remains an abstention, not the `other` category.

## Final metrics
- Repositories in sample: 1100
- Human-adjudicable repositories: 1099
- Human-unknown excluded: 1
- Usable classifier predictions on adjudicable repositories: 1004
- Classifier abstentions on adjudicable repositories: 95
- Correct / incorrect usable predictions: 693 / 311
- Selective accuracy: 69.02%
- Evaluation coverage: 91.36%
- End-to-end exact-match yield: 63.06%
- Macro precision (14 classes): 70.73%
- Macro recall (14 classes): 54.28%
- Macro F1 (14 classes): 57.50%
- Weighted F1 (14 classes): 68.09%

## Interpretation
Selective accuracy is computed only where the classifier produced a classifiable category and the human annotation is classifiable. Coverage is the share of human-adjudicable repositories for which the classifier produced a classifiable category. End-to-end exact-match yield uses all human-adjudicable repositories, so classifier abstentions count as non-matches.

The 1,100 repository sample size is retained as the sample description; one repository is excluded from category-based evaluation because its adjudicated human label is unknown.

## Files
- `final_metrics.json`: aggregate metrics
- `final_per_category_metrics.csv`: per-category precision, recall, F1 and support
- `original_vs_adjudicated_metrics.csv`: comparison of metrics before and after annotation review
- `final_joined_evaluation_data.csv`: row-level merged data
- `final_classifier_abstentions.csv`: abstentions among adjudicable human labels
- `human_annotation_adjudicated.csv`: reviewed annotation file
- `adjudication_change_log.csv`: explanation of all seven reviewed records
