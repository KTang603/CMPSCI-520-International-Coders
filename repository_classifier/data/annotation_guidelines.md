# Human Annotation Guidelines — GitSkills Repository Classifier

## 1. Objective

Create an independent human reference label for each repository in the 1,100-repository evaluation sample. These labels will later be compared with the existing classifier's predictions.

## 2. Blind annotation requirement

**Do not view or use the classifier's predicted category, model output, confidence, method, or processing status while assigning your initial human label.** The initial annotation must be based on repository evidence only. Predictions should be revealed only after human labels are submitted and frozen.

## 3. Evidence to inspect

Start with the supplied sample fields:
- `repo_full_name`
- `description`
- `language`
- `repo_url`

Open the GitHub repository URL when accessible. Inspect the repository's README, repository description/topics, top-level files/directories, and representative source/configuration files as needed to understand its primary purpose. Do not assume the programming language determines the category.

Record concise evidence supporting the label. Prefer repository-provided evidence over guesses based on the repository name.

## 4. Select one primary category

Use exactly one of the 15 category IDs in `taxonomy_15_categories.md`.

- Choose the category that best describes the repository's primary purpose.
- Do not assign a category merely because the repository uses a technology associated with it.
- For repositories with multiple functions, select the dominant purpose based on the README, stated goal, and actual contents. Explain close calls in notes.
- Do not create new categories or modify the taxonomy.

## 5. `other` versus `unknown`

- Use `other` when the repository's purpose is clear, but none of the 13 specific purpose categories applies.
- Use `unknown` when evidence is missing, inaccessible, too vague, or materially contradictory and you cannot make a defensible assignment.
- Do not use `other` as a general uncertainty bucket.

## 6. Confidence and evidence sufficiency

Use:
- `high`: clear, direct evidence of the repository's primary purpose (for example, an explicit README and contents that agree).
- `medium`: a reasonable primary-purpose interpretation, but some ambiguity or incomplete evidence remains.
- `low`: weak evidence; if no defensible category can be selected, label `unknown` instead.

For `evidence_sufficient`, use `yes` if the inspected evidence supports the assigned category and `no` if it does not. For `unknown`, normally use `no` and explain why.

## 7. Repository access and special cases

- If the GitHub page is unavailable, deleted, private, or inaccessible, do not infer its purpose from the name alone. Record the access problem and use `unknown` if there is insufficient remaining evidence.
- If the repository is empty or contains no meaningful evidence, use `unknown`.
- If the repository appears to be a fork, classify the repository as presented, using its own stated purpose and contents; note if the evidence points to an upstream project.
- If the README and repository contents conflict, describe the conflict and use the best-supported label or `unknown` if it cannot be resolved.

## 8. Required fields

For each repository, complete:
- `human_label`: one exact taxonomy ID
- `confidence`: `high`, `medium`, or `low`
- `annotation_status`: `classified`, `ambiguous`, or `insufficient_information`
- `evidence_sufficient`: `yes` or `no`
- `ambiguity_flag`: `yes` or `no`
- `evidence`: short evidence summary (README statement, files observed, or other repository evidence)
- `notes`: explanation for ambiguity, access problems, conflicts, or borderline decisions

Use `annotation_status=classified` for a reasonably supported category, including `other`. Use `ambiguous` when two or more categories remain plausible despite inspection and you select the best-supported one. Use `insufficient_information` when evidence is inadequate; in that case use `human_label=unknown`.

## 9. Do not

- Do not inspect classifier predictions before submitting initial labels.
- Do not invent repository contents or infer purpose from language alone.
- Do not force a specific category when evidence is insufficient.
- Do not alter repository identifiers or taxonomy IDs.
- Do not silently omit inaccessible repositories; annotate and document them.

## 10. Finalization

Save the completed annotation CSV without changing the original sample order or `sample_id`/`repo_full_name` values. Do not overwrite the supplied input sample. Return the completed CSV and any notes about unresolved cases. Once the initial labels are finalized, the project team can join them to classifier predictions and calculate evaluation metrics.
