# Research methods and next milestones

## Research questions (as specified)

- **RQ1:** How concentrated is reuse: a long tail of rarely copied contents, or a small set of widely copied templates?
- **RQ2:** Through which mechanisms do skills move between repositories, such as direct addition, catalogs, or scaffolding tools?
- **RQ3:** Do skill copies follow genealogy patterns known from code clones, such as consistent and inconsistent propagation of changes?
- **Extension:** Separate results by repository type and compare within and across types.

## Phase 1 — data onboarding (implemented)

1. Record official data snapshot and download source.
2. Inspect database tables/columns and check invariants.
3. Test analysis on the authors' bounded sample before scanning the full SQLite release.
4. Ensure the source database is opened read-only; store derived results separately.

## Phase 2 — RQ1 reuse concentration (baseline implemented)

### Units of analysis

- **File occurrence:** a row of `artifacts` indexed by `(repo_full_name, path)`.
- **Unique content:** `file_sha` (Git blob SHA; equality implies identical file bytes).
- **Repository placement:** unique `(file_sha, repo_full_name)` pair.
- **Cross-repository reuse:** hash appearing in at least two *different* repositories.
- **Additional placement:** for a hash appearing in R repositories, `max(R - 1, 0)`.

This carefully distinguishes two separate phenomena: multiple identical files inside one repository, and sharing identical content across repositories. Neither proves the direction of copying.

### Metrics

- Distribution of the **number of distinct repositories per unique content hash**.
- Percent of content hashes found in >=2 repositories.
- Max distinct repositories for one hash.
- Fraction of additional placements accounted for by the top 1% of hashes sorted by repo count.
- Optional scope comparison of all collected filenames vs only SKILL.md.

Interpret the **sample** only as an engineering validation and initial estimate: the authors selected 13,000 contents using deterministic hash order, and include all occurrences for selected hashes. Research conclusions should be recomputed on the complete release.

## Phase 3 — repository categorization (to implement next)

1. Extract `repos` fields: `full_name`, `description`, `language`, `license`, `stars`, `is_fork`, creation and pushed timestamps.
2. Add README and topic information for an explicit, reproducible subset through public GitHub APIs or clones; rate-limit and record unavailable metadata.
3. Select and evaluate a repo classifier (repo-classifier, ISSelab GitHub Classifier, HIGITCLASS). Define mutually exclusive category definitions and an `unknown/uncertain` category; document model/version/threshold.
4. Create an independently annotated stratified sample and publish the disagreement/confusion matrix and per-category error rates. Do not automatically trust the classifier's confidence as measured accuracy.
5. Join `artifacts.repo_full_name = repos.full_name` and then match classification by `full_name`. For each hash compute reuse by same-category and across-category distinct repository placements, and normalize against each category's total number of repositories/skills.

## Phase 4 — RQ2 mechanisms (not yet implemented)

Classify documented evidence rather than guessing causal pathways:

- Common `.claude/skills/`, `skills/`, or template directories and path structures.
- Files reused together, common bundle/file hashes, repositories acting as catalogs.
- Repository metadata and relevant READMEs for generator/scaffolding clues.
- When available, Git history recording when a given skill appeared in each repository.

A matching path alone cannot demonstrate the mechanism; use manual review and retain an **unknown** outcome where evidence is insufficient.

## Phase 5 — RQ3 genealogy (not yet implemented)

1. Form candidate related families (filename/path similarities, skill names, similarity of content) beyond exact matching hashes.
2. Retrieve actual dated file revisions from selected repository Git histories; the dataset's `first_commit_at`, `last_commit_at`, and `commit_count` cannot reconstruct full revision sequences.
3. Compare diff hunks with `difflib` or Git; identify candidate shared edits, diverged edits, and chronology.
4. Distinguish **observed consistent/inconsistent propagation** from **inferred direction of copying**; the latter may be ambiguous.
5. Validate against manual labeled examples and report selection effects.

## Important limitations

- The source is a **July 2026 snapshot** of publicly discoverable GitHub files; code search omits certain forks, large or inactive repositories, non-default branches, and >384KB files.
- Git history follows a **current file path** and can fail to account for earlier renames.
- History and folder-enrichment coverage are **selective**, so comparisons must account for missing observations.
- `file_sha` captures **exact equality**, not similarity or derivation. Slight edits break hash equality.
- For category comparison, classifier errors and unequal category sizes can distort apparent concentration.
- GitHub repository scraping must follow provider API limits; strip personally identifiable material from any newly distributed enriched dataset.

## Milestone acceptance criteria

- [x] First RQ1 program implemented, sample/full database path configurable.
- [x] Exact-reuse operational definitions documented.
- [x] Synthetic unit tests verify within-repo duplicates do not inflate repo counts.
- [ ] Download and run authors' sample; record its actual statistics and charts.
- [ ] Review results and unexpected data quality issues.
- [ ] Establish repository category taxonomy and classifier benchmark.
- [ ] Run all analyses on complete July 2026 release.
