# GitSkills Repository Classification Taxonomy

## Source of truth

The category IDs and definitions below are copied from the `TAXONOMY` dictionary in `classify.py` from the supplied `repository_classifier_review(1).zip` archive. `v2_common.py` imports this dictionary and defines `CATEGORIES` as all taxonomy keys except `unknown`; it records `TAXONOMY_VERSION = 'v2-2026-11'`.

Use these exact category IDs when recording labels. Do not rename, merge, split, or add categories during this annotation exercise.

## Categories

| # | Category ID | Definition |
|---:|---|---|
| 1 | `application` | End-user or business-facing app, website, mobile app, or game |
| 2 | `library_framework` | Reusable code package, SDK, framework, or API library |
| 3 | `developer_tool` | Developer utility, CLI, build/test/code-quality tool, or editor |
| 4 | `infrastructure_config` | Infrastructure as code, DevOps, deployment, environment/configuration |
| 5 | `documentation` | Documentation, manuals, guides, references, or specifications |
| 6 | `education_tutorial` | Learning exercises, coursework, workshops, lessons, or tutorials |
| 7 | `research` | Research project, scientific experiments, paper replication, or benchmark study |
| 8 | `dataset` | Data collection, corpus, labeled samples, or benchmark data |
| 9 | `template_scaffold` | Starter project, template, boilerplate, or code generator |
| 10 | `catalog_collection` | Curated index, directory, collection, or registry of resources |
| 11 | `agent_skill_collection` | Repository whose main purpose is to publish agent skills or prompts |
| 12 | `plugin_extension` | Plugin, add-on, extension, or integration for an existing platform |
| 13 | `personal_portfolio` | Personal profile, resume, homepage, or portfolio |
| 14 | `other` | Purpose is clear but not captured by the taxonomy |
| 15 | `unknown` | Insufficient or conflicting evidence to assign a purpose |

## Important distinction

- `other` means the repository's purpose is reasonably clear, but none of the defined purpose categories fits.
- `unknown` means the available evidence is insufficient or conflicting, so a purpose cannot be assigned reliably.
- The classifier's `CLASSIFIABLE` set excludes `unknown`. For this human evaluation, retain `unknown` as an allowed annotation outcome so abstentions/insufficient evidence can be represented explicitly.

## Annotation convention

Assign one primary category per repository. Choose the repository's main purpose, not every technology or topic it mentions. If more than one category seems plausible, use the best-supported primary purpose and explain the decision in the notes/evidence field. Use `unknown` when the evidence does not support a defensible primary category.
