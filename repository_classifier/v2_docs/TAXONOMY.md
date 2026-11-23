# GitSkills repository-purpose taxonomy (v2-2026-11)

**Unit of classification:** an entire public GitHub repository, NOT an individual `SKILL.md` file. Use one primary purpose label. Supporting secondary purposes may be documented in reviewer notes. Repository types are NOT evidence of how a specific skill spread between repositories (RQ2).

| Label | Include when the primary purpose is… | Exclude / distinguish from… |
| --- | --- | --- |
| `application` | A user-facing or business app, website, service, game, or product. | SDKs used to build apps → `library_framework`; CLI for developers → `developer_tool`. |
| `library_framework` | Reusable code components, package, SDK, API client, framework. | One-off end-user application → `application`. |
| `developer_tool` | IDE add-ons with broad tooling use, linters, test runners, build tools, developer CLI. | Plugins whose primary identity is extending another platform → `plugin_extension`. |
| `infrastructure_config` | Deployment infrastructure, IaC, server config, CI/CD, dotfiles. | Tool primarily implementing a developer CLI → `developer_tool`. |
| `documentation` | Manuals, handbooks, user documentation, API reference collections. | Teaching lessons/exercises → `education_tutorial`; curated external resources → `catalog_collection`. |
| `education_tutorial` | Courses, workshops, learning examples, homework, hands-on lessons. | Original scientific experimental study → `research`. |
| `research` | Original or replicated scientific experiments, academic prototype, research code. | A dataset alone → `dataset`; teaching assignment → `education_tutorial`. |
| `dataset` | Corpus, benchmark data, annotations, tabular datasets released as the main deliverable. | Research code using a dataset → `research`. |
| `template_scaffold` | Boilerplate, starter templates, cookiecutter, scaffold generators. | A completed app made from a template → `application`. |
| `catalog_collection` | A curated list, index, registry, awesome-list, or directory. | A repository of actual agent-skill files as its main deliverable → `agent_skill_collection`. |
| `agent_skill_collection` | A repository primarily publishing reusable AI agent skills or prompts. | Any repository with only one incidental SKILL.md → classify by actual main purpose. |
| `plugin_extension` | Explicit add-on, extension, integration, or plugin for an existing platform. | Standalone tools → `developer_tool`. |
| `personal_portfolio` | Personal profile, resume, website, or developer portfolio. | A product showcased in a portfolio → `application` if the repository primarily contains that product. |
| `other` | Purpose is supported but does not fit taxonomy. | Insufficient or contradictory evidence → `unknown`. |
| `unknown` | Not enough or conflicting evidence; record review reason. | Do not force `other` if purpose is not established. |

## Primary-purpose decision process

1. Use README, description, topics, and actual root-file context to determine the repository's **main deliverable**.
2. Treat `SKILL.md` paths as evidence that the repository contains a skill, **not proof** it is a skill collection or that skills were copied.
3. If several purposes coexist, pick the one best supported by direct repository evidence; annotate ambiguity.
4. If nothing supports a reliable purpose, choose `unknown` and mark `evidence_sufficient=false`.
5. Never infer copying direction, time, or RQ2 mechanism from these labels.

## Change control

Freeze this taxonomy before the initial annotation sample. If categories change, increment its version and explicitly record how prior gold labels map to the new version. Reviewers should not see model predictions while labeling.
