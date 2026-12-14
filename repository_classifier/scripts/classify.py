"""Repository purpose taxonomy, identifiers, and V3 rule-stage signals."""
from __future__ import annotations

import re
from collections import defaultdict
from urllib.parse import urlparse

TAXONOMY = {
    "application": "End-user or business-facing app, website, mobile app, or game",
    "library_framework": "Reusable code package, SDK, framework, or API library",
    "developer_tool": "Developer utility, CLI, build/test/code-quality tool, or editor",
    "infrastructure_config": "Infrastructure as code, DevOps, deployment, environment/configuration",
    "documentation": "Documentation, manuals, guides, references, or specifications",
    "education_tutorial": "Learning exercises, coursework, workshops, lessons, or tutorials",
    "research": "Research project, scientific experiments, paper replication, or benchmark study",
    "dataset": "Data collection, corpus, labeled samples, or benchmark data",
    "template_scaffold": "Starter project, template, boilerplate, or code generator",
    "catalog_collection": "Curated index, directory, collection, or registry of resources",
    "agent_skill_collection": "Repository whose main purpose is to publish agent skills or prompts",
    "plugin_extension": "Plugin, add-on, extension, or integration for an existing platform",
    "personal_portfolio": "Personal profile, resume, homepage, or portfolio",
    "other": "Purpose is clear but not captured by the taxonomy",
    "unknown": "Insufficient or conflicting evidence to assign a purpose",
}
CLASSIFIABLE = set(TAXONOMY) - {"unknown"}
VERSION = "1.0.0"

# Weighted purpose-oriented phrases. A match is a clue, never proof of class accuracy.
# Weight is per-field matched signal (no repeated words padding scores).
PATTERNS = {
    "application": [
        (r"\b(web\s*app|mobile\s*app|desktop\s*app|full.?stack\s*app|android\s*app|ios\s*app|saas|dashboard|game|e.?commerce|chat\s*app|web\s*application)\b", 3.4),
        (r"\b(app|website|webapp|frontend|backend|client portal|platform|product)\b", 1.1)],
    "library_framework": [
        (r"\b(library|framework|sdk|software development kit|reusable components?|npm package|pip package|python package|ruby gem|crate)\b", 3.5),
        (r"\b(api wrapper|bindings|client library|module|package for|react components?|ui components?)\b", 2.4)],
    "developer_tool": [
        (r"\b(cli|command.?line|linter|formatter|debugger|profiler|compiler|code generator|build tool|testing tool|test runner|developer tool|static analyzer|ide|code editor)\b", 3.3),
        (r"\b(tooling|automation for developers|devtool|code quality|developer productivity)\b", 2.4)],
    "infrastructure_config": [
        (r"\b(terraform|ansible|kubernetes|helm|docker compose|infrastructure as code|iac|devops|deployment|homelab|nix configuration|dotfiles|github actions|ci.?cd)\b", 3.4),
        (r"\b(infrastructure|configuration|config files|dockerfile|cloudformation|provisioning)\b", 2.0)],
    "documentation": [
        (r"\b(documentation|docs only|reference manual|user guide|handbook|design specification|knowledge base|wiki|documentation site)\b", 3.7),
        (r"\b(guides?|notes|reference|manual)\b", 1.0)],
    "education_tutorial": [
        (r"\b(tutorials?|coursework|course materials?|lecture notes|homework|assignments?|workshop|bootcamp|learn to|teaching material|exercises?|class project)\b", 3.3),
        (r"\b(learning|lessons?|examples? for beginners|walkthroughs?)\b", 1.7)],
    "research": [
        (r"\b(research|academic paper|research paper|replication study|empirical study|experiments?|publication|preprint|arxiv|scientific computing)\b", 2.9),
        (r"\b(reproducibility|results from|paper implementation|benchmark study|reproducible experiments|replication study)\b", 2.0)],
    "dataset": [
        (r"\b(dataset|data set|corpus|corpora|labeled data|data collection|training data|benchmark dataset|annotated samples)\b", 4.2),
        (r"\b(records|data release|data dump)\b", 1.1)],
    "template_scaffold": [
        (r"\b(template|scaffold(?:ing)?|boilerplate|starter(?: kit| project)?|cookiecutter|project generator|project skeleton|create.?app|seed project)\b", 4.0),
        (r"\b(generate a new project|starting point for|clone this template)\b", 2.8)],
    "catalog_collection": [
        (r"\b(awesome[- ]list|curated list|catalog(?:ue)?|directory of|collection of|registry of|resource list|list of tools|index of projects|marketplace)\b", 4.4),
        (r"\b(awesome|curated|collection|directory|links to)\b", 1.6)],
    "agent_skill_collection": [
        (r"\b(agent skills?|ai agent skills?|skill\.md files?|claude skills?|codex skills?|skills? marketplace|skills? repository|prompts? library|prompt collection)\b", 4.5),
        (r"\b(collection of skills|reusable agent instructions|agent instructions)\b", 3.0)],
    "plugin_extension": [
        (r"\b(plugin|plug-in|add.?on|browser extension|vscode extension|editor extension|extension for|integration for)\b", 3.8),
        (r"\b(extension|integration|adapter)\b", 1.3)],
    "personal_portfolio": [
        (r"\b(personal portfolio|my portfolio|personal website|resume website|curriculum vitae|github profile|personal homepage|my homepage|cv website)\b", 4.3),
        (r"\b(portfolio|personal site|my projects)\b", 1.3)],
}
COMPILED = {label: [(re.compile(expr, re.IGNORECASE), value) for expr, value in rules]
            for label, rules in PATTERNS.items()}
OUTPUT_COLUMNS = ["predicted_category", "secondary_categories", "needs_review", "method",
                  "heuristic_score", "heuristic_margin", "evidence", "llm_confidence_reported",
                  "llm_reason", "classifier_version"]


def text_field(row, *keys):
    for key in keys:
        v = row.get(key, "")
        if isinstance(v, (list, tuple)):
            v = " ".join(str(x) for x in v)
        if v is not None and str(v).strip():
            return str(v)[:15000]
    return ""


def identity(row):
    return text_field(row, "repo_full_name", "full_name", "repository", "name")


def normalize_name(raw):
    """Strictly support owner/repo or github.com/owner/repo URLs (no arbitrary host)."""
    raw = raw.strip()
    if raw.startswith(("https://", "http://")):
        parsed = urlparse(raw)
        if parsed.scheme != "https" or parsed.hostname not in {"github.com", "www.github.com"}:
            raise ValueError("Only HTTPS github.com repository URLs are supported")
        raw = parsed.path.strip("/")
    raw = raw.removesuffix(".git") if hasattr(raw, "removesuffix") else (raw[:-4] if raw.endswith(".git") else raw)
    parts = raw.split("/")
    if len(parts) != 2 or not all(re.fullmatch(r"[a-zA-Z0-9_.-]+", p) for p in parts):
        raise ValueError("Expected a GitHub repository as owner/name or https://github.com/owner/name")
    if parts[0] in {".", ".."} or parts[1] in {".", ".."}:
        raise ValueError("Invalid GitHub repository path")
    return "/".join(parts)


def rule_classify(row):
    name = identity(row).split("/")[-1]
    fields = [("description", text_field(row, "description"), 1.7),
              ("name", name.replace("-", " ").replace("_", " "), 1.2),
              ("topics", text_field(row, "topics"), 1.5),
              ("readme", text_field(row, "readme", "readme_text")[:8500], 0.48),
              ("files", text_field(row, "files", "root_files"), 0.45)]
    scores = defaultdict(float)
    evidence = defaultdict(list)
    supplied = sum(bool(value.strip()) for _, value, _ in fields)
    for label, patterns in COMPILED.items():
        for field, value, factor in fields:
            if not value:
                continue
            for pattern, weight in patterns:
                match = pattern.search(value)
                if match:
                    scores[label] += weight * factor
                    if len(evidence[label]) < 5:
                        evidence[label].append(f"{field}: {match.group(0)[:75]}")
    # Domain-specific skill collections override generic "collection of" language.
    if re.search(r"\b(agent skills?|ai agent skills?|skill\.md|claude skills?|codex skills?)\b",
                 " ".join([fields[0][1], fields[1][1], fields[2][1]]), re.IGNORECASE):
        if scores.get("agent_skill_collection", 0) > 0:
            scores["agent_skill_collection"] += 4.0
            evidence["agent_skill_collection"].append("specific agent-skill collection signal")
    ranked = sorted(scores.items(), key=lambda v: (-v[1], v[0]))
    best = ranked[0] if ranked else ("unknown", 0.0)
    runner = ranked[1] if len(ranked) > 1 else ("unknown", 0.0)
    margin = best[1] - runner[1]
    # Conservative threshold and margin. Neither is a calibrated probability.
    accept = best[1] >= 5.0 and margin >= 1.35
    if supplied == 0:
        accept = False
    primary = best[0] if accept else "unknown"
    secondary = [label for label, score in ranked if label != primary and score >= 5.0
                 and score >= best[1] * .64][:3] if accept else []
    return {"predicted_category": primary, "secondary_categories": ";".join(secondary),
            "needs_review": "false" if accept else "true", "method": "rules",
            "heuristic_score": round(best[1], 3), "heuristic_margin": round(margin, 3),
            "evidence": " | ".join(evidence.get(best[0], [])),
            "llm_confidence_reported": "", "llm_reason": "", "classifier_version": VERSION}
