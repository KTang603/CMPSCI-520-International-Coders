#!/usr/bin/env python3
"""Validate existing GitSkills RQ1 exports and prepare a reproducible content audit.

Runs read-only. It never reruns the full RQ1 experiment or modifies the input DB.
Only writes to RQ1/results/validation (or the supplied --out directory).
"""
import argparse
import csv
import gzip
import hashlib
import heapq
import json
import math
from collections import Counter
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
import sqlite3
import sys


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def fail_if_different(checks, name, actual, expected):
    ok = actual == expected
    checks[name] = {"passed": ok, "actual": actual if not isinstance(actual, list) else f"{len(actual)} rows", "expected": expected if not isinstance(expected, list) else f"{len(expected)} rows"}
    if not ok and isinstance(actual, list):
        checks[name]["first_actual"] = actual[:3]
        checks[name]["first_expected"] = expected[:3]
    return ok


def audit_exports(results, *, check_placements=True):
    summary = json.loads((results / "summary.json").read_text())
    m = summary["metrics"]
    hist = {int(r["distinct_repositories"]): int(r["unique_contents"])
            for r in read_csv(results / "reuse_distribution.csv")}
    checks = {}
    fail_if_different(checks, "unique content counts", sum(hist.values()), m["unique_hashes"])
    fail_if_different(checks, "distinct repo placements", sum(n * count for n, count in hist.items()), m["placements"])
    fail_if_different(checks, "extra repo placements", sum((n - 1) * count for n, count in hist.items()), m["extra_placements"])
    fail_if_different(checks, "cross-repo reused hashes", sum(count for n, count in hist.items() if n >= 2), m["multi_repo_hashes"])
    fail_if_different(checks, "maximum repo count", max(hist), m["maximum_repo_count"])
    k = max(1, math.ceil(m["unique_hashes"] * 0.01))
    remain = k
    top_extra = 0
    for n, count in sorted(hist.items(), reverse=True):
        used = min(remain, count)
        top_extra += used * (n - 1)
        remain -= used
        if remain == 0:
            break
    checks["top 1% extra placement share"] = {
        "passed": abs(top_extra / m["extra_placements"] - m["top_1pct_share_of_extra_placements"]) < 1e-12,
        "actual": top_extra / m["extra_placements"],
        "expected": m["top_1pct_share_of_extra_placements"],
    }

    # Verify every unique-hash export and independently recompute its total.
    file_occ = 0
    total_contents = 0
    best = []
    sorted_hashes = True
    prior_sha = None
    with (results / "reuse_by_content.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sha = row["file_sha"]
            if prior_sha is not None and sha <= prior_sha:
                sorted_hashes = False
            prior_sha = sha
            occurrence = int(row["file_occurrences"])
            nrepo = int(row["distinct_repositories"])
            total_contents += 1
            file_occ += occurrence
            candidate = (nrepo, sha, occurrence)
            if len(best) < 100:
                heapq.heappush(best, candidate)
            elif candidate > best[0]:
                heapq.heapreplace(best, candidate)
            if check_placements and (occurrence < nrepo or nrepo < 1):
                sorted_hashes = False
    fail_if_different(checks, "all contents exported", total_contents, m["unique_hashes"])
    fail_if_different(checks, "occurrences exported", file_occ, m["file_occurrences"])
    fail_if_different(checks, "content hashes sorted uniquely", sorted_hashes, True)

    leaders = sorted(best, reverse=True)
    top = [(int(row["distinct_repositories"]), row["file_sha"], int(row["file_occurrences"]))
           for row in read_csv(results / "top_reused.csv")]
    fail_if_different(checks, "top 100 list", top, leaders)

    # Group-level independently verifies the compressed placement file against reuse_by_content.
    # Uses constant memory, because both files are sorted by content hash.
    selection = list(read_csv(results / "manual_review_candidates.csv"))
    targets = {(r["file_sha"], r["repo_full_name"], r["path"]) for r in selection}
    observed = set()
    groups_checked = None
    placements_checked = None
    if check_placements:
        groups_checked = 0
        placements_checked = 0
        full_count = 0
        mismatches = []
        with (results / "reuse_by_content.csv").open(newline="", encoding="utf-8") as fcontent, \
             gzip.open(results / "content_repository_placements.csv.gz", "rt", newline="", encoding="utf-8") as fplace:
            reader = csv.DictReader(fcontent)
            placement_rows = csv.DictReader(fplace)
            for sha, group in groupby(placement_rows, lambda r: r["file_sha"]):
                rows = list(group)  # at most the number of repositories sharing a hash
                try:
                    expected = next(reader)
                except StopIteration:
                    mismatches.append("More placement groups than content rows")
                    break
                groups_checked += 1
                placements_checked += len(rows)
                this_count = sum(int(r["files_in_repository"]) for r in rows)
                full_count += this_count
                if (sha != expected["file_sha"] or len(rows) != int(expected["distinct_repositories"])
                        or this_count != int(expected["file_occurrences"])):
                    if len(mismatches) < 10:
                        mismatches.append(sha)
                for r in rows:
                    target = (sha, r["repo_full_name"], r["example_path"])
                    if target in targets:
                        observed.add(target)
            if next(reader, None) is not None:
                mismatches.append("More content rows than placement groups")
        fail_if_different(checks, "placement group matches content counts", mismatches, [])
        fail_if_different(checks, "placement export rows", placements_checked, m["placements"])
        fail_if_different(checks, "placement file occurrence totals", full_count, m["file_occurrences"])
        fail_if_different(checks, "placement hash groups", groups_checked, m["unique_hashes"])
        fail_if_different(checks, "manual candidates found in placement export", len(observed), len(targets))

    return summary, selection, checks


def blob_sha(content):
    if isinstance(content, str):
        content = content.encode("utf-8")
    if not isinstance(content, bytes):
        return None
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def sanitize(value, max_len=240):
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return " ".join(str(value).split())[:max_len]


def inspect_db(db_path, selection, content_export_dir=None):
    """One indexed/scanned SQL query for chosen hashes. No modification to release DB."""
    if Path(str(db_path) + "-wal").exists():
        raise RuntimeError("WAL file detected; immutable mode would ignore it. Stop and inspect.")
    db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    if content_export_dir is not None:
        content_export_dir.mkdir(parents=True, exist_ok=True)
    db.execute("PRAGMA query_only=ON")
    try:
        cols = {x[1] for x in db.execute("PRAGMA table_info(artifacts)")}
        required = {"file_sha", "repo_full_name", "path", "content", "content_fetched"}
        if not required <= cols:
            raise ValueError(f"Dataset missing fields needed for validation: {sorted(required - cols)}")
        fields = ["file_sha", "repo_full_name", "path", "content", "content_fetched"]
        for optional in ("content_sha_ok", "frontmatter_valid", "name", "description"):
            if optional in cols:
                fields.append(optional)
        wanted = {(r["file_sha"], r["repo_full_name"], r["path"]) for r in selection}
        shas = sorted({r["file_sha"] for r in selection})
        # Filter by hash in one query to avoid repeated full-table scans when indices are absent.
        placeholders = ",".join("?" for _ in shas)
        sql = f"SELECT {','.join(fields)} FROM artifacts WHERE file_sha IN ({placeholders})"
        matches = {}
        for row in db.execute(sql, shas):
            record = dict(zip(fields, row))
            key = (record["file_sha"], record["repo_full_name"], record["path"])
            if key not in wanted:
                continue
            data = record.pop("content")
            content_path = ""
            if data is not None and content_export_dir is not None:
                output_file = content_export_dir / (record["file_sha"] + ".md")
                if not output_file.exists():
                    output_file.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
                content_path = str(output_file)
            computed = blob_sha(data) if data is not None else None
            stored = record.get("file_sha")
            record.update({
                "row_found": "yes",
                "content_available": "yes" if data is not None else "no",
                "git_blob_sha_matches": "yes" if computed == stored else ("no" if computed else "not_checkable"),
                "computed_sha": computed or "",
                "content_length_bytes": (len(data.encode("utf-8")) if isinstance(data, str) else len(data)) if data is not None else "",
                "content_preview": sanitize(data, 200),
                "local_content_file": content_path,
            })
            matches[key] = record
        return matches
    finally:
        db.close()


def write_review_sheet(path, selection, matches, db_was_checked=False):
    fields = ["selection", "file_sha", "repo_full_name", "path", "row_found", "content_available",
              "git_blob_sha_matches", "content_sha_ok", "content_fetched", "frontmatter_valid",
              "name", "description", "content_length_bytes", "content_preview", "local_content_file",
              "manual_valid_skill", "manual_boilerplate", "manual_notes"]
    # Retain edits when rerunning. An audit must never silently erase human review work.
    saved = {}
    if path.exists():
        for row in read_csv(path):
            saved[(row["file_sha"], row["repo_full_name"], row["path"])] = row
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for row in selection:
            key = (row["file_sha"], row["repo_full_name"], row["path"])
            info = matches.get(key, {})
            previous = saved.get(key, {})
            data = {**row, **info}
            if "row_found" not in data:
                data["row_found"] = "no" if db_was_checked else "not_checked"
            for field in ("manual_valid_skill", "manual_boilerplate", "manual_notes"):
                data[field] = previous.get(field, "")
            w.writerow({k: sanitize(data.get(k), 300) for k in fields})
    allowed = {"yes", "no", "uncertain"}
    return sum(r.get("manual_valid_skill", "").strip().lower() in allowed and
               r.get("manual_boilerplate", "").strip().lower() in allowed
               for r in read_csv(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path(".work/raw/full"))
    ap.add_argument("--out", type=Path, default=Path(".work/raw/validation"))
    ap.add_argument("--db", type=Path, help="Optional: full release SQLite DB for actual file-byte checks")
    ap.add_argument("--skip-placements", action="store_true", help="Skip full placement export reconciliation")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print("Checking exported metrics and underlying CSV files...", flush=True)
    summary, selection, checks = audit_exports(args.results, check_placements=not args.skip_placements)
    matches = {}
    if args.db:
        print("Checking selected skill contents in the local SQLite snapshot...", flush=True)
        matches = inspect_db(args.db, selection, args.out / "selected_skills")
    reviewed = write_review_sheet(args.out / "manual_review_sheet.csv", selection, matches, db_was_checked=bool(args.db))
    checks_passed = all(v["passed"] for v in checks.values())
    checks_data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_export_consistency_checks_pass": checks_passed,
        "checks": checks,
        "manual_candidate_occurrences": len(selection),
        "manual_candidate_distinct_contents": len(set(r["file_sha"] for r in selection)),
        "actual_artifact_rows_located": len(matches) if args.db else None,
        "git_blob_hash_matches": sum(r["git_blob_sha_matches"] == "yes" for r in matches.values()),
        "git_blob_hash_mismatches": sum(r["git_blob_sha_matches"] == "no" for r in matches.values()),
        "content_not_checkable": sum(r["git_blob_sha_matches"] == "not_checkable" for r in matches.values()),
        "human_review_rows_completed": reviewed,
        "human_review_complete": reviewed == len(selection),
        "note": "Git hash matching confirms exact bytes, not copying direction or skill quality. Human review is required to screen boilerplate and confirm a valid skill.",
    }
    (args.out / "validation_summary.json").write_text(json.dumps(checks_data, indent=2) + "\n")
    print(f"Export reconciliation: {'PASS' if checks_passed else 'FAIL'}", flush=True)
    print(f"Selected artifact rows found: {len(matches) if args.db else 'not checked'} / {len(selection)}", flush=True)
    print(f"Git blob SHA matches: {checks_data['git_blob_hash_matches']}", flush=True)
    print(f"Human-reviewed: {reviewed} / {len(selection)}", flush=True)
    print("Wrote:", args.out / "manual_review_sheet.csv", "and", args.out / "validation_summary.json")
    if not checks_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        print("Validation failed:", exc, file=sys.stderr)
        sys.exit(1)
