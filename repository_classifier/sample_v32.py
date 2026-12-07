import argparse
import csv
import random
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.size < 1:
        raise ValueError("--size must be positive")

    rng = random.Random(args.seed)
    sampled = []
    seen = set()
    population = 0

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        original_fields = reader.fieldnames
        if not original_fields or "repo_full_name" not in original_fields:
            raise ValueError("Input must contain repo_full_name")

        for row in reader:
            repo = (row.get("repo_full_name") or "").strip()
            key = repo.lower()
            if not key or key in seen:
                continue

            seen.add(key)
            population += 1

            # Standardized aliases; retain all original V3.2 fields too.
            row["description"] = row.get("github_description", "") or ""
            row["topics"] = row.get("github_topics", "") or ""
            row["readme"] = row.get("github_readme", "") or ""
            row["language"] = row.get("github_language", "") or ""
            row["root_files"] = row.get("github_root_files", "") or ""
            row["files"] = row["root_files"]
            row["skill_paths"] = row.get("unique_skill_paths", "") or ""
            row["github_url"] = "https://github.com/" + repo

            has_description = bool(row["description"].strip())
            has_enrichment = any(
                bool(row[k].strip())
                for k in ("readme", "topics", "root_files", "files")
            )
            if has_description and has_enrichment:
                row["metadata_level"] = "description_plus_enrichment"
            elif has_enrichment:
                row["metadata_level"] = "enrichment_only"
            elif has_description:
                row["metadata_level"] = "description_only"
            else:
                row["metadata_level"] = "name_only"

            if len(sampled) < args.size:
                sampled.append(row)
            else:
                j = rng.randrange(population)
                if j < args.size:
                    sampled[j] = row

    sampled.sort(key=lambda r: r["repo_full_name"].lower())

    extra_fields = [
        "description", "topics", "readme", "language", "root_files",
        "files", "skill_paths", "github_url", "metadata_level",
        "sample_id", "reviewer_1_label", "reviewer_2_label",
        "adjudicated_label", "reviewer_notes",
        "evidence_sufficient", "ambiguity_flag"
    ]
    fields = list(original_fields) + [
        f for f in extra_fields if f not in original_fields
    ]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    master = out / "annotation_eval_master.csv"
    reviewer1 = out / "annotation_eval_reviewer1.csv"
    reviewer2 = out / "annotation_eval_reviewer2.csv"

    for i, row in enumerate(sampled, 1):
        row["sample_id"] = f"V32-EVAL-{i:04d}"
        for col in (
            "reviewer_1_label", "reviewer_2_label", "adjudicated_label",
            "reviewer_notes", "evidence_sufficient", "ambiguity_flag"
        ):
            row[col] = ""

    def write(path, reviewer):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in sampled:
                copy = dict(row)
                if reviewer == 1:
                    copy["reviewer_2_label"] = ""
                    copy["adjudicated_label"] = ""
                elif reviewer == 2:
                    copy["reviewer_1_label"] = ""
                    copy["adjudicated_label"] = ""
                writer.writerow(copy)

    write(master, 0)
    write(reviewer1, 1)
    write(reviewer2, 2)

    print({
        "unique_population": population,
        "sampled": len(sampled),
        "seed": args.seed,
        "sampling": "uniform without replacement",
        "original_columns_preserved": len(original_fields),
        "master": str(master),
        "reviewer_1": str(reviewer1),
        "reviewer_2": str(reviewer2)
    })

if __name__ == "__main__":
    main()
