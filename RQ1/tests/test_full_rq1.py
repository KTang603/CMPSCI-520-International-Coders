import csv
import gzip
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "full_rq1.py"


class FullRQ1Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.db = self.base / "fake.db"
        con = sqlite3.connect(self.db)
        con.executescript("""
            CREATE TABLE repos (full_name TEXT, description TEXT, language TEXT,
                stars INTEGER, forks INTEGER, is_fork INTEGER, license TEXT, metadata_fetched INTEGER);
            CREATE TABLE artifacts (repo_full_name TEXT, path TEXT, filename TEXT, location_class TEXT,
                file_sha TEXT, dedup_primary INTEGER);
            CREATE TABLE artifact_siblings (id INTEGER);
            CREATE TABLE mining_runs (id INTEGER);
        """)
        con.executemany("INSERT INTO repos VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [(x, f"repo {x}", "Python", 2, 0, 0, "MIT", 1) for x in "ABCDE"])
        rows = [
            ("A", "s1/SKILL.md", "SKILL.md", "canonical", "hash1", 1),
            ("A", "s2/SKILL.md", "SKILL.md", "canonical", "hash1", 0),
            ("B", "s3/SKILL.md", "SKILL.md", "skills-dir", "hash1", 0),
            ("C", "s4/SKILL.md", "SKILL.md", "other", "hash1", 0),
            ("A", "s5/SKILL.md", "SKILL.md", "canonical", "hash2", 1),
            ("C", "s6/SKILL.md", "SKILL.md", "other", "hash2", 0),
            ("D", "s7/SKILL.md", "SKILL.md", "canonical", "hash3", 1),
            ("E", "s8/SKILL.md", "SKILL.md", "canonical", "hash4", 1),
        ]
        con.executemany("INSERT INTO artifacts VALUES (?,?,?,?,?,?)", rows)
        con.execute("INSERT INTO mining_runs VALUES (1)")
        con.commit()
        con.close()
        self.out = self.base / "results"

    def run_script(self, *extra, ok=True):
        completed = subprocess.run([sys.executable, str(SCRIPT), "--db", str(self.db),
                                    "--output-dir", str(self.out), *extra],
                                   text=True, capture_output=True)
        if ok:
            self.assertEqual(completed.returncode, 0, completed.stderr)
        else:
            self.assertNotEqual(completed.returncode, 0)
        return completed

    def test_baseline_metrics_and_no_db_mutation(self):
        self.run_script()
        data = json.loads((self.out / "summary.json").read_text())
        stats = data["metrics"]
        self.assertEqual(stats["unique_hashes"], 4)
        self.assertEqual(stats["file_occurrences"], 8)
        self.assertEqual(stats["placements"], 7)
        self.assertEqual(stats["extra_placements"], 3)
        self.assertEqual(stats["multi_repo_hashes"], 2)
        self.assertEqual(stats["maximum_repo_count"], 3)
        self.assertAlmostEqual(stats["top_1pct_share_of_extra_placements"], 2 / 3)
        self.assertFalse(data["classification"]["labels_provided"])
        with gzip.open(self.out / "content_repository_placements.csv.gz", "rt") as f:
            placements = list(csv.DictReader(f))
        self.assertEqual(len(placements), 7)
        self.assertEqual(next(p for p in placements if p["file_sha"] == "hash1" and p["repo_full_name"] == "A")["files_in_repository"], "2")
        con = sqlite3.connect(self.db)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0], 8)
        con.close()

    def test_verified_category_comparisons(self):
        labels = self.base / "labels.csv"
        labels.write_text("repo_full_name,category\nA,AI\nB,AI\nC,Tools\nD,Education\nE,Tools\n")
        self.run_script("--labels", str(labels))
        with (self.out / "category_summary.csv").open() as f:
            rows = {r["category"]: r for r in csv.DictReader(f)}
        self.assertEqual(rows["AI"]["extra_placements_within_category"], "1")
        self.assertEqual(rows["Tools"]["unique_hashes"], "3")
        with (self.out / "cross_category_shared_contents.csv").open() as f:
            pairs = {(r["category_a"], r["category_b"]): int(r["shared_content_hashes"])
                     for r in csv.DictReader(f)}
        self.assertEqual(pairs[("AI", "Tools")], 2)

    def test_wrong_full_release_is_detected(self):
        output = self.run_script("--expected-full", ok=False)
        self.assertIn("Full release verification failed", output.stderr)


if __name__ == "__main__":
    unittest.main()
