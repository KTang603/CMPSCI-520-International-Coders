"""Synthetic tests verify the analytical definitions; do not claim real dataset results."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from gitskills import analyze_rq1, connect_database, inspect, validate


class TestRQ1(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = self.root / 'synthetic.db'
        con = sqlite3.connect(self.db)
        con.executescript('''
        CREATE TABLE repos (full_name TEXT PRIMARY KEY);
        CREATE TABLE artifacts (
            repo_full_name TEXT NOT NULL, path TEXT NOT NULL,
            filename TEXT, file_sha TEXT, dedup_primary INT,
            PRIMARY KEY(repo_full_name,path));
        CREATE TABLE artifact_siblings (repo_full_name TEXT,artifact_path TEXT);
        CREATE TABLE mining_runs (query TEXT);
        INSERT INTO repos VALUES ('a/r1'),('b/r2'),('c/r3');
        INSERT INTO artifacts VALUES
            ('a/r1','p1/SKILL.md','SKILL.md','hash-A',1),
            ('a/r1','p2/SKILL.md','SKILL.md','hash-A',0),
            ('b/r2','p3/SKILL.md','SKILL.md','hash-A',0),
            ('b/r2','p4/SKILL.md','SKILL.md','hash-B',1),
            ('c/r3','p5/SKILL.md','SKILL.md','hash-C',1),
            ('c/r3','p6/coding-skill.md','coding-skill.md','hash-D',1);
        ''')
        con.commit()
        con.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_schema_and_validation(self):
        with connect_database(self.db) as con:
            self.assertEqual(inspect(con)['distinct_content_hashes'], 4)
            self.assertTrue(validate(con)['representative_invariant_holds'])
            self.assertEqual(validate(con)['unmatched_repositories'], 0)

    def test_one_repository_with_two_copies_counts_once(self):
        with connect_database(self.db) as con:
            result = analyze_rq1(con, self.root / 'out')
        self.assertEqual(result['unique_content_hashes'], 4)
        self.assertEqual(result['file_occurrences'], 6)
        self.assertEqual(result['duplicate_file_occurrences'], 2)
        self.assertEqual(result['distinct_repo_content_placements'], 5)
        self.assertEqual(result['extra_repo_placements_beyond_first'], 1)
        self.assertEqual(result['content_hashes_in_2plus_repositories'], 1)
        self.assertEqual(result['maximum_repositories_for_one_content_hash'], 2)
        self.assertTrue((self.root / 'out' / 'summary.json').exists())

    def test_exact_filename_sensitivity(self):
        with connect_database(self.db) as con:
            result = analyze_rq1(con, self.root / 'exact', only_skill_filename=True)
        self.assertEqual(result['file_occurrences'], 5)
        self.assertEqual(result['unique_content_hashes'], 3)

    def test_read_only_database(self):
        with connect_database(self.db) as con:
            with self.assertRaises(sqlite3.OperationalError):
                con.execute('DELETE FROM artifacts')


if __name__ == '__main__':
    unittest.main()
