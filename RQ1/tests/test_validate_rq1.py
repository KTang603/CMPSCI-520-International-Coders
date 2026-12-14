"""Unit tests for RQ1 export validation and content audit (no full DB needed)."""
import csv
import hashlib
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'validate_rq1.py'
spec = importlib.util.spec_from_file_location('rq1_validation', SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ValidationTests(unittest.TestCase):
    def test_git_blob_sha(self):
        payload = '---\nname: example\n---\nHello!\n'.encode('utf8')
        target = hashlib.sha1(b'blob ' + str(len(payload)).encode() + b'\0' + payload).hexdigest()
        self.assertEqual(audit.blob_sha(payload), target)
        self.assertEqual(audit.blob_sha(payload.decode()), target)
        self.assertIsNone(audit.blob_sha(None))

    def test_db_audit_reads_original_snapshot_without_writing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'release.db'
            content = b'---\nname: example\n---\nHello!\n'
            sha = audit.blob_sha(content)
            db = sqlite3.connect(path)
            db.execute('''CREATE TABLE artifacts (
                file_sha TEXT, repo_full_name TEXT, path TEXT, content BLOB,
                content_fetched INTEGER, content_sha_ok INTEGER,
                frontmatter_valid INTEGER, name TEXT, description TEXT)''')
            db.executemany('INSERT INTO artifacts VALUES (?,?,?,?,?,?,?,?,?)', [
                (sha, 'a/one', 'skill/SKILL.md', content, 1, 1, 1, 'example', 'Test skill'),
                (sha, 'b/two', 'skill/SKILL.md', content, 1, 1, 1, 'example', 'Test skill'),
            ])
            db.commit()
            db.close()
            selected = [dict(file_sha=sha, repo_full_name=name, path='skill/SKILL.md', selection='top_25_reused')
                        for name in ('a/one','b/two')]
            matches = audit.inspect_db(path, selected)
            self.assertEqual(len(matches), 2)
            self.assertTrue(all(row['git_blob_sha_matches'] == 'yes' for row in matches.values()))
            db = sqlite3.connect(path)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM artifacts').fetchone()[0], 2)
            db.close()

    def test_preserve_manual_review(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'review.csv'
            selected = [dict(file_sha='abc', repo_full_name='a/one', path='p', selection='random')]
            first = audit.write_review_sheet(path, selected, {}, db_was_checked=False)
            self.assertEqual(first, 0)
            with path.open(newline='') as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row['row_found'], 'not_checked')
            row.update(manual_valid_skill='yes', manual_boilerplate='no', manual_notes='Reviewed locally')
            with path.open('w', newline='') as f:
                w = csv.DictWriter(f, row.keys()); w.writeheader(); w.writerow(row)
            reviewed = audit.write_review_sheet(path, selected, {}, db_was_checked=False)
            self.assertEqual(reviewed, 1)
            with path.open(newline='') as f:
                final = next(csv.DictReader(f))
            self.assertEqual(final['manual_notes'], 'Reviewed locally')


if __name__ == '__main__':
    unittest.main()
