"""Integration tests: v3 full-coverage records, safe resume, GitHub cache, Ollama abstention."""
import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from v3_github import fetch, join, open_cache
from v3_infer import seed, resolve, status, export


def rows_to_csv(path, rows):
    with open(path,'w',newline='',encoding='utf-8') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def read_csv(path):
    with open(path,newline='',encoding='utf-8') as fh:return list(csv.DictReader(fh))


class V3(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        self.root=Path(td.name);self.input=self.root/'input.csv';self.store=self.root/'pred.sqlite'
        rows_to_csv(self.input,[
            {'repo_full_name':'a/webapp','description':'A website dashboard web application','language':'TypeScript'},
            {'repo_full_name':'b/research','description':'Benchmark evaluation experiments for scientific paper','language':'Python'},
            {'repo_full_name':'c/name','description':'','language':'Python'},
            {'repo_full_name':'d/other','description':'Unknown custom program of unspecified purpose','language':'Go'}])

    def _seed(self):
        seed(SimpleNamespace(input=str(self.input),store=str(self.store),model=None,
                             batch_size=2,checkpoint_every=1,progress_every=999,limit=None))

    def test_seed_resumes_and_keeps_all_rows(self):
        self._seed();self._seed()
        con=sqlite3.connect(self.store)
        data=[json.loads(r[0]) for r in con.execute('SELECT payload FROM predictions')]
        self.assertEqual(len(data),4)
        self.assertTrue(all(r['processing_status'] in ('needs_review','insufficient_evidence') for r in data))
        con.close()
        output=self.root/'export.csv'
        export(SimpleNamespace(store=str(self.store),output=str(output)))
        self.assertEqual(len(read_csv(output)),4)

    @patch('v3_infer.ollama_propose')
    def test_llm_resumes_budget_without_repeating(self, mock):
        self._seed()
        mock.return_value={'category':'application','confidence':0.97,'evidence':'metadata','reason':'reason'}
        opts=dict(input=str(self.input),store=str(self.store),model='mock-model',max_calls=1,
                  timeout=60,checkpoint_every=1,progress_every=999,retry_failed=False,
                  allow_name_only=False,review_auto=False,skip_preflight=True)
        resolve(SimpleNamespace(**opts));resolve(SimpleNamespace(**opts))
        self.assertEqual(mock.call_count,2)
        con=sqlite3.connect(self.store)
        self.assertEqual(con.execute('SELECT COUNT(*) FROM llm_attempts').fetchone()[0],2)
        self.assertEqual(con.execute('SELECT COUNT(*) FROM predictions').fetchone()[0],4)
        con.close()

    @patch('v3_infer.ollama_propose')
    def test_unknown_overrides_unvalidated_rule_not_truth(self, mock):
        self._seed()
        mock.return_value={'category':'unknown','confidence':0.02,'evidence':'','reason':'not enough evidence'}
        opts=dict(input=str(self.input),store=str(self.store),model='mock-model',max_calls=1,
                  timeout=60,checkpoint_every=1,progress_every=999,retry_failed=False,
                  allow_name_only=False,review_auto=False,skip_preflight=True)
        resolve(SimpleNamespace(**opts))
        con=sqlite3.connect(self.store)
        p=json.loads(con.execute("SELECT payload FROM predictions WHERE repo_full_name='a/webapp'").fetchone()[0])
        self.assertEqual(p['primary_category'],'unknown')
        self.assertEqual(p['processing_status'],'insufficient_evidence')
        self.assertTrue(p['rule_category']!='')
        con.close()

    @patch('v3_github.fetch_one')
    def test_github_cache_join_and_resume(self, mock):
        def answer(repo, *args, **kwargs):
            return {'status':'ok','readme':'A README ' + repo,'root_files':'pyproject.toml','topics':'python','description':'described'}
        mock.side_effect=answer
        cache=str(self.root/'github.sqlite')
        opts=dict(input=str(self.input),cache=cache,max_repos=2,priority='input',seed=42,
                  workers=1,pause_seconds=0,max_rate_wait=0,retry_failed=False,
                  include_complete=False,skip_readme=False,skip_root=False,progress_every=100)
        fetch(SimpleNamespace(**opts));fetch(SimpleNamespace(**opts))
        self.assertEqual(mock.call_count,4)
        joined=self.root/'joined.csv'
        join(SimpleNamespace(input=str(self.input),cache=cache,output=str(joined)))
        rows=read_csv(joined)
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[0]['readme'],'A README a/webapp')
        self.assertEqual(rows[-1]['github_status'],'ok')

    def test_seed_rejects_reusing_store_with_different_input(self):
        self._seed()
        with open(self.input,'a') as fh:fh.write('z/new,a,Python\n')
        with self.assertRaises(ValueError):self._seed()

if __name__=='__main__':unittest.main()
