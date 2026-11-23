"""End-to-end offline tests for the v2 GitSkills research pipeline."""
import csv
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from classify import TAXONOMY
from v2_common import features, metadata_level, make_store
from v2_data import deduplicate, inspect_db, enrich_local, audit, sample, annotations, enrich_github
from v2_runtime import predict_row, run, export, status, evaluate, active_sample
from v2_train import assign_groups


def write_rows(path, rows):
    columns=list(rows[0])
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def read_rows(path):
    with open(path,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


class TestGitSkillsV2(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
        self.source=self.p/'repos.csv'
        write_rows(self.source,[
            {'repo_full_name':'alpha/repo','description':'a web app','language':'Python'},
            {'repo_full_name':'Bravo/repo','description':'','language':'TypeScript'},
            {'repo_full_name':'alpha/REPO','description':'web application dashboard','language':''},
            {'repo_full_name':'charlie/repo','description':'a training dataset','language':'Python'},
        ])

    def test_audit_detects_duplicates_and_missingness(self):
        report=self.p/'audit.json'
        audit(SimpleNamespace(input=str(self.source),output=str(report)))
        r=json.loads(report.read_text())
        self.assertEqual(r['rows'],4)
        self.assertEqual(r['unique_nonempty_repositories'],3)
        self.assertEqual(r['duplicate_rows'],1)
        self.assertEqual(r['missing_fields']['description'],1)

    def test_dedupe_merges_and_does_not_modify_input(self):
        out=self.p/'dedup.csv'
        deduplicate(SimpleNamespace(input=str(self.source),output=str(out),report=None))
        rows=read_rows(out)
        self.assertEqual(len(rows),3)
        merged=[r for r in rows if r['repo_full_name'].lower()=='alpha/repo'][0]
        self.assertTrue(merged['description'])
        self.assertEqual(len(read_rows(self.source)),4)

    def test_inspect_db_and_local_artifact_enrichment(self):
        db=self.p/'artifacts.db'
        c=sqlite3.connect(db)
        c.execute('CREATE TABLE artifacts(repo_full_name TEXT,path TEXT,filename TEXT,content TEXT)')
        c.executemany('INSERT INTO artifacts VALUES (?,?,?,?)',[
            ('alpha/repo','.claude/skills/a/SKILL.md','SKILL.md','Instructions for an agent'),
            ('alpha/repo','README.md','README.md','This project is a web app'),
            ('charlie/repo','skills/one/SKILL.md','SKILL.md','Dataset skill')])
        c.commit();c.close()
        schema=self.p/'schema.json'
        inspect_db(SimpleNamespace(db=str(db),output=str(schema),counts=True))
        self.assertIn('artifacts',json.loads(schema.read_text())['tables'])
        input_path=self.p/'dedup.csv'
        deduplicate(SimpleNamespace(input=str(self.source),output=str(input_path),report=None))
        out=self.p/'enriched.csv'
        enrich_local(SimpleNamespace(db=str(db),input=str(input_path),output=str(out),
                                     rebuild_cache=False,include_content=True))
        rows=read_rows(out)
        a=[x for x in rows if x['repo_full_name'].lower()=='alpha/repo'][0]
        self.assertEqual(a['skill_count'],'1')
        self.assertIn('README.md',a['files'])
        self.assertIn('web app',a['readme'])
        self.assertIn('agent',a['skill_excerpt'])
        none=[x for x in rows if x['repo_full_name']=='Bravo/repo'][0]
        self.assertEqual(none['skill_count'],'')

    def test_random_review_sheet_is_blind_and_deterministic(self):
        kw=dict(input=str(self.source),size=2,seed=8)
        a=self.p/'sample_a.csv';b=self.p/'sample_b.csv'
        sample(SimpleNamespace(**kw,output=str(a)))
        sample(SimpleNamespace(**kw,output=str(b)))
        self.assertEqual(a.read_text(),b.read_text())
        self.assertEqual(len(read_rows(a)),2)
        self.assertNotIn('predicted_category',read_rows(a)[0])
        self.assertEqual(read_rows(a)[0]['adjudicated_label'],'')

    def test_annotation_agreement_validation(self):
        source=self.p/'reviews.csv'
        write_rows(source,[
            {'repo_full_name':'a/b','reviewer_1_label':'application','reviewer_2_label':'application','adjudicated_label':'application'},
            {'repo_full_name':'a/c','reviewer_1_label':'dataset','reviewer_2_label':'research','adjudicated_label':'dataset'},
        ])
        output=self.p/'review.json'
        annotations(SimpleNamespace(input=str(source),output=str(output)))
        self.assertEqual(json.loads(output.read_text())['agreement_rate'],.5)

    def test_rule_without_validation_requires_review(self):
        p,attempt=predict_row({'repo_full_name':'o/website','description':'A full stack web application'},None,
                              allow_unvalidated_rules=True)
        self.assertEqual(p['review_required'],'true')
        self.assertFalse(attempt)

    def test_ollama_result_is_not_promoted_to_verified(self):
        row={'repo_full_name':'owner/repo','description':'a tiny custom project'}
        with patch('v2_runtime.ollama_propose',return_value={'category':'application','confidence':.99,'reason':'app','evidence':'description'}):
            p,called=predict_row(row,None,llm_model='fake',call_llm=True)
        self.assertTrue(called)
        self.assertEqual(p['llm_category'],'application')
        self.assertEqual(p['review_required'],'true')
        self.assertEqual(p['processing_status'],'needs_review')

    def test_run_resumes_without_repeated_predictions(self):
        de=self.p/'unique.csv'
        deduplicate(SimpleNamespace(input=str(self.source),output=str(de),report=None))
        store=str(self.p/'predictions.sqlite')
        kwargs=dict(input=str(de),output_store=store,model=None,baseline_only=True,
                    allow_unvalidated_rules=True,ollama_model=None,max_llm_calls=0,
                    checkpoint_every=1,progress_every=10,retry_failed=False)
        run(SimpleNamespace(**kwargs,limit=1))
        run(SimpleNamespace(**kwargs,limit=None))
        con=sqlite3.connect(store)
        self.assertEqual(con.execute('SELECT COUNT(*) FROM predictions').fetchone()[0],3)
        con.close()
        out=self.p/'predictions.csv'
        export(SimpleNamespace(store=store,output=str(out)))
        self.assertEqual(len(read_rows(out)),3)
        run(SimpleNamespace(**kwargs,limit=None))
        self.assertEqual(len(read_rows(out)),3)

    def test_checkpoint_rejects_input_change(self):
        st=str(self.p/'store.sqlite')
        make_store(st,run_info={'test':1}).close()
        with self.assertRaises(ValueError):make_store(st,run_info={'test':2})

    def test_eval_refuses_no_common_gold(self):
        st=str(self.p/'empty.sqlite')
        make_store(st).close()
        gold=self.p/'gold.csv'
        write_rows(gold,[{'repo_full_name':'o/r','adjudicated_label':'application'}])
        with self.assertRaises(ValueError):
            evaluate(SimpleNamespace(store=st,ground_truth=str(gold),label_column='adjudicated_label',
                     split_assignments=None,subset='test',output=str(self.p/'evaluation.json')))

    def test_owner_and_exact_feature_groups(self):
        rows=[{'repo_full_name':'owner/a','description':'webapp'},
              {'repo_full_name':'owner/b','description':'different'},
              {'repo_full_name':'else/a','description':'webapp'}]
        groups=assign_groups(rows)
        self.assertEqual(groups[0],groups[1])
        self.assertEqual(groups[0],groups[2])

    def test_github_enrichment_is_bounded_and_cached(self):
        input_path=self.p/'unique.csv'
        deduplicate(SimpleNamespace(input=str(self.source),output=str(input_path),report=None))
        out=self.p/'github.csv';cache=self.p/'github_cache'
        kw=dict(input=str(input_path),output=str(out),cache_dir=str(cache),max_repos=1,
                pause_seconds=0.0,include_complete=False,retry_failed=False)
        calls=[]
        def fake_api(url,token):
            calls.append(url)
            if url.endswith('/readme'):
                import base64
                return {'encoding':'base64','content':base64.b64encode(b'Project README').decode()}
            if url.endswith('/contents'):
                return [{'name':'README.md'}]
            return {'topics':['tools'],'description':'tool'}
        with patch('v2_data._api_get',side_effect=fake_api):
            enrich_github(SimpleNamespace(**kw))
            first=len(calls)
            enrich_github(SimpleNamespace(**kw))
        self.assertEqual(first,3)
        self.assertEqual(len(calls),6)
        rows=read_rows(out)
        self.assertEqual(sum(bool(r.get('readme')) for r in rows),2)


if __name__=='__main__':unittest.main()
