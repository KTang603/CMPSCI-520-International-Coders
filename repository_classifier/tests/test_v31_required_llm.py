"""Mandatory LLM orchestration: not a silent baseline, model safety, resume."""
import csv
from contextlib import closing
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v3_required_llm import run_required_llm


class RequiredLLMTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.input = self.root / 'repos.csv'
        self.store = self.root / 'predictions.sqlite'
        with self.input.open('w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=['repo_full_name', 'description', 'language'])
            wr.writeheader()
            wr.writerows([
                {'repo_full_name':'example/a','description':'An application web dashboard','language':'Python'},
                {'repo_full_name':'example/b','description':'','language':'Go'},
                {'repo_full_name':'example/c','description':'A plugin extension','language':'JavaScript'},
            ])

    def options(self, **kwargs):
        opts = dict(input=str(self.input), store=str(self.store),
                    ollama_model='test-model:1', trained_model=None,
                    scope='all', max_calls=2, timeout=30,
                    checkpoint_every=1, batch_size=2, progress_every=100,
                    llm_progress_every=100, retry_failed=False)
        opts.update(kwargs)
        return SimpleNamespace(**opts)

    @patch('v3_infer.ollama_propose')
    @patch('v3_infer.check_ollama')
    @patch('v3_required_llm.check_ollama')
    def test_real_llm_stage_required_and_resumes(self, a, b, propose):
        propose.return_value = dict(category='application', confidence=0.6,
                                    evidence='A dashboard', reason='App')
        r1 = run_required_llm(self.options())
        self.assertEqual(r1['newly_completed_this_command'],2)
        self.assertEqual(r1['prediction_records'],3)
        self.assertEqual(r1['ollama_completed'],2)
        r2 = run_required_llm(self.options())
        self.assertEqual(r2['ollama_completed'],3)
        self.assertEqual(r2['newly_completed_this_command'],1)
        self.assertTrue(r2['all_repositories_llm_processed'])
        self.assertEqual(propose.call_count,3)
        with closing(sqlite3.connect(self.store)) as con:
            data = [json.loads(row[0]) for row in con.execute('SELECT payload FROM predictions')]
        self.assertEqual({x['method'] for x in data},{'llm_unvalidated'})
        self.assertTrue(all(x['review_required']=='true' for x in data))

    @patch('v3_infer.ollama_propose',side_effect=RuntimeError('LLM down'))
    @patch('v3_infer.check_ollama')
    @patch('v3_required_llm.check_ollama')
    def test_all_failed_inference_exits_with_error(self, a,b,propose):
        with self.assertRaisesRegex(RuntimeError, 'ZERO successful Ollama'):
            run_required_llm(self.options())
        with closing(sqlite3.connect(self.store)) as con:
            cnt = con.execute("SELECT COUNT(*) FROM llm_attempts WHERE status='failed'").fetchone()[0]
        self.assertEqual(cnt,2)

    @patch('v3_required_llm.check_ollama',side_effect=RuntimeError('Ollama missing'))
    def test_preflight_aborts_before_creating_baseline(self, _):
        with self.assertRaisesRegex(RuntimeError,'Ollama missing'):
            run_required_llm(self.options())
        self.assertFalse(self.store.exists())

    @patch('v3_infer.ollama_propose')
    @patch('v3_infer.check_ollama')
    @patch('v3_required_llm.check_ollama')
    def test_changed_llm_model_rejected(self,a,b,propose):
        propose.return_value = dict(category='application', confidence=0.6,
                                    evidence='description', reason='App')
        run_required_llm(self.options())
        with self.assertRaisesRegex(ValueError,'Checkpoint contains LLM calls'):
            run_required_llm(self.options(ollama_model='different-model:1'))

if __name__=='__main__':
    unittest.main()
