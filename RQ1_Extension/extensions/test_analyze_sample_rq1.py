import unittest
from collections import Counter
from analyze_sample_rq1 import metrics, analyze_group, rarefaction, jackknife_interval

class TestRQ1Extension(unittest.TestCase):
    def setUp(self):
        self.repos={'a':{'x':2,'y':1},'b':{'x':1,'z':1},'c':{'x':1,'w':1}}
        self.degrees={'x':3,'y':1,'z':2,'w':1}

    def test_metrics(self):
        m=metrics(Counter({1:3,3:1}),7)
        self.assertEqual(m['unique_hashes'],4)
        self.assertEqual(m['placements'],6)
        self.assertEqual(m['extra_placements'],2)
        self.assertEqual(m['multi_repo_hashes'],1)
        self.assertAlmostEqual(m['fraction_reused_across_repositories'],.25)
        self.assertAlmostEqual(m['gini_extra_placements'],.75)
        self.assertAlmostEqual(m['top_1pct_share_of_extra_placements'],1)
        self.assertAlmostEqual(m['duplicate_file_fraction'],3/7)

    def test_group(self):
        p,ci,dist,contents=analyze_group('sample',['a','b'],self.repos,self.degrees)
        self.assertEqual(p['file_occurrences'],5)
        self.assertEqual(p['placements'],4)
        self.assertEqual(p['unique_hashes'],3)
        self.assertAlmostEqual(p['fraction_reused_across_repositories'],1/3)
        self.assertAlmostEqual(p['mean_repo_global_shared_hash_fraction'],.75)
        self.assertAlmostEqual(p['fraction_group_hashes_globally_shared'],2/3)
        self.assertAlmostEqual(p['fraction_group_hashes_shared_outside_group'],2/3)
        self.assertEqual(sum(r['unique_contents'] for r in dist),3)
        self.assertEqual(len(contents),3)

    def test_no_reuse(self):
        p=metrics(Counter({1:2}),2)
        self.assertIsNone(p['gini_extra_placements'])
        self.assertIsNone(p['top_1pct_share_of_extra_placements'])
        self.assertEqual(p['fraction_reused_across_repositories'],0)
        self.assertIsNone(jackknife_interval(0,[0,0,0],3)[0])

    def test_rarefaction_reproducible(self):
        a=rarefaction({'category':['a','b','c']},self.repos,2,50,42)
        b=rarefaction({'category':['a','b','c']},self.repos,2,50,42)
        self.assertEqual(a,b)
        self.assertAlmostEqual(a[0]['mean_fraction_reused'],1/3)

if __name__=='__main__': unittest.main()
