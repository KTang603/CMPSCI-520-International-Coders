import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from classify import rule_classify, normalize_name


class ClassifierTests(unittest.TestCase):
    def test_core_repos(self):
        cases = {
          "library_framework": "An open source Python library and SDK for working with GitHub APIs",
          "dataset": "A labeled dataset and corpus of GitHub issues",
          "template_scaffold": "Starter template and boilerplate for React applications",
          "catalog_collection": "A curated catalog and awesome list of open source tools",
          "infrastructure_config": "Terraform infrastructure as code deployment modules",
          "developer_tool": "CLI linter and formatter for Python source code",
          "plugin_extension": "A VSCode extension and plugin for editors",
          "agent_skill_collection": "Collection of reusable AI agent skills and SKILL.md files",
          "research": "Research paper replication study with reproducible experiments",
          "education_tutorial": "Tutorials and coursework with lectures and homework assignments",
          "personal_portfolio": "My personal portfolio website and resume",
        }
        for category, desc in cases.items():
            with self.subTest(category=category):
                result = rule_classify({"repo_full_name": "test/sample", "description": desc})
                self.assertEqual(result["predicted_category"], category, result)

    def test_ambiguous_abstains(self):
        self.assertEqual(rule_classify({"repo_full_name": "x/a", "description": ""})["predicted_category"], "unknown")
        self.assertEqual(rule_classify({"repo_full_name": "x/a", "description": "cool stuff"})["predicted_category"], "unknown")

    def test_validated_github_url(self):
        self.assertEqual(normalize_name("https://github.com/a/b.git"), "a/b")
        for v in ["https://other.com/a/b", "http://github.com/a/b", "https://github.com/a/b/issues", "a/b/c"]:
            with self.assertRaises(ValueError): normalize_name(v)

class MoreClassifierTests(unittest.TestCase):
    def test_preserves_category_and_labels_not_assumed(self):
        r=rule_classify({'repo_full_name':'foo/starter', 'description':'React starter template with boilerplate', 'category':'research'})
        self.assertEqual(r['predicted_category'], 'template_scaffold')

    def test_empty_description_is_not_certain(self):
        result=rule_classify({'repo_full_name':'user/bot', 'description':'', 'metadata_fetched':'1'})
        self.assertEqual(result['needs_review'],'true')
