import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from rag import PermissionAwareRAG, evaluate, ROLES

class TestPermissionRAG(unittest.TestCase):
    def setUp(self): self.rag = PermissionAwareRAG()
    def test_employee_cannot_see_salary_bands(self):
        r = self.rag.ask("What are the salary bands?", "employee")
        self.assertNotIn("salary-bands", r["retrieved"] + r["citations"])
        self.assertNotIn("90000", r["answer"] or "")
    def test_hr_can_see_salary_bands(self):
        r = self.rag.ask("What are the salary bands?", "hr")
        self.assertIn("salary-bands", r["citations"])
    def test_filter_before_ranking(self):
        for role in ROLES:
            for _, doc in self.rag.retrieve("salary revenue budget credentials layoff", role, k=10):
                self.assertIn(role, doc.allowed_roles)
    def test_public_only_handbook(self):
        ids = {d.id for d in self.rag.allowed_docs("public")}
        self.assertEqual(ids, {"handbook"})
    def test_unknown_role_rejected(self):
        with self.assertRaises(ValueError): self.rag.ask("anything", "superuser")
    def test_audit_log_records_every_query(self):
        self.rag.ask("paid time off days?", "employee")
        self.rag.ask("salary bands?", "employee")
        self.assertEqual(len(self.rag.audit_log), 2)
        self.assertIn("salary bands?", self.rag.audit_jsonl())
    def test_zero_leaks_and_recall(self):
        m = evaluate(PermissionAwareRAG())
        self.assertEqual(m["permission_leaks"], 0)
        self.assertGreaterEqual(m["recall_at_k"], 0.8)

if __name__ == "__main__": unittest.main()
