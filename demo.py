"""Demo: same question, different roles — restricted docs never surface."""
from rag import PermissionAwareRAG, evaluate

rag = PermissionAwareRAG()
for role in ["employee", "hr", "finance", "admin", "public"]:
    r = rag.ask("What are the salary bands and quarterly revenue?", role)
    print(f"{role:9} retrieved={r['retrieved']} answer={r['answer']}")

print("\nAudit log (JSONL):")
print(rag.audit_jsonl())
m = evaluate(PermissionAwareRAG())
print("\nEval:", {k: v for k, v in m.items() if k != "rows"})
