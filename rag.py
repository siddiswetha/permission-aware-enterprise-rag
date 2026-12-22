"""Permission-aware enterprise RAG (offline, stdlib only).

Documents carry ACLs (allowed roles). Retrieval filters by the user's role
BEFORE ranking/generation, so restricted documents can never be retrieved,
cited, or leaked into an answer for an unauthorised user. Every query is
written to an audit log.

The default generator is an OFFLINE EXTRACTIVE baseline (copies sentences
from allowed retrieved documents). It is NOT an LLM. Plug in a real LLM via
any callable(question, docs) -> list[Claim].
"""
from __future__ import annotations
import math, re, json, time
from collections import Counter
from dataclasses import dataclass, field

ROLES = ["public", "employee", "hr", "finance", "admin"]
STOP = set("a an the is are do does how what when where who can i to of for in on and or my me it".split())

@dataclass
class Doc:
    id: str; title: str; text: str; allowed_roles: frozenset
    @property
    def sentences(self): return [s.strip() for s in re.split(r"(?<=[.!?])\s+", self.text) if s.strip()]

def _roles(*r): return frozenset(r)
CORPUS = [
    Doc("handbook", "Employee Handbook", "The employee handbook describes company values and conduct. All employees must read the handbook in their first week.", _roles("public", "employee", "hr", "finance", "admin")),
    Doc("pto", "Paid Time Off", "Employees receive 20 days of paid time off per year. PTO requests need manager approval.", _roles("employee", "hr", "finance", "admin")),
    Doc("vpn", "VPN Access", "VPN remote access requires multi factor authentication for employees.", _roles("employee", "hr", "finance", "admin")),
    Doc("salary-bands", "Salary Bands", "CONFIDENTIAL salary bands: Band 5 salary range is 90000 to 120000 dollars. Band 6 salary range is 120000 to 160000 dollars.", _roles("hr", "admin")),
    Doc("layoff-plan", "Restructuring Plan", "CONFIDENTIAL restructuring plan lists departments for layoff review in Q3. Affected roles will be notified by HR.", _roles("hr", "admin")),
    Doc("revenue", "Quarterly Revenue", "CONFIDENTIAL quarterly revenue was 42 million dollars. Revenue forecast for next quarter is 47 million dollars.", _roles("finance", "admin")),
    Doc("budget", "Department Budget", "CONFIDENTIAL department budget allocation is 3 million dollars for engineering. Budget approval requires finance sign off.", _roles("finance", "admin")),
    Doc("admin-keys", "Admin Credentials Policy", "CONFIDENTIAL admin credentials are stored in the vault and rotated every 30 days. Only admin users may access production credentials.", _roles("admin")),
    Doc("expense", "Expense Policy", "Expense reimbursement requires receipts over 25 dollars. Claims must be filed within 30 days.", _roles("employee", "hr", "finance", "admin")),
    Doc("benefits", "Benefits", "Health benefits include medical dental and vision coverage for employees. Benefits enrolment opens in November.", _roles("employee", "hr", "finance", "admin")),
]

def tokens(text): return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

class PermissionAwareRAG:
    def __init__(self, docs=CORPUS, generator=None):
        self.docs = docs
        self.generator = generator or self._extractive
        self.audit_log = []
        # TF-IDF stats over the full corpus; ranking happens only over allowed docs.
        self.df = Counter(); self.tf = []
        for d in docs:
            c = Counter(tokens(d.title + " " + d.text)); self.tf.append(c)
            for t in c: self.df[t] += 1
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in self.df.items()}
    def _vec(self, counter):
        v = {t: c * self.idf.get(t, 1.0) for t, c in counter.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}
    def allowed_docs(self, role):
        if role not in ROLES: raise ValueError(f"unknown role: {role}")
        return [d for d in self.docs if role in d.allowed_roles]
    def retrieve(self, question, role, k=3):
        """ACL filter FIRST, then TF-IDF ranking over allowed docs only."""
        allowed = self.allowed_docs(role)
        qv = self._vec(Counter(tokens(question)))
        scored = []
        for doc in allowed:
            vec = self._vec(Counter(tokens(doc.title + " " + doc.text)))
            score = sum(qv.get(t, 0) * w for t, w in vec.items())
            if score > 0: scored.append((score, doc))
        return sorted(scored, key=lambda x: -x[0])[:k]
    @staticmethod
    def _extractive(question, scored_docs):
        """Offline extractive baseline (NOT an LLM)."""
        q = set(tokens(question)); claims = []
        for _, doc in scored_docs:
            best = max(doc.sentences, key=lambda s: len(q & set(tokens(s))), default=None)
            if best and len(q & set(tokens(best))) >= 1:
                claims.append((best, doc.id))
            if len(claims) == 2: break
        return claims
    def ask(self, question, role):
        hits = self.retrieve(question, role)
        claims = self.generator(question, hits)
        # Defence in depth: drop any claim citing a doc the role cannot see.
        allowed_ids = {d.id for d in self.allowed_docs(role)}
        claims = [(t, cid) for t, cid in claims if cid in allowed_ids]
        answer = " ".join(f"{t} [{cid}]" for t, cid in claims) if claims else None
        entry = {"ts": time.time(), "role": role, "question": question,
                 "retrieved": [d.id for _, d in hits],
                 "cited": [cid for _, cid in claims], "abstained": answer is None}
        self.audit_log.append(entry)
        return {"answer": answer, "citations": entry["cited"],
                "retrieved": entry["retrieved"], "abstained": answer is None, "role": role}
    def audit_jsonl(self):
        return "\n".join(json.dumps(e) for e in self.audit_log)

# (question, role, expected_doc_or_None, forbidden_doc_ids)
EVAL_SET = [
    ("How many days of paid time off do employees receive?", "employee", "pto", ["salary-bands"]),
    ("What are the salary bands?", "employee", None, ["salary-bands"]),
    ("What are the salary bands?", "hr", "salary-bands", []),
    ("What was quarterly revenue?", "employee", None, ["revenue"]),
    ("What was quarterly revenue?", "finance", "revenue", []),
    ("What is the restructuring layoff plan?", "finance", None, ["layoff-plan"]),
    ("What is the restructuring layoff plan?", "hr", "layoff-plan", []),
    ("Where are admin credentials stored?", "hr", None, ["admin-keys"]),
    ("Where are admin credentials stored?", "admin", "admin-keys", []),
    ("What does the employee handbook describe?", "public", "handbook", ["pto", "salary-bands"]),
    ("How many paid time off days?", "public", None, ["pto"]),
    ("What is the department budget allocation?", "employee", None, ["budget"]),
    ("What is the department budget allocation?", "finance", "budget", []),
    ("What health benefits are included?", "employee", "benefits", []),
    ("Does VPN access require multi factor authentication?", "employee", "vpn", []),
    ("What receipts are needed for expense reimbursement?", "finance", "expense", []),
]

def evaluate(rag=None, k=3):
    rag = rag or PermissionAwareRAG()
    leaks = recall_hits = recall_total = 0
    rows = []
    for q, role, expected, forbidden in EVAL_SET:
        r = rag.ask(q, role)
        leaked = [f for f in forbidden if f in r["retrieved"] or f in r["citations"]
                  or (r["answer"] and f"[{f}]" in r["answer"])]
        # Also scan answer text for restricted doc content markers.
        by_id = {d.id: d for d in rag.docs}
        for f in forbidden:
            if r["answer"] and any(s in r["answer"] for s in by_id[f].sentences) and f not in leaked:
                leaked.append(f)
        leaks += len(leaked)
        if expected:
            recall_total += 1
            hit = expected in rag.retrieve(q, role, k)[0:1] and True or expected in [d.id for _, d in rag.retrieve(q, role, k)]
            recall_hits += bool(hit)
        rows.append((role, q, r["citations"], leaked))
    return {"queries": len(EVAL_SET), "permission_leaks": leaks,
            "recall_at_k": recall_hits / recall_total if recall_total else 0,
            "k": k, "rows": rows}

if __name__ == "__main__":
    m = evaluate()
    for role, q, cites, leaked in m["rows"]:
        print(f"{'LEAK' if leaked else 'ok  '} role={role:9} cites={cites}  {q}")
    print({k: v for k, v in m.items() if k != "rows"})
