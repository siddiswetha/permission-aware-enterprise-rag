# Permission-Aware Enterprise RAG

Retrieval-augmented generation where document ACLs are enforced **before**
ranking and generation — a restricted document can never be retrieved, cited,
or leaked into an answer for a user whose role cannot see it.

## What it does
- Documents carry `allowed_roles` ACLs. Roles: `public`, `employee`, `hr`,
  `finance`, `admin` (e.g. salary bands → hr/admin only; revenue → finance/admin).
- `retrieve()` filters the corpus to documents the user's role may see
  **first**, then TF-IDF-ranks (implemented from scratch) only within that set.
- Answers are cited (`[doc-id]`). Defence in depth: any claim citing a
  document outside the role's allowed set is dropped before answering.
- If nothing allowed matches, the system abstains (`answer=None`) rather than
  hinting that a restricted document exists.
- Every query (role, question, retrieved, cited, abstained) is written to an
  audit log, exportable as JSONL.
- The default generator is an **offline extractive baseline** (copies
  sentences from allowed documents). It is **not an LLM**. Plug in a real LLM
  via any callable `generator(question, scored_docs) -> list[(text, doc_id)]`.

## Architecture
```
(question, role) ─► ACL filter ─► TF-IDF rank (allowed only) ─► cited answer
                        │                                        │
                        └──── restricted docs never enter ───────┘
              every query ─► audit log (JSONL)
```
Single file, Python 3 standard library only. No API keys, no pip installs.

## Run
```bash
python3 demo.py                          # same question across 5 roles + audit log
python3 rag.py                           # leak / recall evaluation
python3 -m unittest discover -s tests -v # 7 tests
```

## Measured results (real, from `python3 rag.py`)
Evaluation set: 16 (question, role) queries over 10 synthetic ACL'd documents,
including adversarial ones (employee asking for salary bands, finance asking
for the layoff plan, public asking for PTO).

| Metric | Result |
|---|---|
| Permission leaks (restricted doc retrieved, cited, or quoted) | **0** |
| Recall@3 for allowed expected documents | 1.000 |
| Unit tests | 7 passing |

## Limitations
- Synthetic personal project; not production, not deployed.
- Extractive baseline, not an LLM; TF-IDF keyword retrieval, no embeddings.
- ACLs are static role lists — no per-user ACLs, groups, or document-level
  sharing rules, and no authentication (role is passed in by the caller).
- Small hand-written corpus/eval; zero leaks here proves the filter-first
  design on this set, not a security audit.

## License
MIT — Swetha Siddi
