# Agent evaluation

- Date: 2026-10-21
- Command: `uv run python evaluation/run_eval.py agent --yes`
- Model: azure_openai:gpt-5-mini
- Corpus: 60 CUAD contracts; registry: temporary copy seeded from the CUAD gold labels; today fixed to 2026-10-20
- Questions: 14 (evaluation/questions.jsonl)

| Id | Category | Answer | Tools | Tools called | Error |
|---|---|---|---|---|---|
| q01 | clause_lookup | ok | ok | search_clauses |  |
| q02 | clause_lookup | ok | ok | search_clauses |  |
| q03 | clause_lookup | ok | ok | search_clauses |  |
| q04 | clause_lookup | ok | ok | search_clauses |  |
| q05 | clause_lookup | ok | ok | search_clauses |  |
| q06 | yes_no | ok | ok | search_clauses |  |
| q07 | yes_no | ok | ok | search_clauses |  |
| q08 | yes_no | ok | ok | search_clauses, search_clauses |  |
| q09 | registry | ok | ok | query_registry, search_clauses, search_clauses, search_clauses, search_clauses, search_clauses, search_clauses, search_clauses, search_clauses |  |
| q10 | registry | ok | ok | query_registry, search_clauses |  |
| q11 | registry | ok | ok | query_registry, search_clauses, search_clauses, search_clauses, search_clauses |  |
| q12 | registry | ok | ok | query_registry, search_clauses, search_clauses, search_clauses |  |
| q13 | date | ok | ok | get_contract_status, search_clauses |  |
| q14 | date | ok | ok | get_contract_status |  |

| Category | Questions | Answer correct | Right tools | Both |
|---|---:|---:|---:|---:|
| clause_lookup | 5 | 100% | 100% | 100% |
| date | 2 | 100% | 100% | 100% |
| registry | 4 | 100% | 100% | 100% |
| yes_no | 3 | 100% | 100% | 100% |
| **Overall** | 14 | 100% | 100% | 100% |

- Average tool calls per question: 2.29
- Errors: 0 (of which unexpected write requests: 0)
- LLM usage: 36 calls, 88,912 input + 14,737 output tokens, cost $0.0517
