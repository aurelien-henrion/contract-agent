# Extraction evaluation

- Date: 2026-10-21
- Command: `uv run python evaluation/run_eval.py extraction --n 30 --yes`
- Model: azure_openai:gpt-5-mini
- Corpus: 60 CUAD contracts; evaluated on 30 (C001 to C030)
- Gold: CUAD expert answers (see evaluation/README.md for the matching rules)
- Rescored on 2026-10-21 with the current scoring rules (`uv run python evaluation/run_eval.py rescore`, no LLM call)

| Field | Scored | Accuracy | Empty-record baseline |
|---|---:|---:|---:|
| document_name | 30 | 100% | 0% |
| parties | 30 | 90% | 0% |
| agreement_date | 27 | 93% | 4% |
| effective_date | 26 | 69% | 31% |
| expiration_date | 20 | 70% | 15% |
| renewal_term | 29 | 100% | 69% |
| notice_period_to_terminate_renewal | 29 | 90% | 79% |
| auto_renewal | 30 | 100% | 70% |
| governing_law | 30 | 93% | 7% |
| termination_for_convenience | 30 | 77% | 77% |
| exclusivity | 30 | 87% | 70% |
| non_compete | 30 | 90% | 67% |
| cap_on_liability | 30 | 90% | 67% |
| minimum_commitment | 30 | 83% | 77% |
| **All fields** | 401 | 88% | 46% |

- Empty-record baseline: the score of an extraction that returns nothing (every value None or False), which is right whenever CUAD says the clause is absent
- Party recall (gold parties found): 95%
- Flag rate (`to_verify`): 8% of scored values
- Accuracy on values NOT flagged: 91%; on flagged values: 62% (34 values)
- Average context sent: 13827 characters; contracts sent in full: 23%
- Failed extractions: 0
- LLM usage: 30 calls, 115,769 input + 105,581 output tokens, cost $0.2401
