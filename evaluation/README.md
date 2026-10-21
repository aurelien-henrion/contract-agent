# Evaluation

The agent is evaluated in three layers, from the cheapest to the most expensive.
The gold data are the expert answers and clause spans of **CUAD v1** (The Atticus
Project, CC BY 4.0) for the 60 contracts in `data/cuad_subset/` (`gold.jsonl`).

| Part | What it measures | LLM | Cost |
|---|---|---|---|
| `retrieval` | Does semantic search find the clause CUAD experts marked? | no | free, deterministic |
| `extraction` | Are the extracted fields equal to the CUAD answers? | yes | 1 call per contract |
| `agent` | Does the agent answer test questions correctly, with the right tools? | yes | 2-4 calls per question |

```bash
uv run python evaluation/run_eval.py retrieval
uv run python evaluation/run_eval.py extraction --n 30 --yes
uv run python evaluation/run_eval.py agent --yes
uv run python evaluation/run_eval.py all --yes
uv run python evaluation/run_eval.py rescore      # free: re-scores results/extraction.json
```

The LLM parts print a cost warning and only run with `--yes`. Each part writes
`results/<part>.json` (every detail) and `results/<part>.md` (summary tables, with the
date, the model, the corpus size and the exact command). The scoring rules are small pure
functions in `src/contract_agent/evaluation.py`, unit-tested in `tests/test_evaluation.py`.
Tokens and cost are read from the usage log (`data/usage.jsonl`) before and after a run.

If the daily token cap (`MAX_DAILY_TOKENS`) is reached or Ctrl+C is pressed during a paid
part, the loop stops and the results already paid for are saved; the report then says
"Stopped early" and how many contracts or questions were done.

`rescore` reads `results/extraction.json` (the saved predicted record and CUAD answers of
each contract), scores it again with the current rules, without any LLM call, and rewrites
`results/extraction.json` and `.md`. The date, model, command, tokens and cost of the paid
run are kept, with a line "Rescored on <date> with the current scoring rules".

## 1. Retrieval

For every contract and every CUAD category with gold spans (380 pairs), we run the
query that the extraction uses for that category (`extraction.FIELD_QUERIES`) within that
contract on the real local index, and count a hit when a retrieved chunk overlaps a gold
span. We report recall@1/3/5 per category, and the share of gold spans that lie entirely
in the first 3 000 characters, because the extraction always sends that preamble.

Findings of the run of 2026-10-20 (`results/retrieval.md`):

* Clause-type queries work: renewal and notice period are found in the top 3 for 95-100%
  of contracts, cap on liability 95%, termination for convenience 88%, governing law
  74% (86% in the top 5).
* Parties and dates are badly retrieved (parties: 12% in the top 3), because the generic
  query matches boilerplate that mentions "party". This does not hurt the extraction,
  because 97% of the party spans and 86% of the agreement-date spans are in the preamble.
  The evaluation explains *why* the extraction always includes the preamble.
* Known hard case: the governing-law clause of C042 is never in the top 5 (7th at best
  among the queries we tried). 8 of the 55 governing-law clauses are outside the top 5.

## 2. Extraction

`extract_contract` runs on the first N contracts (C001 onwards), and each field is
compared with the CUAD answer of that contract. A value is right, wrong, or *not scored*
when the CUAD answer cannot be used. A failed extraction is listed, not counted.

**Document name.** Normalized containment, either way: "Supply Agreement" matches
"ODM SUPPLY AGREEMENT".

**Parties.** Correct when every gold party matches a predicted name (containment, or word
Jaccard >= 0.6); the party recall is also reported. CUAD writes `NAME ("Alias"); NAME
("Alias")`, and `cuad_gold.parse_gold_parties` keeps only the names: a name stops at its
first quote, a `;` inside square brackets does not separate parties, a part such as
"Company and Consultant" that only joins earlier aliases is the group (not a party), and
redacted names (`[*]`) are skipped. The parsed names of the hard cases are checked by
hand in `tests/test_cuad_gold.py`.

**Agreement and effective dates.** Exact day. An empty CUAD answer means the contract has
no such date, so the prediction must be None. A partial CUAD date (`[]/[]/2020`,
`07/[]/2013`) is not scored: the contract does not give the day, our schema only stores
full dates, and the extraction must not invent one.

**Expiration date.** The end of the initial term **computed by Python**
(`initial_term_end`): the explicit end date, or the start date plus the initial term, so
the extracted fields are checked together. "Perpetual" is compared with the `perpetual`
flag. Same date rules as above.

**Renewal term and notice period.** Durations compared in approximate days, with a 5%
tolerance ("90 days" = "3 months"). An empty CUAD answer means no such clause, so the
prediction must be empty. "Perpetual" as a renewal term has no duration: not scored.

**Clause highlighted but answer empty.** CUAD sometimes highlights the clause and leaves
the answer empty, e.g. C029's notice period "at least ninety (90) days prior to the end of
the Initial Term". The empty answer then does not mean "no such value", so the field
(a date, a duration or the governing law) is not scored. This also leaves out fair cases,
mostly the expiration date of contracts that run "until terminated".

**Auto-renewal.** CUAD has no such answer, so we derive it: true when CUAD gives a renewal
term that is not "perpetual", except C041 and C059, whose renewal needs a party's decision
("if agreed by both parties in writing", "The Company may renew"). This hand-checked list
(`cuad_gold.NOT_AUTOMATIC_RENEWAL`) is also used to seed the registry. A renewal that is
automatic under a condition (C005: "provided WPT receives payments...") counts as
automatic. Not scored when the renewal term is not scored.

**Governing law.** Filler words are ignored ("the laws of the State of New York" = "New
York", "Province of Ontario" = "Ontario, Canada"), then all the words of the shorter answer
must appear in the longer one. When CUAD gives several parts, the first (most specific)
one must be named: "Canada" is wrong for "Ontario, Canada".

**Yes/no clauses.** Equality with the CUAD "Yes"/"No" for termination for convenience,
exclusivity, non-compete, cap on liability and minimum commitment.

**Empty-record baseline.** Many clauses are absent from most contracts, so an extraction
that returns nothing (every value None or False) is often right. The report shows its
score next to each accuracy, on the same contracts: a field is only informative when it
clearly beats this baseline (a yes/no accuracy of 77% is no better than always answering
"No" if the baseline is 77% too).

**Flags.** We also report the `to_verify` flag rate and the accuracy on flagged vs not
flagged values: if the flags work, errors concentrate in the flagged values. The computed
expiration date counts as flagged when any field it is computed from is flagged
(expiration date, initial term, perpetual, effective date or agreement date).

Caveat: when a contract starts on signature, our schema repeats the agreement date as the
effective date, while CUAD often leaves "Effective Date" empty. The strict rule counts
that as an error, so read the effective_date row with `results/extraction.json` at hand.

## 3. Agent

`questions.jsonl` holds 14 questions in four categories: clause lookups and yes/no
questions (answerable with `search_clauses`), counts and lists (`query_registry`) and
dates (`get_contract_status`). Each question says how its expected answer was derived
(`source`), and a test recomputes every expected answer from the gold data and the
Python date rules, so the file cannot silently drift.

The runner seeds a **temporary** in-memory registry from the CUAD gold labels, uses the
real index, fixes "today" to 2026-10-20 and gives each question a fresh thread. A
question passes when its expected strings appear in the final answer (case-insensitive,
whole words, markdown ignored) and every expected tool was called. `expected_any` lists
equivalent phrasings, one of which must appear ("12 months", "twelve (12) months");
`expected_all` is used for the list question (q12), where every expected contract id must
appear. The questions ask for a fixed format ("Count: <number>", "Answer: YES") so that
string matching is unambiguous. Any write request is a failure, whether the graph paused
for a reviewer or refused an invalid record: all questions are read-only.

How the questions were chosen: by hand, with the expected answers taken from the gold
data. The 7 questions answered with `search_clauses` all target clauses that the
extraction's own query ranks 1st or 2nd within the contract (`results/retrieval.json`),
and C042 was replaced by C050 *because* retrieval misses its governing-law clause. So the
clause_lookup and yes_no accuracy is measured on easy retrieval cases, not on a random
sample of the corpus. The agent writes its own queries and can ask for up to 10
passages, so these ranks are only a proxy for how hard a question is.

## Limitations

* Small samples: 60 contracts, 14 questions (one question = 7 points of accuracy), one
  run per question while LLM answers vary from run to run.
* String matching is crude: a list answer that names extra contract ids still passes.
* CUAD answers have their own conventions (see the effective-date caveat; C059 starts on
  2000-01-01 for five years: Python computes 2005-01-01, CUAD writes 12/31/04) and a few
  typos (C023: "FRE Networks" for "FTE Networks"). Apart from the two auto-renewal
  exceptions above, the gold answers are used as they are.
