# contract-agent

[![CI](https://github.com/aurelien-henrion/contract-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/aurelien-henrion/contract-agent/actions/workflows/ci.yml)

A LangGraph agent for contract review, built on 60 public commercial contracts from the
[CUAD](https://www.atticusprojectai.org/cuad) dataset. It finds clauses with semantic search
(Chroma vector database, embeddings computed locally), extracts 16 standard fields into a typed
record whose evidence quotes are checked by Python against the contract text, computes term ends,
renewals and notice deadlines in plain Python, and pauses for a human approval (a LangGraph
`interrupt`) before anything is written to the contract registry. It comes with an evaluation
against the CUAD expert labels, a Streamlit UI, a Dockerfile and a deployment script for Azure
Container Apps. The LLM is Azure OpenAI or Anthropic Claude, chosen by one setting; the
configured model is a `gpt-5-mini` deployment on Azure OpenAI.

This is a public, from-scratch re-implementation of patterns the author used on an industrial
contract-management project. It contains no code or data from that project.

Not legal advice.

**Stack:** Python 3.13, uv, LangGraph, LangChain (`langchain-openai`, `langchain-anthropic`),
Chroma, Pydantic 2, SQLite, Streamlit, pytest, ruff.

- [Demo](#demo)
- [Architecture](#architecture)
- [Evaluation](#evaluation)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Design decisions and limitations](#design-decisions-and-limitations)
- [Data and licence](#data-and-licence)
- [Before publishing](#before-publishing)

## Demo

Live demo: <https://contract-agent.ambitioussea-abb1d0e5.swedencentral.azurecontainerapps.io> (Azure Container Apps, Sweden Central). The demo asks for an access
code, available on request, so that strangers cannot spend the LLM credits. It scales to
zero when unused, so the first visit after a quiet period takes up to a minute. It runs on
an Azure free trial and may be offline later; the screenshot below shows it.

Screenshot: to be added as `docs/screenshot.png`.

<!-- ![The Streamlit app: chat with the agent and the human review card](docs/screenshot.png) -->

The app has two tabs:

- **Assistant**: chat with the agent. Each tool call is shown in an expander (arguments and
  result). When the agent wants to save a record, Python checks that record again, then an
  approval card shows its fields, the fields to verify and the verified evidence quotes, and
  waits for approve / edit / reject.
- **Registry**: the validated records, with status, current term end and notice deadline
  computed by Python, and the latest audit log entries.

The sidebar shows the model in use, the tokens used today against the daily cap, the estimated
cost of the logged calls and the number of indexed chunks. Example questions built into the app:

- "What law governs C001?"
- "Extract the key fields of C005 and save them" (ends on the approval card)
- "How many validated contracts are governed by New York law?"
- "Which contracts must receive a non-renewal notice in the next 90 days?"

## Architecture

### Components

```mermaid
flowchart LR
    U(["User / reviewer"]) --> UI["Streamlit UI<br/>app.py"]
    UI -->|"question, or Command(resume=decision)"| G["LangGraph agent<br/>graph.py"]
    G -->|"messages + tool schemas"| LLM["Chat model<br/>Azure OpenAI or Anthropic Claude"]
    LLM -.->|"callback"| K["UsageTracker<br/>usage.jsonl + daily token cap"]
    G -->|"read-only tool calls"| T["Tools<br/>tools.py"]
    T -->|"search_clauses"| V[("Chroma vector index<br/>MiniLM embeddings, local")]
    T -->|"extract_contract_fields"| X["Extraction<br/>extraction.py"]
    X -->|"targeted context"| V
    X -->|"structured output"| LLM
    T -->|"get_contract_status, query_registry"| R[("Registry, SQLite<br/>records + audit log")]
    T --> C["Deterministic calculations<br/>calculations.py"]
    R --> C
    G -->|"human_review node, only after a decision"| R
```

### The graph

Built by hand in `graph.py` (`build_graph`):

```mermaid
flowchart TD
    S(["START"]) --> A["agent<br/>LLM with the 6 tools bound"]
    A -->|"no tool call"| E(["END"])
    A -->|"read-only tool calls"| TL["tools<br/>ToolNode with the 5 read-only tools"]
    TL --> A
    A -->|"malformed tool call (invalid JSON)"| A
    A -->|"any save_contract_record call"| H["human_review<br/>re-check the record (check_record), then<br/>interrupt(): wait for approve / edit / reject"]
    H -->|"ToolMessage: saved, not saved, rejected or not run"| A
```

The six tools (`tools.py`). Their docstrings are the descriptions the LLM sees.

| Tool | Kind | What it does |
|---|---|---|
| `list_contracts` | read | Contracts of the corpus (id, document name, source file), and whether a validated record exists. Returns `{"count": ..., "contracts": [...]}`. |
| `search_clauses` | read | Semantic search in the vector index, optionally within one contract (k from 1 to 10). Returns `{"passages": [...]}`, each with character offsets and a similarity score. |
| `extract_contract_fields` | read (calls the LLM) | Runs the extraction pipeline and returns a **proposal** (`"saved": false`). |
| `get_contract_status` | read | Status of one validated contract on a date, computed by Python. |
| `query_registry` | read | Filters and an exact count over the validated contracts, computed by Python. |
| `save_contract_record` | write (gated) | The model can request it; the graph sends the request to `human_review`. The tool body itself only raises an error. |

Every tool returns a dict, never a bare list: LangChain would turn an empty list into an empty
message content, which the OpenAI API rejects.

### Why a hand-built graph

- Three nodes and one routing function (`route_after_agent`): every step is visible, and each
  path is covered by a test (`tests/test_graph.py`).
- The rule that matters, "a write goes to human review", is a branch of the graph written in one
  short function, not an instruction in a prompt or inside a prebuilt agent.
- Any tool error (unknown contract id, invalid date, provider error) is sent back to the model
  as a tool message (`ToolNode(read_tools, handle_tool_errors=True)`), so it can correct itself
  instead of crashing the run.
- Both providers reject a conversation in which a tool call has no answer. Before each model
  call, `_answer_unanswered_tool_calls` adds a short error answer to any call left without a
  result (a run stopped by the step limit or a crash) or with malformed JSON arguments, in the
  copy of the history sent to the model. A malformed call goes back to the agent, which can try
  again.
- Step limit: `RECURSION_LIMIT = 25` graph steps per question, set with `graph.with_config`
  (LangGraph's own default is about 10,000). An agent turn and a tool turn are one step each, so
  a model stuck in a tool loop stops after about 12 calls with a `GraphRecursionError`, which
  the app shows as a readable message.
- The checkpointer (`InMemorySaver`) saves the state after each step, one history per
  `thread_id`. This is what makes "pause now, resume later" possible.

### Human-in-the-loop: the guarantee is structural

- The model is bound to all six tools, so it can *ask* for `save_contract_record`. But the
  `tools` node only contains the five read-only tools, and the body of `save_contract_record`
  raises an error if it is ever called.
- `route_after_agent` sends any AI message that contains a write call to `human_review`.
- **Re-check before the pause.** The agent retypes the whole record in its
  `save_contract_record` call, so `human_review` does not trust that copy. Before pausing, it
  validates it with Pydantic (`ContractRecord`) and runs the same Python checks as the
  extraction (`extraction.check_record`) against the contract text: a quote that is not in the
  contract is dropped and its field goes to `to_verify`, and a value without a verified quote,
  an unreadable duration or an inconsistency is flagged again. The approval card shows this
  checked record, and approve saves exactly this record. An invalid proposal (not a valid
  record, or an unknown contract id) gets the answer "Not saved: invalid record" without asking
  the reviewer.
- Then the node calls `interrupt()` with
  `{"type": "approval_request", "proposals": [{"tool_call_id": ..., "record": ...}]}`: the
  graph stops and its state is saved by the checkpointer. On resume, LangGraph runs the node
  again from the top, so the code before `interrupt()` only reads. Read-only tool calls that
  come in the same message as a save are not run during a review: they are answered "Not run"
  and the model can call them again.
- The application resumes it with
  `Command(resume={"action": "approve" | "edit" | "reject", "reviewer": ..., "edited_record": ..., "comment": ...})`.
  The decision is validated by the `ReviewDecision` Pydantic model; an invalid decision raises,
  the graph stays paused and the reviewer can answer again.
- The only code that writes to the registry runs after `interrupt()` returns:
  - **approve**: the checked record is saved, with `validated_by` = the reviewer;
  - **edit**: the reviewer's corrected record is saved as typed (the reviewer is the
    authority). It must be a valid `ContractRecord` with the same `contract_id`; an edit
    without a record is refused;
  - **reject**: nothing is saved, and a `reject_proposal` event is logged with the comment.
- The code after `interrupt()` never raises: an invalid edit or a database error becomes a
  "Not saved: ..." answer to the model. So the review always ends, and a failed save cannot
  leave the graph paused with an old decision that would be replayed.
- Each save writes the record and an `audit_log` row (who, when, action, comment) in one SQLite
  transaction.
- Even if the model ignored its instructions, a write could not happen without a decision. The
  tests check that nothing is written or logged before the resume, that approve writes exactly
  once, and that a retyped record with dropped flags and an invented quote is flagged again
  before the reviewer sees it.
- In the UI, a reviewer name is required, a comment is required to reject, and the chat input
  is disabled while a decision is pending.

### Vector search

- `corpus.chunk_text` cuts each contract into chunks of about 1,200 characters with 200
  characters of overlap, cutting at a paragraph break, a sentence end or a space. Character
  offsets are kept, so passages can be cited and compared with the CUAD spans.
- Embeddings: Chroma's default model, all-MiniLM-L6-v2 in ONNX format (384 dimensions), run
  locally on CPU: no API key, no cost, the same results every run. The model (about 80 MB) is
  downloaded on the first run of `scripts/ingest.py`. It reads at most 256 word pieces per
  chunk; a 1,200-character chunk is 208 word pieces at the median on this corpus.
- Chroma stores the vectors on disk in `data/chroma` (cosine distance). A metadata filter
  restricts a search to one contract. The 60 contracts give 1,716 chunks.

### Extraction you can trust (grounding + `to_verify`)

`extraction.extract_contract` makes one LLM call per contract:

1. **Context.** The full text if it has at most 16,000 characters (17 of the 60 contracts).
   Otherwise the first 3,000 characters (parties and dates are usually there) plus the top 2
   chunks for each of 10 field queries (`FIELD_QUERIES`), within the 16,000-character budget.
2. **Structured output.** The LLM fills `ExtractedFields` (simple JSON types only) through the
   provider's native structured-output mode (`with_structured_output(..., method="json_schema")`).
   The prompt asks for dates as YYYY-MM-DD, lengths of time as durations ("5 years"), one
   verbatim quote per non-empty field, and to list doubtful fields rather than guess.
3. **Python validation** (`validate_extraction`, no LLM) builds the typed `ContractRecord`,
   then runs the checks of `check_record`:
   - dates and durations are parsed by Python; unparsable or partial dates ("March 2020") go
     to `to_verify`. A duration must be one whole number and a unit: "1.5 years",
     "1,000 days", "2 1/2 years" or "1 year and 6 months" are not read and go to `to_verify`,
     rather than giving wrong deadlines;
   - a quote is kept only if it appears in the contract (case and whitespace ignored);
     otherwise its field goes to `to_verify` (possible hallucination);
   - every non-empty value, except the document name and the parties, must be backed by a
     verified quote;
   - consistency rules: auto-renewal without a renewal term, perpetual with an end date or an
     initial term, end before start, no parties.
4. The tool returns the record as a proposal. When the agent asks to save it, `check_record`
   runs again on the record it passed (see the human-in-the-loop section), and the fields in
   `to_verify` are highlighted on the approval card.

### Deterministic calculations

The system prompt forbids the LLM to do date arithmetic or counting, and the tools make it
unnecessary (`calculations.py`, `registry.py`):

- `initial_term_end`: the explicit expiration date, else the start date (effective date, else
  agreement date) plus the initial term.
- `compute_status(record, as_of)`: `not_started`, `perpetual`, `active`, `expired` or
  `unknown`.
  - `not_started` if the start date is after `as_of`.
  - An auto-renewing contract whose initial term has passed is moved forward by whole renewal
    terms until the term that contains `as_of`. Renewal N ends at the initial end + N x the
    renewal term, so monthly renewals do not drift (January 31 + 3 months is April 30, not
    April 28).
  - `unknown` if the end of the initial term cannot be computed (no expiration date, and no
    start date or no term length), or if the initial term has passed and the contract
    auto-renews but its renewal term cannot be read: the code does not guess whether it
    expired.
  - The notice deadline (auto-renewing contracts with a readable notice period) is the current
    term end minus the notice period, with the number of days left. If that day has already
    passed and the renewal term is known, the next useful deadline is given instead: the one
    that stops the following renewal (end of the next term minus the notice period).
- `Registry.query`: filters (governing law, auto-renewal, status, notice deadline within N days,
  one boolean clause) and an exact count, computed in Python over the validated records. An
  unknown status or clause name raises an error, which goes back to the model as a tool message.

### Cost control (usage log + daily budget)

- `UsageTracker` (`usage.py`) is a LangChain callback attached to the chat model. Before each
  call, it refuses to run (`BudgetExceededError`) once today's tokens reach `MAX_DAILY_TOKENS`.
  After each call, it appends one JSON line to `data/usage.jsonl`: time, model, input and output
  tokens, estimated cost. A blank or truncated line (for example after a crash) is skipped
  when the log is read.
- The cost comes from `LLM_PRICE_INPUT_PER_MTOK` / `LLM_PRICE_OUTPUT_PER_MTOK` when both are
  set, else from the built-in price table (`usage.KNOWN_PRICES`: the Claude models, and
  `gpt-5-mini` looked up by Azure deployment name at its Global Standard list price).
  Otherwise it is left empty.
- Extraction sends a bounded context (at most 16,000 characters of contract text, about 4,000
  tokens), not every contract in full.
- One question runs at most 25 graph steps (see the step limit above).
- The evaluation parts that call the LLM print an estimate and stop unless `--yes` is given,
  and their reports include the tokens and cost of the run.
- `APP_ACCESS_CODE` puts a code in front of the web app, so that strangers who find a public
  URL cannot spend your credits.

## Evaluation

Gold data: the CUAD expert answers and clause character spans of the 60 contracts
(`data/cuad_subset/gold.jsonl`). The scoring rules are small pure functions in
`src/contract_agent/evaluation.py` (tested in `tests/test_evaluation.py`), the runner is
`evaluation/run_eval.py`, and [evaluation/README.md](evaluation/README.md) gives the full matching
rules and caveats.

| Part | Question | LLM | Method |
|---|---|---|---|
| `retrieval` | Does semantic search find the clause CUAD experts marked? | no (free, deterministic) | For each (contract, CUAD category with gold spans), the extraction query of that category is searched within the contract (k=5). A hit is a retrieved chunk that overlaps a gold span. Recall@1/3/5. |
| `extraction` | Are the extracted fields equal to the CUAD answers? | 1 call per contract | Accuracy per field with explicit rules: exact dates, durations within 5%, party names by containment or word Jaccard >= 0.6, the end of term computed by Python, etc. Also the `to_verify` flag rate and the accuracy on flagged vs not flagged values. |
| `agent` | Does the agent answer correctly, with the right tools? | 2 to 4 calls per question | 14 questions (clause lookups, yes/no, registry counts and lists, dates), each with expected answers (recomputed from gold by a test) and expected tools. Temporary registry seeded from gold, "today" fixed to 2026-10-20. A write request counts as a failure. |

### Retrieval results

Run of 2026-10-20 (`evaluation/results/retrieval.md`), `uv run python evaluation/run_eval.py retrieval`,
60 contracts, 1,716 chunks, all-MiniLM-L6-v2, k=5:

| Category | Pairs | Recall@1 | Recall@3 | Recall@5 | Gold spans | Spans in first 3000 chars |
|---|---:|---:|---:|---:|---:|---:|
| Parties | 60 | 0% | 12% | 23% | 286 | 97% |
| Agreement Date | 56 | 9% | 16% | 25% | 56 | 86% |
| Effective Date | 42 | 14% | 31% | 43% | 48 | 71% |
| Expiration Date | 52 | 44% | 73% | 79% | 58 | 33% |
| Renewal Term | 20 | 90% | 95% | 95% | 24 | 21% |
| Notice Period To Terminate Renewal | 11 | 100% | 100% | 100% | 13 | 38% |
| Governing Law | 55 | 44% | 74% | 86% | 56 | 0% |
| Termination For Convenience | 16 | 69% | 88% | 94% | 21 | 10% |
| Exclusivity | 18 | 22% | 61% | 72% | 34 | 29% |
| Non-Compete | 14 | 14% | 86% | 86% | 19 | 16% |
| Cap On Liability | 21 | 62% | 95% | 95% | 41 | 0% |
| Minimum Commitment | 15 | 53% | 87% | 87% | 28 | 18% |
| **Overall** | 380 | 33% | 55% | 62% | 684 | 60% |

What it shows:

- Clause-type queries work: renewal term and notice period are in the top 3 for 95-100% of the
  contracts, cap on liability 95%, termination for convenience 88%, governing law 74% (86% in
  the top 5).
- Parties and dates are badly retrieved: the generic queries match boilerplate. But 97% of the
  party spans and 86% of the agreement-date spans lie in the first 3,000 characters, which the
  extraction always sends. This measurement is the reason for the preamble.

### Extraction results

Run of 2026-10-21 on Azure OpenAI `gpt-5-mini`, contracts C001 to C030
(`uv run python evaluation/run_eval.py extraction --n 30 --yes`, then `rescore` with the final
scoring rules; full table in [evaluation/results/extraction.md](evaluation/results/extraction.md)).
The baseline is an empty extraction (every value None or False), which is right whenever CUAD
says a clause is absent.

| Field | Scored | Accuracy | Empty baseline |
|---|---:|---:|---:|
| document_name | 30 | 100% | 0% |
| parties | 30 | 90% | 0% |
| agreement_date | 27 | 93% | 4% |
| effective_date | 26 | 69% | 31% |
| expiration_date (computed by Python) | 20 | 70% | 15% |
| renewal_term | 29 | 100% | 69% |
| notice_period_to_terminate_renewal | 29 | 90% | 79% |
| auto_renewal | 30 | 100% | 70% |
| governing_law | 30 | 93% | 7% |
| termination_for_convenience | 30 | 77% | 77% |
| exclusivity | 30 | 87% | 70% |
| non_compete | 30 | 90% | 67% |
| cap_on_liability | 30 | 90% | 67% |
| minimum_commitment | 30 | 83% | 77% |
| **All fields** | 401 | **88%** | 46% |

- Party recall (gold parties found): 95%.
- `to_verify` flags 8% of the scored values. Accuracy is **91% on values not flagged** and 62%
  on flagged values: the flags point a reviewer to the doubtful values.
- 30 LLM calls, 115,769 input + 105,581 output tokens, **0.24 USD** for the 30 contracts.
  Average context 13,827 characters; 23% of these contracts were sent in full.
- Weak spots: effective date (CUAD conventions differ, see the limitations), the expiration date
  (an error on the start date or the term propagates), and termination for convenience, where
  the extraction does no better than the empty baseline.

### Agent results

Run of 2026-10-21 on Azure OpenAI `gpt-5-mini` (`uv run python evaluation/run_eval.py agent --yes`;
[evaluation/results/agent.md](evaluation/results/agent.md)). Registry: a temporary copy seeded
from the CUAD gold labels, "today" fixed to 2026-10-20.

| Category | Questions | Answer correct | Right tools | Both |
|---|---:|---:|---:|---:|
| clause_lookup | 5 | 100% | 100% | 100% |
| yes_no | 3 | 100% | 100% | 100% |
| registry (counts and lists) | 4 | 100% | 100% | 100% |
| date | 2 | 100% | 100% | 100% |
| **Overall** | 14 | **100%** | 100% | 100% |

- 2.3 tool calls per question on average, no error, no unexpected write request; 36 LLM calls,
  0.05 USD.
- Read this with care: 14 questions is a small set, each run once, and the clause-lookup
  questions were hand-picked among contracts where retrieval works (see
  [evaluation/README.md](evaluation/README.md)). It shows that the tools are used as intended
  (counts and dates come from `query_registry` and `get_contract_status`, not from the model),
  not that the agent is right on every contract.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) and git, on Windows, macOS or Linux. uv installs
Python 3.13 if needed (`.python-version`). An Azure OpenAI or Anthropic API key is only needed
for the assistant and the paid evaluation parts: the index, the Registry tab, the tests and the
retrieval evaluation work without one.

```bash
git clone https://github.com/aurelien-henrion/contract-agent.git contract-agent
cd contract-agent

# 1. Install the dependencies into .venv, exactly as pinned in uv.lock
uv sync

# 2. Settings: copy the template, then fill it in (see Configuration).
#    .env is git-ignored: never commit it. `cp` also works in PowerShell.
cp .env.example .env

# 3. Build the vector index in data/chroma. The first run downloads the embedding
#    model (about 80 MB); indexing takes about a minute on a laptop CPU.
uv run python scripts/ingest.py

# 4. Optional: fill the registry with the 60 contracts built from the CUAD gold labels.
#    This is demo data, marked "cuad-gold-seed" in the audit log. It replaces any record
#    with the same id. Use --only C001,C002 to seed a few contracts.
uv run python scripts/seed_registry.py

# 5. Start the web app on http://localhost:8501 (streamlit_app.py is the launcher;
#    .streamlit/config.toml makes it reachable from this computer only)
uv run streamlit run streamlit_app.py
```

Tests and lint:

```bash
uv run pytest                 # 202 tests, offline, no API key
uv run ruff check .
uv run ruff format --check .
```

The tests need no API key, network or model download: they use a scripted chat model and a
deterministic hashing embedding function (`tests/fakes.py`), an in-memory Chroma collection, an
in-memory SQLite registry and pytest's `tmp_path`.

**CI/CD:** `.github/workflows/ci.yml` runs the same three commands on GitHub Actions (Ubuntu,
uv, `uv sync --frozen`) on every push to `main` and on every pull request; the badge at the top
of this page shows the result. On a push to `main`, and only if the tests pass, a second job
builds the Docker image and publishes it to the GitHub Container Registry
(`ghcr.io/aurelien-henrion/contract-agent`, tagged `latest` and with the commit SHA); that is
the image deployed on Azure.

Evaluation:

```bash
uv run python evaluation/run_eval.py retrieval                 # free, about 2 minutes
uv run python evaluation/run_eval.py extraction --n 30 --yes   # paid: 1 LLM call per contract
uv run python evaluation/run_eval.py agent --yes               # paid: 14 questions
uv run python evaluation/run_eval.py all --yes
uv run python evaluation/run_eval.py rescore                   # free: re-score the saved extraction
```

Without `--yes`, the paid parts print a cost warning and stop. Results go to
`evaluation/results/<part>.json` and `<part>.md`. `rescore` recomputes the extraction scores
from the saved predictions with the current scoring rules, without any LLM call.

Rebuilding the data subset is not needed (it is in the repository), but it is reproducible:

```bash
uv run python scripts/prepare_data.py   # --n 60 by default
```

It downloads CUAD v1 from Hugging Face into `data/raw/` (git-ignored), then deletes and rewrites
`data/cuad_subset/`: contracts of 8,000 to 40,000 characters, sampled deterministically by
hashing their titles.

## Configuration

Settings are read once by `config.get_settings()` from environment variables and `.env`. Real
environment variables take precedence over `.env`. Template: `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `azure_openai` | `azure_openai` or `anthropic`. |
| `AZURE_OPENAI_ENDPOINT` | - | Base URL of the Azure resource: `https://<resource>.services.ai.azure.com/` or `https://<resource>.openai.azure.com/`. Not the Foundry project URL (the one with `/api/projects/...`). |
| `AZURE_OPENAI_API_KEY` | - | Secret. |
| `AZURE_OPENAI_DEPLOYMENT` | - | Name of the model deployment in Microsoft Foundry (not necessarily the model name). This project uses a `gpt-5-mini` deployment. |
| `OPENAI_API_VERSION` | `v1` | `v1`: Azure's current OpenAI-compatible API, used through `ChatOpenAI` with `base_url=<endpoint>/openai/v1/` and `model=<deployment>`. A dated version (e.g. `2024-10-21`) switches to `AzureChatOpenAI`. |
| `ANTHROPIC_API_KEY` | - | Secret. |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | For example `claude-haiku-5-5`, much cheaper. |
| `LLM_PRICE_INPUT_PER_MTOK` | empty | USD per million input tokens, for the cost log. Needed when the model is not in the built-in table (`usage.KNOWN_PRICES`). |
| `LLM_PRICE_OUTPUT_PER_MTOK` | empty | Same, for output tokens. |
| `MAX_DAILY_TOKENS` | `2000000` | LLM calls are refused once today's token total reaches this value. |
| `APP_ACCESS_CODE` | empty | If set, the web app asks for this code first. Recommended for a public deployment. |

An empty value (`KEY=`, as in `.env.example`) means "use the default". A value that is not a
number in `MAX_DAILY_TOKENS` or in a price raises an error that names the variable.

Also read, but not in `.env.example`:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `data/` of the project | Where the vector index, the registry and the usage log are stored. The Docker image sets `/app/data`. |
| `DEMO_SEED_REGISTRY` | `false` | Container only (`docker/entrypoint.sh`): `true` seeds the registry from the CUAD gold labels when no registry exists yet. |

If the keys of the selected provider are missing, `llm.get_chat_model()` raises a clear error;
the app then shows a setup message in the Assistant tab, and the Registry tab still works.

## Deployment

The demo runs on **Azure Container Apps**. Everything is in [deploy/README.md](deploy/README.md)
(prerequisites, step by step, settings, cost, logs, update, troubleshooting). The path used for
this project:

1. A push to `main` runs the CI; if the tests pass, GitHub Actions builds the image and publishes
   it to `ghcr.io/aurelien-henrion/contract-agent` (public: the image contains no secret).
2. From a Windows PC with only the Azure CLI, the script deploys that image:

```powershell
powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -Location swedencentral -Image ghcr.io/aurelien-henrion/contract-agent:<commit sha>
```

- No container registry is created on Azure, and Docker is not needed locally. (The script can
  also build the image in Azure Container Registry with `az acr build`: `-AcrName <name>`
  instead of `-Image`. Free-trial subscriptions often block that service, and the registry
  costs about 5 USD per month.)
- The image (`Dockerfile`): `python:3.13-slim`, `uv sync --frozen --no-dev`, a non-root user, and
  the vector index plus the embedding model built at image build time, so a container starts in
  seconds.
- No secret in the image: `.dockerignore` excludes `.env*` and `.streamlit/secrets.toml`
  (Streamlit's usual secrets file, also git-ignored). The script reads `.env` and turns the API
  keys and the access code into Container Apps secrets, and passes the other settings
  (including `OPENAI_API_VERSION`) as plain environment variables.
- In the container, Streamlit listens on `0.0.0.0:8501` (`docker/entrypoint.sh` overrides the
  `localhost` address of `.streamlit/config.toml`).
- 1 vCPU / 2 GiB, 0 to 1 replica: it scales to zero when unused (the first visit after a pause
  takes a few tens of seconds), and a single replica because the registry is one SQLite file.
- On a fresh container, the registry is seeded from the CUAD gold labels
  (`DEMO_SEED_REGISTRY=true`).
- Update: push to `main`, then run the same command with the new commit SHA (new revision, same
  URL). Remove everything: `deploy\teardown_azure.ps1` deletes the resource group.
- Cost: without a container registry, the compute of a light demo is covered by the Container
  Apps free monthly grant; the main cost is the LLM tokens, capped by `MAX_DAILY_TOKENS` and
  protected by `APP_ACCESS_CODE`. See `deploy/README.md`.

## Project structure

```
contract-agent/
├── src/contract_agent/
│   ├── config.py          settings from environment variables and .env
│   ├── schema.py          ExtractedFields (LLM output) and ContractRecord (validated record)
│   ├── corpus.py          manifest, contract texts, chunking
│   ├── vector_store.py    Chroma clause index (ClauseIndex, SearchHit)
│   ├── extraction.py      targeted context, structured output, Python validation
│   ├── calculations.py    durations, dates, term ends, renewals, notice deadlines
│   ├── registry.py        SQLite registry, audit log, deterministic queries
│   ├── tools.py           the six agent tools
│   ├── graph.py           LangGraph graph with the human_review node
│   ├── llm.py             Azure OpenAI / Anthropic chat model factory
│   ├── usage.py           token log and daily budget (LangChain callback)
│   ├── cuad_gold.py       parsing of the CUAD gold answers
│   ├── evaluation.py      scoring rules of the evaluation
│   └── app.py             Streamlit UI (main() is called by streamlit_app.py)
├── streamlit_app.py       entry point: uv run streamlit run streamlit_app.py
├── scripts/
│   ├── prepare_data.py    builds data/cuad_subset from CUAD v1 (Hugging Face)
│   ├── ingest.py          builds the vector index in data/chroma
│   └── seed_registry.py   fills the registry from the CUAD gold labels (demo data)
├── evaluation/
│   ├── run_eval.py        evaluation CLI: retrieval, extraction, agent, all, rescore
│   ├── questions.jsonl    14 agent questions with expected answers and tools
│   ├── README.md          methodology, matching rules, findings, limitations
│   └── results/           <part>.json and <part>.md for each part that was run
├── tests/                 conftest.py, fakes.py and 11 test files
├── data/
│   ├── cuad_subset/       contracts/C001.txt ... C060.txt, manifest.csv, gold.jsonl, ATTRIBUTION.md
│   ├── raw/               CUAD download (generated, git-ignored)
│   ├── chroma/            vector index (generated, git-ignored)
│   └── registry.sqlite    registry (generated, git-ignored)
├── deploy/                deploy_azure.ps1, teardown_azure.ps1, README.md
├── docker/entrypoint.sh   container start script (optional seeding, then Streamlit)
├── .github/workflows/ci.yml  CI: ruff + pytest; on main, builds the image to ghcr.io
├── .streamlit/config.toml Streamlit settings (localhost:8501, theme, no usage statistics)
├── Dockerfile
├── .dockerignore
├── .env.example           settings template, copy it to .env
├── .gitattributes, .gitignore, .python-version
├── pyproject.toml, uv.lock
├── LICENSE
└── README.md
```

`data/usage.jsonl` (token log) is created on the first LLM call; it is git-ignored too.

## Design decisions and limitations

Decisions:

- **The LLM proposes, Python decides.** The LLM reads text and fills a schema; Python checks the
  quotes (after the extraction, and again on the record the agent asks to save), parses dates
  and durations, computes deadlines and counts, and a human approves every write.
- **Two schemas.** `ExtractedFields` uses only simple JSON types, so every provider's structured
  output can enforce it; `ContractRecord` is the typed record the rest of the code trusts.
- **One interface for two providers.** `ChatOpenAI` (Azure's `v1` API), `AzureChatOpenAI` (a
  dated Azure API version) and `ChatAnthropic` are all LangChain chat models, so tool calling and
  structured output are the same code; switching is one line in `.env`. No `temperature` is
  set, because recent models reject non-default sampling parameters, so answers can vary from
  run to run.
- **Text from the model is shown with images disabled.** Chat messages and evidence quotes go
  through `app.md_safe`, which turns Markdown images into plain links: the browser would load an
  image URL as soon as the page renders, so a prompt injection could use one to send data to an
  outside server. Links stay clickable, and `$` is escaped so amounts are not read as LaTeX.
- **Gold-seeded registry for the demo.** Seeding the registry from the CUAD labels gives the demo
  and the agent evaluation data to query without paying for 60 extractions. Those records are
  marked `cuad-gold-seed` so that they are never mistaken for human reviews.

Limitations:

- **Small, specific corpus.** 60 English-language commercial contracts of 8,000 to 40,000
  characters, filed with the US SEC. Nothing was tested on other languages, scanned PDFs or very
  long contracts.
- **Embeddings.** all-MiniLM-L6-v2 is a small English model with an input window of 256 word
  pieces. A 1,200-character chunk is 208 word pieces at the median, but 118 of the 1,716 chunks
  (about 7%) are longer, and their end is not embedded; the 200-character overlap with the next
  chunk covers most of it. Generic queries retrieve parties and dates poorly (see the
  evaluation).
- **Grounding is a substring check.** A verified quote proves that the text exists in the
  contract, not that it supports the extracted value. A correct but paraphrased quote is flagged.
- **What the review re-check cannot see.** It recomputes every flag that the Python rules can
  derive from the record itself, but it does not compare the values with the output of
  `extract_contract_fields`. For example, a flag that came from the extraction model's own
  doubts (`uncertain_fields`), or from a date that could not be read and was left empty,
  survives only if the agent copies `to_verify` into its save request. The reviewer still sees
  exactly the values that will be saved.
- **Conversations are in memory.** The checkpointer is `InMemorySaver`: conversations and pending
  approvals are lost when the app restarts. A persistent checkpointer would be needed for real
  use.
- **SQLite registry, ephemeral in the cloud.** One file, and one connection shared by all the
  Streamlit sessions of the process, behind a `threading.Lock` so that statements and
  transactions never mix: fine for a demo, and the reason for a single replica. In the container
  it lives on the non-persistent disk: validated records are lost on a restart, a new revision or
  a scale from zero, and the demo starts again from the CUAD seed. The usage log is lost too, so
  in the cloud `MAX_DAILY_TOKENS` is counted per container, not per day.
- **No user accounts.** The reviewer name in the audit log is what the reviewer types, and the
  access code is shared.
- **One decision per request.** If the model asks to save several records in one message, one
  decision answers all of them, and the approval card's edit applies to the first record.
- **Gold labels have their own conventions and noise.** CUAD often leaves the effective date
  empty when it equals the signature date, gives partial dates ("[]/[]/2020") and two-digit years
  (read as 2000-2030 for 00-30, else 19xx), and has no auto-renewal answer (it is derived from the
  renewal term).
- **Calculation edge cases.** Dates are calendar dates: no business days, holidays or time
  zones, and the notice period always counts back from the term end. A duration that is not one
  whole number and a unit ("1 year and 6 months") is not read, so the field is flagged and the
  status can be `unknown`. A notice deadline is only computed for auto-renewing contracts. The
  governing-law filter is a case-insensitive substring match, so "Kansas" also matches
  "Arkansas".
- **Evaluation.** 30 contracts for the extraction and 14 agent questions are small samples
  (one question is about 7 points of accuracy), each run once (no temperature control, so
  results can vary from run to run), scored by explicit string and date rules.

## Data and licence

- **Code:** MIT licence, see [LICENSE](LICENSE).
- **Data:** `data/cuad_subset/` is a subset of the **Contract Understanding Atticus Dataset
  (CUAD) v1**, created by [The Atticus Project](https://www.atticusprojectai.org/cuad) and
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is not covered by
  the MIT licence of the code.
  - Changes made: selection of 60 contracts of 8,000 to 40,000 characters, renamed C001 to C060
    (`manifest.csv` maps them to the CUAD titles), and extraction of the answers of 13 CUAD
    categories, and the clause spans of 12 of them, into `gold.jsonl`.
  - The underlying contracts are public filings from the SEC EDGAR system; The Atticus Project
    makes no representation about their licence status.
  - Details: [data/cuad_subset/ATTRIBUTION.md](data/cuad_subset/ATTRIBUTION.md).

Citation:

> Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset
> for Legal Contract Review*. NeurIPS Datasets and Benchmarks.

## Before publishing

Still to do once the demo is deployed:

- [ ] The screenshot `docs/screenshot.png`, then uncomment the image line in [Demo](#demo).
