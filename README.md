# Job Application Agent

A Python pipeline that finds jobs, judges how well each one fits a person's profile, builds a tailored one-page resume for each job it picks, and prepares the application for a human to approve.

The project is built around one rule: **code decides facts; the language model only rewords or judges.** Every line on a generated resume can be traced to a bullet in the person's own profile, and nothing is sent without a human approving it.

> **Status:** Steps 1 to 6 are done. Step 7 (the Tailor) is in progress. Steps 8 to 12 are planned. See [Project status](#project-status).

## Contents

1. [Design principles](#design-principles)
2. [Pipeline overview](#pipeline-overview)
3. [Architecture](#architecture)
4. [Project status](#project-status)
5. [How each part works](#how-each-part-works)
6. [Validation and safety rules](#validation-and-safety-rules)
7. [Data model and tracker database](#data-model-and-tracker-database)
8. [Privacy model](#privacy-model)
9. [Evaluation](#evaluation)
10. [Setup](#setup)
11. [Configuration](#configuration)
12. [Running things](#running-things)
13. [Testing](#testing)
14. [Repository layout](#repository-layout)
15. [Development workflow](#development-workflow)
16. [Design decisions](#design-decisions)
17. [Known limits and risks](#known-limits-and-risks)

---

## Design principles

| Principle | What it means in practice |
|---|---|
| Code decides facts | Code chooses which profile bullets appear on a resume. The model never adds a fact. |
| Every claim has a source | Each resume line carries the id of the profile bullet it came from, so it can be checked. |
| A person approves | The program never submits an application on its own. |
| Public sources only | Jobs come from public Greenhouse boards. No scraping of LinkedIn or Indeed. |
| Privacy by design | Name, email, phone and links never go into a model prompt. |
| Measured quality | Each agent has an evaluation against hand-written labels. Results are saved with model names and the prompt hash. |
| Tests need no network | A fake provider replaces the model in tests, so tests are fast, free and repeatable. |
| Plain code where no judgment is needed | Discovery, selection, rendering and tracking are not agents. |

---

## Pipeline overview

Green stages are done, yellow are in progress, grey are planned.

```mermaid
flowchart LR
    D[Discovery] --> E[Extractor]
    E --> M[Matcher]
    M --> G{Score above threshold}
    G -->|no| S[Skip job]
    G -->|yes| SEL[Selector]
    SEL --> T[Tailor]
    T --> V[Validator]
    V -->|fails and retries left| T
    V -->|passes or bullets reverted| R[Renderer]
    R --> H[Human review]
    H -->|approve| A[Applier]
    H -->|reject| X[Rejected]
    A --> TR[(Tracker)]
    D --> TR
    E --> TR
    M --> TR

    classDef done fill:#d5e8d4,stroke:#82b366,color:#000;
    classDef wip fill:#fff2cc,stroke:#d6b656,color:#000;
    classDef todo fill:#eeeeee,stroke:#999999,color:#000;
    class D,E,M,TR done;
    class SEL,T wip;
    class G,S,V,R,H,A,X todo;
```

| Stage | Type | Model tier | Input to output |
|---|---|---|---|
| Discovery | Plain code | none | Board tokens to a list of `Job` |
| Extractor | Model agent | small | `Job` to `JobRequirements` |
| Matcher | Code and model | small | `Profile` and `JobRequirements` to `MatchResult` |
| Selector | Plain code | none | `Profile` and `JobRequirements` to `Selection` |
| Tailor | Model agent | strong | `Selection` to `TailoredResume` |
| Validator | Code and model | small or strong | `TailoredResume` and `Profile` to `ValidationReport` |
| Renderer | Plain code | none | `TailoredResume` and `Profile` to a PDF |
| Applier | Agent with browser | strong | `Job`, PDF and `Profile` to a filled form (not submitted) |
| Tracker | Plain code | none | All stage outputs to SQLite |

---

## Architecture

```mermaid
flowchart TB
    subgraph CFG[Configuration]
        ENV[".env and config.py"]
        PROF["data/profile.yaml"]
        SRC["data/sources.yaml"]
    end

    subgraph CORE[Core]
        MOD[models.py: Pydantic models]
        TU[text_utils.py: clean and numbers]
        MSK[matching/skills.py: whole-word matching]
    end

    subgraph LLM[Model access]
        CL[LLMClient: tiers, retry, structured output]
        AD[Provider adapters: Anthropic, OpenAI, Gemini]
        CL --> AD
    end

    subgraph AG[Agents]
        BASE[Agent base class]
        EXT[ExtractorAgent]
        MAT[MatcherAgent]
        TAI[TailorAgent]
        BASE --> EXT
        BASE --> MAT
        BASE --> TAI
    end

    subgraph PLAIN[Plain code]
        DISC[discovery: Greenhouse, filters, HTML to text]
        SELR[tailoring/selector.py]
        TRK[tracking: SQLAlchemy and repository]
    end

    ENV --> CL
    SRC --> DISC
    PROF --> MAT
    PROF --> SELR
    EXT --> CL
    MAT --> CL
    TAI --> CL
    MSK --> MAT
    MSK --> SELR
    TU --> TAI
    MOD --> AG
    MOD --> PLAIN
    DISC --> TRK
    EXT --> TRK
    MAT --> TRK
```

All model calls go through `llm/client.py`. No other file calls a provider SDK.

---

## Project status

| Step | What | Status |
|---|---|---|
| 1 | Scaffold, Pydantic models, settings, example profile | Done |
| 2 | Provider-agnostic model client and base `Agent` class | Done |
| 3 | Job discovery from public Greenhouse boards | Done |
| 4 | Extractor agent | Done, tuning continues |
| 5 | Matcher agent and its evaluation script | Done, evaluation on real labels pending |
| 6 | Tracker database (SQLite) | Done |
| 7 | Tailor: selector, skill ordering, text helpers, prompt, merge guards, agent | In progress |
| 8 | Validator and retry loop, planted-claims evaluation | Planned |
| 9 | PDF renderer and PDF checks | Planned |
| 10 | Pipeline functions, LangGraph orchestrator, command line | Planned |
| 11 | Streamlit review interface | Planned |
| 12 | Applier (browser form filling, human submits) | Planned |

Step 7 detail: the tailored resume models, `SelectionLimits`, the selection result classes, `score_bullet`, the position picker, experience and project selection, `order_skills`, and the `text_utils` helpers exist. The Tailor's `_merge_bullet` and `_safe_summary` guards are written. The prompt, `merge`, `TailorAgent` and the demo script are being finished.

---

## How each part works

### Model client (`llm/client.py`)

One client serves every model call. The provider is a setting.

```mermaid
sequenceDiagram
    participant A as Agent
    participant C as LLMClient
    participant P as Provider adapter
    participant M as Model API
    A->>C: complete_structured(system, prompt, OutputModel, tier)
    C->>C: pick the model name for the tier
    loop up to 3 attempts on transient errors
        C->>P: generate(system, prompt, model, max_tokens)
        P->>M: HTTPS request
        M-->>P: reply or error
        P-->>C: LLMResponse or a typed error
    end
    C->>C: strip code fences and validate with Pydantic
    alt JSON is invalid
        C->>P: one repair request that includes the error message
        P-->>C: second reply
    end
    C-->>A: validated OutputModel or StructuredOutputError
```

How errors are classified and retried:

```mermaid
flowchart TD
    E[Provider error] --> Q{Type}
    Q -->|429, 5xx, timeout, connection| T[LLMTransientError]
    Q -->|401, 403| AU[LLMAuthError]
    Q -->|400, 404, 422| RQ[LLMRequestError]
    Q -->|anything else| NT[Non-transient error with the exception type name]
    T --> R{Attempts left}
    R -->|yes| W[Wait 0.5 s, then 1 s] --> CALL[Call again]
    R -->|no| F[Raise after 3 attempts]
    AU --> STOP[Stop at once]
    RQ --> STOP
    NT --> STOP
```

### Job discovery (`discovery/`)

```mermaid
flowchart TD
    CFG["data/sources.yaml"] --> LOAD[Load and validate board tokens]
    LOAD --> LOOP[For each board, one at a time]
    LOOP --> GET[GET Greenhouse jobs API]
    GET --> ST{Response}
    ST -->|200 with a jobs list| MAP[Map to Job and clean the HTML]
    ST -->|404| E1[Record a board error and continue]
    ST -->|429 or 5xx or timeout| RT[Retry up to 3 times, honor Retry-After]
    RT --> GET
    ST -->|not JSON or no jobs key| E2[Record a board error and continue]
    MAP --> FIL[Filter by whole-word title and location]
    FIL --> DUP[De-duplicate by job id]
    DUP --> OUT[DiscoveryResult: jobs and errors]
```

### Extractor (`agents/extractor.py`)

The Extractor reads one job posting and returns `JobRequirements`: must-have skills, nice-to-have skills, seniority, role type and keywords. It never sees the profile. After the model replies, the code cleans the result (trim, drop empty items, remove duplicates, move a skill that is in both lists to must-have only, and replace an unknown seniority with `unspecified`).

### Matcher (`agents/matcher.py`)

Skills are compared in code. The model only judges overall fit.

```mermaid
flowchart LR
    REQ[JobRequirements] --> CMP[Code: compare skills as whole words]
    PROF[Profile] --> CMP
    CMP --> LISTS[matched and missing skills]
    CMP --> COV[Coverage of must-have skills]
    COV --> BASE[Baseline score: coverage times 100]
    LISTS --> PR[Prompt: skill lists and a profile summary, no personal data]
    PR --> LLM[Model returns score and reasoning only]
    LLM --> MRG[Merge: clamp score to 0 to 100]
    LISTS --> MRG
    MRG --> MR[MatchResult]
```

### Selector (`tailoring/selector.py`)

The selector is plain code. It chooses which profile bullets go on the resume for one job, and which order the skills appear in.

```mermaid
flowchart TD
    IN[Profile, JobRequirements, SelectionLimits] --> SC[_score_entry: score every bullet and keep its position]
    SC --> EXP[Experience: _pick_positions for each job, 2 to 4 bullets]
    SC --> PRJ[Projects: _project_score, rank, keep the top 3]
    PRJ --> PB[_pick_positions per project, 1 to 2 bullets]
    EXP --> TS[_to_selected: convert and restore profile order]
    PB --> TS
    TS --> SEL[Selection: source id, original text and score for each bullet]
    IN --> OS[order_skills: names only, matched first]
    OS --> SK[Skill name list]
```

How one bullet is scored:

```mermaid
flowchart TD
    B[Bullet text and tags] --> N[Normalize text and each skill]
    N --> M{Skill found as a whole phrase}
    M -->|must-have| P3[plus 3]
    M -->|nice-to-have| P1[plus 1]
    M -->|keyword| P05[plus 0.5]
    P3 --> SUM[Score: each skill counts once, at its highest level]
    P1 --> SUM
    P05 --> SUM
```

### Tailor (`agents/tailor.py`, in progress)

```mermaid
flowchart TD
    IN[TailorInput] --> SEL[select_content and order_skills]
    SEL --> PR[Build prompt: ids and text only, no personal data]
    PR --> LLM[Model, strong tier]
    LLM --> SH{Reply matches the _LLMOut shape}
    SH -->|no| ERR[One repair retry, then StructuredOutputError]
    SH -->|yes| MG[merge: loop over the SELECTED bullets]
    MG --> G[_merge_bullet guards]
    MG --> SUM[_safe_summary guard]
    G --> OUT[TailoredResume]
    SUM --> OUT
    SEL -->|skills come from code| OUT
```

The guards on one bullet:

```mermaid
flowchart TD
    S[Selected bullet and the model rewrite] --> A{Did the model return this id}
    A -->|no| O[Use the original text]
    A -->|yes| B[Clean the rewrite]
    B --> C{Empty after cleaning}
    C -->|yes| O
    C -->|no| D{Longer than 1.4 times the original}
    D -->|yes| O
    D -->|no| E{Same numbers as the original}
    E -->|no| O
    E -->|yes| N[Use the cleaned rewrite]
```

### Validator and retry loop (planned)

```mermaid
flowchart TD
    T[Tailor] --> C[Code checks: source ids, parents, numbers, unsupported terms, skills]
    C --> J[Model judge: changed bullets only, no job text]
    J --> R{Report passes}
    R -->|yes| OUT[Resume and report]
    R -->|no and retries left| FB[Send issue messages as feedback] --> T
    R -->|no and no retries left| REV[Revert failing bullets to the original text] --> RE[Validate again] --> OUT
```

The loop never ships a claim it could not verify. After the last retry, any bullet that still fails goes back to the exact text from the profile.

### Renderer (planned)

```mermaid
flowchart LR
    TR[TailoredResume] --> H[render_html: contact details from the profile]
    H --> PDF[Playwright PDF]
    PDF --> CH{One page}
    CH -->|no| TRIM[Drop the lowest-scoring bullet] --> H
    CH -->|yes| PT[Text extraction check] --> SAVE[Save path and set status tailored]
```

### Orchestrator (planned)

```mermaid
stateDiagram-v2
    [*] --> extract
    extract --> match
    match --> stop: score below threshold
    match --> tailor: score ok
    tailor --> validate
    validate --> tailor: failed and retries left
    validate --> render: passed or bullets reverted
    render --> approval
    approval --> finalize: approved
    approval --> rejected: rejected
    finalize --> [*]
    stop --> [*]
    rejected --> [*]
```

The approval step uses a LangGraph interrupt and a checkpoint file that is separate from the tracker database.

### Applier (planned)

```mermaid
flowchart TD
    URL[Job URL] --> AL{Domain on the allowlist}
    AL -->|no| BLK[Refuse]
    AL -->|yes| OPEN[Open the form in a visible browser]
    OPEN --> MAP[Map profile fields to form fields]
    MAP --> FILL[Fill fields and upload the PDF]
    FILL --> REP[Fill report and screenshot]
    REP --> WAIT[Wait for the person]
    WAIT --> CONF{Person submitted and confirmed}
    CONF -->|yes| APP[Status: applied]
    CONF -->|no| KEEP[Status unchanged]
```

---

## Validation and safety rules

Status key: **Done** is implemented and tested, **Partial** is implemented with tests still to write, **Planned** is designed but not built.

### Data models

| Rule | Where | Status |
|---|---|---|
| Bullet ids must be unique across the whole profile | `Profile` model validator | Done |
| `MatchResult.score` must be between 0 and 100 | Pydantic `Field` limits | Done |
| `LLM_PROVIDER` must be `anthropic`, `openai` or `gemini` | `Settings` | Done |
| `LLM_TIMEOUT_SECONDS` must be at least 1 | `Settings` | Done |
| `TailoredExperience` requires company, title and start; `end` is optional so a current job validates | Tailored models | Done |
| `TailorInput.feedback` defaults to an empty list that is not shared between instances | Tailored models | Done |
| `SelectionLimits`: every value at least 1 and each minimum not above its maximum | `SelectionLimits` | Planned |

### Model client

| Rule | Status |
|---|---|
| All model calls go through one client | Done |
| Reply is validated against a Pydantic model; code fences are stripped | Done |
| Bad JSON gets exactly one repair retry, then `StructuredOutputError` | Done |
| Only transient errors (429, 5xx, timeouts, connection errors) are retried, up to 3 attempts with 0.5 s and 1 s backoff | Done |
| Authentication errors (401, 403) and bad requests (400, 404, 422) are never retried | Done |
| SDK-level retries are turned off, so there is one retry layer | Done |
| Request timeout is set; the Gemini timeout is converted to milliseconds | Done |
| `get_client()` fails with a clear message when `LLM_API_KEY` is empty | Done |
| Temperature is sent only when it is set | Done |
| Logs hold provider, model, tier, tokens and latency; never keys or prompts at INFO level | Done |
| SDKs are imported only when used, so a missing SDK never breaks the others | Done |

### Discovery

| Rule | Status |
|---|---|
| Board tokens may contain only letters, digits, `-` and `_` | Done |
| Public API only, descriptive `User-Agent`, request timeout, sequential requests | Done |
| 429, 5xx and timeouts are retried up to 3 times; `Retry-After` (integer seconds, capped at 30 s) is honored | Done |
| 4xx errors are never retried; 404 raises `BoardNotFoundError` | Done |
| A non-JSON body or a missing `jobs` key is recorded as a board error, not a crash | Done |
| One failing board never stops the others | Done |
| Jobs are de-duplicated by id | Done |
| HTML to text uses the standard library only; script, style and noscript content is dropped | Done |
| Title and location filters match whole words, case-insensitively ("intern" does not match "Internal", "india" does not match "Indiana") | Done |
| An empty filter list means no restriction; a job with no location is kept when a location filter is set | Done |

### Extractor

| Rule | Status |
|---|---|
| Sees only the job text, never the profile | Done |
| Long descriptions are truncated at a character limit | Done |
| Result is normalized in code: trim, drop empties, case-insensitive de-duplication, skill in both lists kept in must-have only, unknown seniority becomes `unspecified` | Done |
| Prompt: use only stated information, keep industries and generic words out of the skill lists | Done |

### Matcher

| Rule | Status |
|---|---|
| Matched and missing skills come only from code, with whole-word matching ("Java" is not "JavaScript", "SQL" is not "NoSQL") | Done |
| The model returns only a score and a reason; skill lists it claims are ignored | Done |
| Score is clamped to 0 to 100; a score such as `72.0` is accepted | Done |
| Prompt contains no name, email, phone, links or location | Done |
| Profile summary in the prompt is truncated at a limit | Done |
| Evaluation compares the model with a coverage-only baseline | Done |

### Tracker database

| Rule | Status |
|---|---|
| Foreign keys are on; deleting a job leaves no orphan rows | Done |
| Saving a job twice is idempotent: first-seen time is kept, last-seen and changed fields are updated | Done |
| Status moves forward only (discovered, shortlisted, tailored, approved, applied, interview, offer); any status may go to rejected or skipped; illegal moves and unknown jobs raise a clear error | Done |
| Match history is kept; the latest match is chosen by id, not by time | Done |
| Only a hash of the profile is stored, never the profile; a test scans every column for personal data | Done |

### Selector

| Rule | Status |
|---|---|
| Bullets are scored by whole-word matching of must-have (3), nice-to-have (1) and keyword (0.5) skills in the text and the tags; each skill counts once, at its highest level | Done |
| Each job keeps 2 to 4 bullets; a zero-score bullet is added only to reach the minimum | Done |
| Ties go to the earlier bullet; profile order is restored after selection | Done |
| Each selected bullet keeps its source id, original text and score | Done |
| Projects: top two bullet scores plus a bonus per matching tech item; best bullet always kept; the best projects are kept | Partial |
| At least two projects are kept when the profile has them; a zero-score project beyond that is dropped | Planned |
| The input profile is never modified and the same input gives the same output | Done |
| `order_skills` uses skill names only, puts matches first, never adds a skill that is not in the profile, and keeps unmatched skills at the end | Done |
| Duplicate skills and blank names in `order_skills` | Planned |

### Tailor

| Rule | Status |
|---|---|
| The prompt contains no name, email, phone, links or location | Partial |
| `merge` loops over the selected bullets, so an id the model invented is never used and a skipped bullet falls back | Partial |
| A rewrite longer than 1.4 times the original falls back to the original | Partial |
| A rewrite with an added, changed or removed number falls back to the original | Partial |
| An empty rewrite falls back to the original | Partial |
| The fallback text is the original, exactly as written in the profile | Partial |
| A summary that contains a number found in no selected bullet is replaced by a fallback | Partial |
| Skills in the result come from code, never from the model | Partial |

### Validator (planned)

| Check | What it catches |
|---|---|
| Source ids | An unknown id, or a bullet placed under another employer or project |
| Numbers | An added, changed or removed number |
| Unsupported terms | A job skill or keyword in the rewrite that is not in the original bullet or its tags |
| Skills | A skill in the resume that is not in the profile |
| Model judge | A rewrite that changes the meaning or exaggerates, judged without the job text |
| Retry loop | Failing bullets are retried with feedback, then reverted to the original text |

### Renderer (planned)

Single-column layout with real text and standard fonts. Autoescaped templates. Page count check with trimming by lowest bullet score. Text extraction check (name, email, headings in order). Safe file names.

### Applier (planned)

Domain allowlist. Standard fields mapped from the profile with plain code. Missing values are reported, never guessed. Work authorization, demographic and salary questions are never auto-filled. The program never clicks Submit, and the status becomes `applied` only after the person confirms.

---

## Data model and tracker database

Core models (`models.py`): `Profile`, `Bullet`, `Skill`, `Experience`, `Project`, `Education`, `Job`, `JobRequirements`, `MatchResult`, `MatchInput`, `TailorInput`, `TailoredResume`, `TailoredExperience`, `TailoredProject`, `TailoredBullet`.

```mermaid
erDiagram
    JOBS ||--o| JOB_REQUIREMENTS : has
    JOBS ||--o{ MATCH_RESULTS : has
    JOBS ||--|| APPLICATIONS : has

    JOBS {
        string id PK
        string company
        string title
        string location
        string url
        string description
        string source
        string posted_at
        datetime first_seen_at
        datetime last_seen_at
    }
    JOB_REQUIREMENTS {
        string job_id FK
        json data
        string prompt_hash
        string model_name
        datetime created_at
    }
    MATCH_RESULTS {
        int id PK
        string job_id FK
        string profile_hash
        int score
        string reasoning
        json matched_skills
        json missing_skills
        string prompt_hash
        string model_name
        datetime created_at
    }
    APPLICATIONS {
        string job_id FK
        string status
        string notes
        string resume_path
        datetime updated_at
    }
```

Application status rules:

```mermaid
stateDiagram-v2
    [*] --> discovered
    discovered --> shortlisted
    shortlisted --> tailored
    tailored --> approved
    approved --> applied
    applied --> interview
    interview --> offer
    discovered --> skipped
    discovered --> rejected
    skipped --> shortlisted
    rejected --> shortlisted
    note right of discovered
        Any status may move to rejected or skipped.
        Otherwise only forward moves are allowed.
    end note
```

---

## Privacy model

```mermaid
flowchart LR
    PF[Profile] -->|skills, job titles, dates, bullet text| PROMPT[Model prompts]
    PF -->|name, email, phone, links, location| REN[Renderer and Applier only]
    PF -->|SHA-256 hash only| DB[(Tracker database)]
```

- Name, email, phone, links and location are never sent to a model. They are added when the PDF is made.
- The tracker stores a hash of the profile file, never its content.
- `data/profile.yaml`, `.env`, `data/sources.yaml`, `data/output/`, `*.db` and real evaluation labels are gitignored.
- Tests and examples use fake data only.
- On free model tiers, the provider may use inputs to improve its models. Use the fake example profile for development.

---

## Evaluation

```mermaid
flowchart LR
    G[Hand-written gold labels] --> RUN[Eval script with the real model]
    RUN --> MET[Precision, recall, error, catch rate]
    MET --> SAVE[Results JSON with model names and the prompt hash]
    SAVE --> CMP[Compare runs before and after a change]
```

| Evaluation | Measures | Status |
|---|---|---|
| Extractor | Precision, recall, hallucinated skills and misplaced skills against hand-labeled postings | Designed |
| Matcher | Model score against the coverage-only baseline: mean absolute error, band accuracy, rank correlation | Script built, real labels pending |
| Validator | Catch rate on planted false claims and false-alarm rate on faithful rewrites | Planned |
| Applier | Share of form fields filled correctly in dry runs, per platform | Planned |

Results to fill in after real runs:

| Metric | Value |
|---|---|
| Extractor precision / recall | TBD |
| Matcher: model vs baseline (band accuracy) | TBD |
| Validator catch rate / false-alarm rate | TBD |
| Applier field accuracy | TBD |

The evaluation sets are small and the labels are the author's own, so results show trends, not proof.

---

## Setup

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url>
cd job-agent
uv sync
cp .env.example .env                  # then edit .env
cp data/profile.example.yaml data/profile.yaml    # then replace with your real data
cp data/sources.example.yaml data/sources.yaml    # then add real Greenhouse board tokens
uv run pytest
```

On Windows PowerShell, use `Copy-Item` in place of `cp`.

Finding Greenhouse board tokens: open a company's careers page. A Greenhouse board URL looks like `boards.greenhouse.io/<token>` or `job-boards.greenhouse.io/<token>`; the last part is the token.

---

## Configuration

All settings live in `.env` (private, gitignored). `.env.example` is the public template.

| Variable | Meaning | Default |
|---|---|---|
| `LLM_PROVIDER` | `anthropic`, `openai` or `gemini` | `anthropic` |
| `LLM_API_KEY` | Your secret key. Never commit it. | empty |
| `LLM_MODEL_SMALL` | Model name for the small tier | empty |
| `LLM_MODEL_STRONG` | Model name for the strong tier | empty |
| `LLM_TIMEOUT_SECONDS` | Wait time for one request | `60` |
| `PROFILE_PATH` | Your private profile | `data/profile.yaml` |
| `OUTPUT_DIR` | Where PDFs go | `data/output` |
| `DATABASE_PATH` | Tracker database | `data/tracker.db` |
| `SOURCES_PATH` | Boards and filters | `data/sources.yaml` |

Model names are never hardcoded. Providers retire models, and the fix is a one-line change in `.env`. Check your provider's current model list, and use a model with enough time to answer: free-tier models can take 45 to 70 seconds for a structured reply, so raise `LLM_TIMEOUT_SECONDS` if calls time out.

---

## Running things

Demo scripts run against real data and the real model, so run them by hand. They are never part of the test suite.

```bash
uv run python scripts/discover_demo.py     # fetch and filter real jobs
uv run python scripts/extract_demo.py      # extract requirements for a few jobs
uv run python scripts/match_demo.py        # extract and match a few jobs
uv run python scripts/pipeline_demo.py     # discover, extract, match and save to the tracker
uv run python scripts/selector_demo.py     # print the selector's choices (no model calls)
uv run python evals/run_matcher_eval.py --delay 5
```

Script names follow the project plan; check the `scripts/` and `evals/` folders for the current list.

---

## Testing

```bash
uv run pytest                      # all tests
uv run pytest tests/test_selector.py -v
uv run ruff check .
uv run ruff format .
```

- No test calls a real model, a real website or the network.
- `FakeProvider` returns canned replies, and `httpx.MockTransport` returns canned job-board replies.
- The tracker is tested on an in-memory database.
- Each guard and validation rule has its own test, and a rejection test checks the reason, not only that some error happened.
- After a test passes, the code is broken on purpose to confirm that the test can fail.
- Real calls find what unit tests cannot: the Gemini timeout unit and the timeout error class were both found by a smoke test.

---

## Repository layout

```
job-agent/
├── README.md
├── AGENTS.md                  Rules for AI coding tools
├── pyproject.toml, uv.lock
├── .env.example
├── data/
│   ├── profile.example.yaml   Fake profile (committed)
│   ├── sources.example.yaml   Placeholder boards (committed)
│   └── roles/                 Role presets (later)
├── docs/
│   ├── architecture.md
│   ├── roadmap.md
│   ├── decisions.md           Why each design choice was made
│   └── implementation-guide.md
├── src/jobagent/
│   ├── config.py              Settings from .env
│   ├── models.py              Pydantic models
│   ├── text_utils.py          clean, numbers (shared by Tailor and Validator)
│   ├── llm/client.py          The only place that calls a provider
│   ├── agents/
│   │   ├── base.py            Generic Agent[InputT, OutputT]
│   │   ├── extractor.py, matcher.py, tailor.py
│   │   └── prompts/           System prompts as text files
│   ├── discovery/             Greenhouse source, filters, HTML to text, service
│   ├── matching/skills.py     Whole-word skill matching
│   ├── tailoring/selector.py  Scoring, selection, order_skills
│   ├── tracking/              SQLAlchemy tables, repository, hashing
│   └── evaluation/            Pure metric functions
├── scripts/                   Manual demo scripts
├── evals/                     Evaluation scripts and labels
└── tests/                     pytest suite
```

Planned additions: `validation/`, `rendering/`, `applying/`, `orchestrator.py`, `cli.py`, and an `app/` folder for the interface.

---

## Development workflow

1. Write the data classes first, then the helper functions, then the main function, then the agent, then a manual demo.
2. Write each test before the code it checks, and watch it fail for the right reason.
3. Create a class when data crosses a function boundary with more than two parts. Create a helper when a block repeats, a function grows past about 40 lines, or one rule needs its own test.
4. Run `uv run ruff format .`, `uv run ruff check .` and `uv run pytest` before every commit.
5. Commit each file separately with its own Conventional Commit message (`feat:`, `fix:`, `test:`, `docs:`). Stage files by name, and check `git status` for secrets first.
6. Record each design choice in `docs/decisions.md`.

`docs/implementation-guide.md` lists, for every step, the order in which to build the classes and helpers and the tests to write for each.

---

## Design decisions

| Decision | Reason |
|---|---|
| Plain code for steps that need no judgment | Cheaper, faster, testable and more reliable than a model |
| Public ATS APIs only | LinkedIn and Indeed prohibit automation and ban accounts |
| Every profile bullet has an id | Lets every generated line be traced and checked |
| Skills compared in code; the model judges fit only | Keeps scores explainable and testable |
| One retry layer; SDK retries off | Prevents one error from causing many calls |
| Model names only in `.env` | A model was retired during the project; the fix was one line of config |
| Agents are plain functions first; LangGraph at Step 10 | Agents stay testable without the framework |
| Selector: 2 to 4 bullets per job and no total limit | Step 9 trims to one page using stored scores, so a total limit would duplicate it |
| `order_skills` matches names only | Profile skill tags are categories, so matching them would promote whole groups |
| Ties go to the earlier bullet | Repeatable results |
| A shared `text_utils.py` | The Tailor's number guard and the Validator's number check must agree on what a number is |
| Free-tier models for development | Zero cost; fake example profile only, because free-tier inputs may be used by the provider |

---

## Known limits and risks

| Risk | Plan |
|---|---|
| Free-tier models are slow (45 to 70 seconds per call) and sometimes overloaded (503 errors) | Delays between eval calls, a longer timeout, and a second model available |
| Free-tier privacy | Use the fake profile for development; consider a paid tier for real use |
| Skill matching does not understand synonyms ("sklearn" is not "scikit-learn") | Accepted for now; an alias list can be added |
| Small evaluation sets and self-written labels | Report as trends; add labeled examples over time |
| Form selectors in the Applier will be fragile | Label-based lookups, saved form fixtures, dry runs and a firm human gate |
| Open: how Step 9 gets bullet scores for trimming | Pass a score dictionary from the `Selection`, or add an optional score to the tailored bullet |
| Open: may Step 9 trim a job below two bullets | Suggested: allow down to one bullet so the page fits |

This project helps a person apply to jobs they chose. It does not apply in bulk, does not bypass CAPTCHAs, and never submits on its own.
