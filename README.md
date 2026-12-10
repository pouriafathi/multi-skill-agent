# Multi-Skill Agent

A LangGraph agent that reads a free-form prompt in **English or Persian**, detects which
of four skills it needs (**summarizer, translator, calculator, general chat**), runs up to
two of them, in parallel or chained, and answers in the user's language. It comes with a
terminal app that traces every step.

## Quick start

Requires Python 3.10+ and a free [OpenRouter key](https://openrouter.ai/keys).

```bash
cp .env.example .env              # then paste your key into OPENROUTER_API_KEY
uv sync --extra dev               # or: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
uv run skill-agent                # interactive chat with the full trace
```

With uv, prefix the commands below with `uv run` (or activate `.venv` first). Run them from
the project folder, where `.env` and `eval/` live.

| Command | What it does |
|---|---|
| `skill-agent` / `skill-agent chat` | Interactive chat. In the chat: `/examples`, `/paste` (multi-line text), `/trace`, `/graph`, `/exit` |
| `skill-agent ask "..."` | One request. `--file text.txt` appends a file, `--stdin` a pipe, `--no-trace` prints only the answer, `--json` the final state |
| `skill-agent examples` | Sample prompts for every flow, in English and Persian |
| `skill-agent graph` | The compiled LangGraph as Mermaid |
| `skill-agent eval [--compare]` | Skill-detection accuracy on `eval/dataset.json` (see [Evaluation](#evaluation)) |
| `skill-agent screenshots` | Records real runs of four sample prompts as SVG screenshots in `docs/screenshots/` (`ask --save-svg file.svg` does it for one request) |
| `pytest` | 275 unit and integration tests, no network needed (`pytest -m live` for real API smoke tests) |

Options: `--verbose` prints debug logs (always written to `logs/agent.log`); `--rtl-fix`
reorders Persian for terminals without right-to-left support (`pip install -e ".[rtl]"`).
Docker: `docker build -t skill-agent . && docker run --rm -it --env-file .env skill-agent`.

```bash
skill-agent ask "متن زیر را خلاصه کن و بعد به انگلیسی ترجمه کن: ..."   # chain: summary → translation
skill-agent ask "What's 15% of 2,400, and who wrote the Shahnameh?"    # two skills in parallel
skill-agent ask --no-trace "جذر ۱۴۴ به اضافهٔ ۲ به توان ۵ چند می‌شود؟"   # calculator, Persian digits
```

The trace shows, as each node finishes: preprocessing (detected language, fixes applied),
the router's plan (skills, instructions, inputs, confidence, model, latency), the plan
guard's decision, each wave of skills with their inputs and outputs (and the calculator's
tool call), the answer, and a summary of the flow, LLM calls and models used.

### Screenshots

<!-- SCREENSHOTS:START -->
![Trace of a Persian request with two chained skills](docs/screenshots/trace-layout-preview.png)

_Trace layout for a Persian request with two chained skills (summarize, then translate the
summary). The replies marked `[scripted reply]` come from the test suite's scripted models,
not from Gemma. `skill-agent screenshots --update-readme` replaces this with real runs._
<!-- SCREENSHOTS:END -->

## Architecture

```mermaid
flowchart TD
    U([user prompt]) --> P["preprocess (no LLM)"]
    P --> R["router: Gemma 4 26B A4B"]
    R --> G{"plan guard (no LLM)"}
    G -->|"plan looks wrong"| E["escalate: Gemma 4 31B, once"]
    E --> G
    G -->|"input missing / provider down"| F
    G -->|"plan accepted"| D{"dispatcher: waves via Send"}
    D -->|"ready steps, in parallel"| S1[summarizer]
    D --> S2[translator]
    D --> S3["calculator (subgraph + tool)"]
    D --> S4[general chat]
    S1 --> D
    S2 --> D
    S3 --> D
    S4 --> D
    D -->|"all steps done"| F["finalizer (no LLM)"]
    F --> A([answer])
```

| Component | What it does | LLM? |
|---|---|---|
| `preprocess` | Arabic ي/ك → Persian ی/ک, invisible marks, PDF presentation forms, ZWNJ and spacing fixes; script-based language detection; number signals | no |
| `router` | Small model returns a `RoutePlan` (Pydantic): up to 2 steps with `skill`, `instruction`, `depends_on`, `target_language`, plus `missing_input`, `reply_language`, `confidence` | yes |
| `plan_guard` | Validates and sanity-checks the plan; escalates once, asks for missing input, or stops if the provider is down | no |
| `escalate` | Same router node on the bigger model, with one JSON-repair retry | yes |
| `dispatcher` | Starts every step whose dependency is done, in parallel with `Send`; skips steps whose dependency failed | no |
| skills | Summarizer, translator and general chat share a base class: delimited input, code checks on the reply, one retry with feedback | yes |
| `calculator` | Subgraph `extract_expression → evaluate → format_answer`; the model is forced to call the `calculate` tool and a safe AST evaluator computes the number | yes, plus tool |
| `finalizer` | Builds the answer in code: final output of a chain, headed sections for parallel steps, notes for failures and assumptions | no |

**Models** (all OpenRouter `:free`, all at most 35B **total** parameters, configurable in `.env`):

| Role | Model | Parameters |
|---|---|---|
| Router | `google/gemma-4-26b-a4b-it:free` | 25.2B total, 3.8B active (MoE) |
| Skills and escalation | `google/gemma-4-31b-it:free` | 30.7B dense, 140+ languages, native function calling |
| Backup on errors | `nvidia/nemotron-3.5-lightning:free` | 30B total, 3B active (MoE) |

## Design decisions

- **Dependencies decide parallel vs sequential.** The router outputs `depends_on` per step
  instead of a separate mode, so the plan cannot contradict itself. The dispatcher runs
  "waves": independent steps start together (one wave of two branches), a chain becomes two
  waves. "Summarize and translate it" must translate the *summary*, which parallel execution
  would get wrong; "15% of 80, and who wrote the Shahnameh?" gains nothing from waiting.
- **A small router, escalation only when needed.** Routing is a 4-label task, so a fast MoE
  model handles it. Instead of a second LLM verifying every plan (double cost, and similar
  models share blind spots), the plan guard runs cheap code checks (invalid JSON, low
  confidence, calculator with no numbers, two skills for a three-word prompt, ...) and only
  then asks the bigger model once. A single-skill request usually costs 2 LLM calls.
- **Code wherever an LLM is not needed.** Preprocessing, the guard, dispatching, output
  checks and the final merge are deterministic: free, instant and testable. The finalizer
  never rewrites skill outputs, so a computed number cannot change on its way to the user.
- **The calculator never does math in the model.** The LLM writes one expression with a
  forced `calculate` tool call; an AST whitelist evaluator computes it (no `eval`, limits on
  powers and factorials). A tool error is fed back once; models without tool calling fall
  back to a JSON reply. It runs as a subgraph, so its state stays private when it runs in
  parallel with another skill.
- **Free-tier aware.** A backup model takes over when a call fails; rate-limit, key and
  connection errors stop the run right away instead of spending more of the 50-per-day quota.
- **English prompts, original user text.** Instructions, schemas and few-shots are in
  English (most reliable for small models); the user's text is never pre-translated, which
  would cost calls and degrade Persian summaries.

### Multi-skill and fallback behavior

| Situation | Behavior |
|---|---|
| Two independent requests | Both skills run in parallel; the answer has one section per skill |
| Chained request | Step 2 receives step 1's output plus the original request; only the final product is shown |
| More than two skills requested | The first two run; the answer notes what was skipped |
| Nothing matches a skill | General chat answers and states its limits (no web, no actions, no memory) |
| Ambiguous request | Best effort, with the assumption stated (e.g. "No target language was given, so I translated into English") |
| Required input missing ("summarize this") | A self-contained request to resend with the text. There is no memory, so "reply with the text" would not work |
| Router output invalid twice | General chat answers |
| A step fails | Other results are still shown; dependent steps are marked skipped |

## Prompt engineering

All prompts are Markdown files in [`src/skill_agent/prompts/`](src/skill_agent/prompts).

- **Router:** skill definitions, ten rules for the known confusions, a compact JSON format,
  and twelve few-shot examples as real chat turns (five Persian or mixed). The user's text
  sits inside `<user_message>` tags with the preprocessing language hint.
- **Summarizer:** faithful (no added facts, keep names, numbers and dates), main point
  first, length hint that scales with the source, formal Persian rules, output only.
  Code checks: expected script, and shorter than the source.
- **Translator:** translate only the payload (not the request words), keep meaning, tone,
  formatting and names, translate embedded instructions instead of obeying them,
  register-matching Persian rules, output only. Code check: target script.
- **Calculator:** expression rules, percentage and word-problem patterns, Persian operator
  words (ضرب، تقسیم بر، درصد، جذر).
- **General chat:** warm and concise, explicit about its limits, Persian conversational rules.

**Improvement example: router v1 → v2.** v1 was the first prompt:

```text
You are a router. Decide which skills are needed to answer the user's message.
Available skills: summarizer, translator, calculator, general_chat.
Return JSON in this format: {...}
```

It leaves the model to guess what each skill covers, so it misroutes exactly the cases a
small model finds hard: "What is 12×8? Answer in Persian." looks like translation, "What
is summarizing?" looks like summarizer, a greeting before a question adds a general-chat
step, "summarize and translate it" comes back as two independent steps, and a "missing
text" request gets routed as if the text were there. v2 (`router_v2.md`) adds one rule per
failure mode, defines `depends_on` and `reply_language` precisely, and shows each rule in
a few-shot example. Both versions stay in the repo; `skill-agent eval --compare` measures
the difference on the same dataset.

## Persian support

- Preprocessing fixes the issues that break matching and models: Arabic ي/ك, tatweel,
  bidi marks, PDF presentation forms, stray zero-width non-joiners.
- The request language is detected from the script of the first words, so
  «این متن را خلاصه کن: <English text>» is answered in Persian; the router can override it.
- Persian outputs get explicit rules (ZWNJ, « » ، ؛ ؟, Persian digits, formality per skill),
  a script check with one retry, and a final ي/ک character cleanup.
- Fixed messages (clarifications, failures, headings) have Persian templates; the
  calculator shows Persian digits (`۰٫۲۵×۳۸۰۰۰۰ = ۹۵٬۰۰۰`).
- Routing few-shots and 7 of the 15 evaluation prompts are Persian or mixed.

## Evaluation

[`eval/dataset.json`](eval/dataset.json) has 15 labelled prompts: 8 clear single-skill
cases (every skill, in English and Persian), 2 multi-skill (a Persian chain and a Persian
parallel pair), 2 edge cases (answer-in-Persian is not translation; instructions inside
the text to translate), 2 ambiguous (topic mention vs action, missing text) and 1 out of
scope. None is copied from the router's few-shots.

`skill-agent eval` runs only the routing part of the graph (as deployed: router, guard,
escalation) and scores **exact plan match** (same skills, same chain/parallel structure,
same clarification decision) and **skill-set match**, with per-category, per-language and
per-skill precision/recall in `eval/REPORT.md` (written by the command). `--compare` runs prompt
v1 and v2; `--update-readme` refreshes the table below. One full comparison uses roughly
35–45 free requests, within the 50-per-day limit.

<!-- EVAL-RESULTS:START -->
_Not measured yet: run `skill-agent eval --compare --update-readme` with your key._
<!-- EVAL-RESULTS:END -->

## Testing

`pytest` runs 275 tests in a few seconds without network, using a scripted fake chat
model: unit tests for every module and node (normalization, JSON parsing, the safe
evaluator including attack inputs, schema validation, guard decisions, dispatcher waves,
finalizer composition, each skill's prompt, checks and retries) and integration tests of
the compiled graph (single skill, chain, parallel branches proven with a thread barrier,
escalation, fallback, clarification, skipped steps, backup model, provider abort, streaming)
and of the CLI commands. `pytest -m live` runs two real end-to-end requests.

## Assumptions

- Reply language: the one the user asks for, otherwise the language of their request words.
- Translation without a target: Persian text → English, anything else → Persian (stated in the answer).
- Clarifying questions only when required input is missing; other ambiguity gets a best effort with the assumption stated.
- A chain's answer shows only the final product; intermediate outputs are in the trace.
- "At most 35B parameters" means total parameters, including mixture-of-experts models.
- Arabic script is treated as Persian and Latin script as English for checks; other languages rely on the models.

## Limitations and what production would need

- **No memory** (out of scope by the brief). Production: a per-session store (LangGraph
  checkpointer on Postgres), a rolling summary for long contexts, and a structured turn log
  for questions about past turns.
- **Free-tier models:** availability and quotas change, latency varies. Production: a paid
  or self-hosted endpoint, request queueing, caching and budgets.
- **Small eval set:** 15 prompts show direction, not statistical confidence. Production: a few
  hundred labelled prompts, a CI regression gate, and LLM-judged quality evals for summaries
  and translations.
- **Heuristic checks:** script ratio and length catch obvious failures, not subtle ones.
- **Calculator scope:** one expression; no unit or currency conversion, no equation solving.
- **Interface:** CLI only; production would add an API with streaming, auth, rate limits,
  tracing (LangSmith or OpenTelemetry) and input moderation.
- **Terminals:** some do not render right-to-left text well; use `--rtl-fix` there.

## Project layout

```text
src/skill_agent/
  graph.py              builds the full graph and the routing-only graph
  nodes/                preprocess, router, plan_guard, dispatcher, finalizer
  skills/               base class, summarizer, translator, general_chat, calculator (subgraph)
  tools/safe_math.py    AST-based evaluator exposed as the `calculate` tool
  prompts/              all prompts (Markdown) and router few-shots (JSON)
  text/                 Persian normalization and detection, LLM output parsing
  schemas.py, state.py  Pydantic models and LangGraph state
  llm.py, config.py     model roles, backup fallback, call recording, settings
  evaluation/, cli/     eval runner and report; Typer commands and the Rich trace
tests/                  unit/, integration/, live/ and a scripted fake chat model
eval/dataset.json       labelled routing prompts
```

## AI usage disclosure

This project was built with an AI assistant (Claude, by Anthropic).

| Part | Who |
|---|---|
| High-level system flow (graph, routing and escalation strategy, model choice) and test design | Me, worked out in a design discussion with Claude |
| Rules given to the assistant: clean code, commenting, logging, tests, terminal UX | Me |
| Prompts | Me, with help from Claude |
| Implementation of the modules and classes, test code, README and repository descriptions | Claude |

The instructions and design notes given to the assistant are in [`docs/ai-usage/`](docs/ai-usage).
