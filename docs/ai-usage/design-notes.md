# Design notes (specification given to the assistant)

Condensed from the design discussion that preceded the implementation.

## Scope

- Follow the task brief: four skills, up to two per prompt, LangGraph, structured
  (Pydantic) routing output, a real tool for the calculator, Persian support, free-tier
  models of at most 35B parameters.
- CLI only. No memory between requests and no web API: both are out of scope in the brief;
  they belong in the README's production roadmap instead.

## Flow

1. **Preprocess (code):** Persian normalization, language detection, numeric signals.
2. **Router (small model):** returns a plan of up to two steps; each step has a skill, a
   short instruction, `depends_on` and, for translation, a target language.
3. **Plan guard (code):** validate the plan and look for signs it is wrong. If it looks
   wrong, ask the bigger model once (cascade). No always-on second LLM as a verifier: it
   doubles the cost, and similar models share the same blind spots.
4. **Dispatcher:** the planner decides the order; execution follows the dependencies.
   Steps whose dependency is done start together via `Send` (parallel); a chain runs in two
   waves. Derive the mode from `depends_on` instead of a separate "parallel/sequential"
   field that could contradict it.
5. **Skills:** summarizer, translator, general chat (LLM), calculator (LLM writes the
   expression, a tool computes it; private subgraph so parallel branches do not mix state).
6. **Finalizer (code):** merge results without another LLM call.

## Models

- Router: a small, fast model, because routing is a four-label decision. Candidate:
  Gemma 4 26B A4B (25.2B total / 3.8B active). Compare with Gemma 4 31B on the eval set.
- Skills and escalation: Gemma 4 31B (dense, strong multilingual, good Persian).
- Backup on errors: Nemotron 3.5 Lightning (different family, 30B total).
- Rejected: Nemotron 3 Ultra and Nemotron 3.5 Super (over 35B total); Perplexity Decider
  and ScaleDown Toolcall (parameter counts not published, not chat-completion models).
- Count total parameters for mixture-of-experts models.

## Prompting

- Instructions, schemas and few-shots in English; the user's text is never translated
  first (extra calls, worse Persian summaries, breaks the translator).
- Router few-shots must include Persian; evaluation prompts must not copy them.
- Delimit the user's text so embedded instructions are treated as data.

## Fallback

- No skill matches: general chat, which explains its limits.
- Input missing: a self-contained clarification (no memory, so the user resends).
- Router invalid twice: general chat.

## Evaluation

- 10 to 15 prompts: clear, ambiguous, multi-skill, Persian; measure the router alone.
- Spread live runs over the free quota (50 requests per day).
