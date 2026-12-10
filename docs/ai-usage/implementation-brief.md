# Implementation brief (instructions given to the assistant)

Condensed from the request that started the implementation.

## Build

- Implement the design in `design-notes.md` and follow every requirement of the task brief.
- Python, LangGraph, OpenRouter free models; the `.env` file is left for the OpenRouter key.

## Code rules

- Clean code and common best practices: small modules with one job, clear names,
  dependency injection instead of hidden globals, no dead code.
- Comments: docstrings on modules, classes and public functions; inline comments explain
  *why*, not *what*.
- Logging: meaningful logs for every node and every LLM call (model, latency, failures).
- Good prompts: kept in their own files, easy to review.

## Tests

- Unit tests for the modules and for each LangGraph node.
- Integration tests for the graph flows and the CLI.
- No network in the default test run.

## Terminal app

- User friendly, with colours, options and ASCII art.
- Trace everything: preprocessing steps, which skills the router chose and why, the flow
  through the graph, each skill's input and output, and the final answer in a readable form.

## README

- Short but useful: the design, a flow diagram (LangGraph or hand-drawn), a short
  description of each component, the design decisions, how to install and run, and samples.
- Include everything the task brief asks the README to contain.

## Git

- Feature branches and logical, incremental commits with clear messages.
- Do not add the assistant as a co-author in commits.
