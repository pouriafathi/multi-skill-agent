.PHONY: install test test-live lint format chat eval eval-compare docker

install:        ## Create .venv and install the project with dev tools
	uv sync --extra dev --extra rtl

test:           ## Unit and integration tests (no network)
	uv run pytest

test-live:      ## Smoke tests against OpenRouter (uses ~5 free requests)
	uv run pytest -m live

lint:           ## Static checks
	uv run ruff check src tests
	uv run ruff format --check src tests

format:         ## Auto-format
	uv run ruff format src tests

chat:           ## Interactive chat with the full trace
	uv run skill-agent chat

eval:           ## Skill-detection accuracy with the final prompt
	uv run skill-agent eval --update-readme

eval-compare:   ## Router prompt v1 vs v2 (about twice the API calls)
	uv run skill-agent eval --compare --update-readme

docker:         ## Build the Docker image
	docker build -t skill-agent .
