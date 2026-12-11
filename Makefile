.DEFAULT_GOAL := help
.PHONY: help env up down logs test lint e2e user evals

help: ## Show this list
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 10

env: ## Create .env with fresh secrets (never overwrites one)
	@test ! -e .env || { echo ".env already exists"; exit 1; }
	@umask 077; sed -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$$(openssl rand -hex 24)|" \
	  -e "s|^ENCRYPTION_KEY=.*|ENCRYPTION_KEY=$$(openssl rand -base64 32 | tr '+/' '-_')|" .env.example > .env
	@echo "Created .env"

up: ## Build and start everything on http://localhost:8080
	docker compose up -d --build --wait

down: ## Stop everything and keep the data
	docker compose down

logs: ## Follow the API and worker logs
	docker compose logs -f api worker

test: ## Run unit and integration tests against throwaway containers
	./scripts/test.sh

lint: ## Lint and type-check everything
	cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy
	cd validator && uv run ruff check . && uv run ruff format --check . && uv run mypy service.py
	cd frontend && npm run lint && npx tsc -b

e2e: ## Run the browser test against the running app (needs demo mode)
	cd frontend && npm run e2e

user: ## Create an account: make user EMAIL=you@example.com
	docker compose run --rm api python -m app.accounts "$(EMAIL)"

evals: ## Score live output on the eval scenarios (needs GEMINI_API_KEY, costs tokens)
	docker compose run --rm -v ./evals:/srv/evals:ro worker python -m app.evals /srv/evals/scenarios.yaml
