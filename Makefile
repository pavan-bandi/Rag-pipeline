.PHONY: help up down logs build api-shell worker-shell test lint typecheck seed eval init-schema

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' Makefile | awk 'BEGIN{FS=":.*?## "}{printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

up: ## Start the full stack
	docker compose up -d --build

down: ## Stop and remove containers (keeps data)
	docker compose down

nuke: ## Stop and wipe persisted data
	docker compose down -v
	rm -rf .data/

logs: ## Tail logs
	docker compose logs -f --tail=200

build: ## Rebuild API and worker images
	docker compose build api worker

api-shell:
	docker compose exec api bash

worker-shell:
	docker compose exec worker bash

init-schema: ## Create Weaviate collection + Postgres tables
	docker compose exec api python -m rag.storage.bootstrap

seed: ## Load demo corpus
	docker compose exec api python -m scripts.seed_demo_corpus

eval: ## Run RAG triad evaluation
	docker compose exec api python -m scripts.run_eval

test:
	docker compose exec api pytest -q

lint:
	ruff check src tests

typecheck:
	mypy src
