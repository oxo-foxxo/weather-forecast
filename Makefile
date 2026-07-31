.DEFAULT_GOAL := help

.PHONY: help install bootstrap ml-bootstrap demo up up-observability down reset migrate \
	lint format typecheck test test-unit test-integration test-e2e backfill train replay \
	forecast forecast-compare model-performance evaluate doctor logs

help:
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z_-]+:.*## / {printf "%-24s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install locked development dependencies
	uv sync --frozen --extra dev --extra airflow

bootstrap: ## Bootstrap local infrastructure without training models
	./scripts/bootstrap.sh

ml-bootstrap: ## Run the resumable ML bootstrap
	docker compose --profile core exec -T weather-api weatherctl bootstrap run

demo: ## Bootstrap infrastructure and the reduced ML profile
	WEATHER_CONFIG_PROFILE=demo $(MAKE) bootstrap
	WEATHER_CONFIG_PROFILE=demo $(MAKE) ml-bootstrap

up: ## Start core services
	docker compose --profile core up --detach

up-observability: ## Start core and observability services
	docker compose --profile core --profile observability up --detach

down: ## Stop services without deleting data
	docker compose --profile core --profile observability down

reset: ## Delete local persistent data with CONFIRM=destroy-local-data
	./scripts/reset.sh

migrate: ## Apply application database migrations
	docker compose --profile core exec -T weather-api alembic upgrade head

lint: ## Run Ruff lint checks
	uv run ruff check .

format: ## Format Python sources
	uv run ruff format .

typecheck: ## Run strict mypy
	uv run mypy

test: ## Run all local tests
	uv run pytest

test-unit: ## Run unit tests
	uv run pytest tests/unit

test-integration: ## Run integration tests
	uv run pytest tests/integration

test-e2e: ## Run end-to-end tests
	uv run pytest tests/e2e

backfill: ## Backfill configured historical interval
	docker compose --profile core exec -T weather-api weatherctl data backfill
	docker compose --profile core exec -T weather-api weatherctl data build-targets

train: ## Train all target groups
	docker compose --profile core exec -T weather-api weatherctl train all

replay: ## Run operational replay
	docker compose --profile core exec -T weather-api weatherctl replay run --mode full

forecast: ## Create next-day forecast
	docker compose --profile core exec -T weather-api weatherctl forecast create

forecast-compare: ## Compare the latest forecast with available reference actuals
	docker compose --profile core exec -T weather-api weatherctl forecast compare $(if $(DATE),--date $(DATE))

model-performance: ## Show champion holdout accuracy against the naive baseline
	docker compose --profile core exec -T weather-api weatherctl models performance

evaluate: ## Evaluate available issued forecasts
	docker compose --profile core exec -T weather-api weatherctl evaluate $(if $(START),--start $(START)) $(if $(END),--end $(END))

doctor: ## Verify infrastructure connectivity
	docker compose --profile core exec -T weather-api weatherctl stack doctor

logs: ## Follow core service logs
	docker compose --profile core logs --follow --tail=200
