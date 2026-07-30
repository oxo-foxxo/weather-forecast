#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

readonly compose_file="${1:-compose.yaml}"
readonly compose_project="${COMPOSE_PROJECT_NAME:-moscow-weather-smoke}"
readonly -a compose=(docker compose --project-name "${compose_project}" -f "${compose_file}")
export WEATHER_POSTGRES_HOST_PORT="${WEATHER_POSTGRES_HOST_PORT:-0}"
export WEATHER_MINIO_API_HOST_PORT="${WEATHER_MINIO_API_HOST_PORT:-0}"
export WEATHER_MINIO_CONSOLE_HOST_PORT="${WEATHER_MINIO_CONSOLE_HOST_PORT:-0}"
export WEATHER_MLFLOW_HOST_PORT="${WEATHER_MLFLOW_HOST_PORT:-0}"
export WEATHER_AIRFLOW_HOST_PORT="${WEATHER_AIRFLOW_HOST_PORT:-0}"
export WEATHER_API_HOST_PORT="${WEATHER_API_HOST_PORT:-0}"

cleanup() {
    "${compose[@]}" --profile core down --volumes --remove-orphans
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "Required command is unavailable: $1" >&2
        exit 127
    }
}

main() {
    local api_endpoint

    require_command docker
    require_command curl
    [[ -f .env ]] || cp .env.example .env
    trap cleanup EXIT

    "${compose[@]}" --profile core config --quiet
    "${compose[@]}" --profile core up \
        --detach --build --wait --wait-timeout 600
    "${compose[@]}" --profile core exec -T weather-api \
        alembic upgrade head
    "${compose[@]}" --profile core exec -T weather-api \
        weatherctl bootstrap mark-infrastructure-ready
    api_endpoint="$("${compose[@]}" --profile core port weather-api 8000)"
    api_endpoint="${api_endpoint/0.0.0.0/127.0.0.1}"
    curl --fail --silent --show-error "http://${api_endpoint}/health/live"
    "${compose[@]}" --profile core exec -T weather-api \
        weatherctl bootstrap status --json
}

main "$@"
