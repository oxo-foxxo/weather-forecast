#!/bin/sh
set -eu

command -v docker >/dev/null 2>&1 || {
  echo "docker is required" >&2
  exit 1
}
docker compose version >/dev/null 2>&1 || {
  echo "docker compose is required" >&2
  exit 1
}

if [ ! -f .env ]; then
  cp .env.example .env
fi

docker compose --profile core up --detach --build --wait --wait-timeout 300
docker compose --profile core exec -T weather-api alembic upgrade head
docker compose --profile core exec -T weather-api weatherctl bootstrap mark-infrastructure-ready
docker compose --profile core exec -T weather-api weatherctl stack doctor
