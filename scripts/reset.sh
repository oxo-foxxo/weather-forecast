#!/bin/sh
set -eu

if [ "${CONFIRM:-}" != "destroy-local-data" ]; then
  echo "Refusing to delete volumes. Run: CONFIRM=destroy-local-data make reset" >&2
  exit 2
fi

docker compose --profile core down --volumes --remove-orphans
