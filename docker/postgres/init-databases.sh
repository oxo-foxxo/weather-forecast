#!/bin/sh
set -eu

psql --set ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  --set weather_password="$WEATHER_DATABASE_PASSWORD" \
  --set mlflow_password="$MLFLOW_DATABASE_PASSWORD" \
  --set airflow_password="$AIRFLOW_DATABASE_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE weather LOGIN PASSWORD %L', :'weather_password')
WHERE NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'weather')\gexec
SELECT format('CREATE ROLE mlflow LOGIN PASSWORD %L', :'mlflow_password')
WHERE NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'mlflow')\gexec
SELECT format('CREATE ROLE airflow LOGIN PASSWORD %L', :'airflow_password')
WHERE NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'airflow')\gexec
SELECT 'CREATE DATABASE weather OWNER weather'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'weather')\gexec
SELECT 'CREATE DATABASE mlflow OWNER mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec
SELECT 'CREATE DATABASE airflow OWNER airflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'airflow')\gexec
SQL
