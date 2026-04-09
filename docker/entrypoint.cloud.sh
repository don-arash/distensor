#!/bin/sh
# Entrypoint for the shared disTensor cloud image.
# SERVICE_TYPE env var selects which process to run.

set -e

case "${SERVICE_TYPE}" in
  api)
    echo "Starting API server on port ${PORT:-8000}"
    exec python -m distensor.cloud.api.main --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  hub)
    if [ "${DISTENSOR_AUTH_ENABLED}" = "1" ]; then
      echo "Starting Hub (auth enabled) on port ${PORT:-50051}"
      exec python -m distensor.hub --port "${PORT:-50051}"
    else
      echo "Starting Hub (no auth) on port ${PORT:-50051}"
      exec python -m distensor.hub --port "${PORT:-50051}" --no-auth
    fi
    ;;
  migrate)
    echo "Running Alembic migrations"
    cd /app/distensor/cloud/db && exec alembic upgrade head
    ;;
  *)
    echo "Unknown SERVICE_TYPE: ${SERVICE_TYPE}" >&2
    echo "Valid values: api, hub, migrate" >&2
    exit 1
    ;;
esac
