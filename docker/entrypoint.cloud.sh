#!/bin/sh
# Entrypoint for the shared disTensor cloud image.
# SERVICE_TYPE env var selects which process to run.
#
# The API service runs Alembic migrations automatically before starting.
# This is safe because Alembic uses a lock table to prevent concurrent
# migrations, and `upgrade head` is a no-op when already at the latest
# revision.

set -e

run_migrations() {
  echo "Running Alembic migrations..."
  cd /app/distensor/cloud/db && alembic upgrade head
  cd /app
  echo "Migrations complete."
}

case "${SERVICE_TYPE}" in
  api)
    run_migrations
    echo "Starting API server on port ${PORT:-8000}"
    exec python -m distensor.cloud.api.main --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  hub)
    # TLS termination — when DISTENSOR_HUB_TLS_CERT and DISTENSOR_HUB_TLS_KEY
    # carry full PEM payloads (typical for hosted deployments where the cert
    # is stored as an env var rather than mounted as a file), materialize
    # them on the writable temp dir and pass paths to the hub. Both must be
    # set together; passing only one is a configuration error and we exit
    # rather than silently fall back to plaintext.
    HUB_TLS_FLAGS=""
    if [ -n "${DISTENSOR_HUB_TLS_CERT}" ] || [ -n "${DISTENSOR_HUB_TLS_KEY}" ]; then
      if [ -z "${DISTENSOR_HUB_TLS_CERT}" ] || [ -z "${DISTENSOR_HUB_TLS_KEY}" ]; then
        echo "ERROR: DISTENSOR_HUB_TLS_CERT and DISTENSOR_HUB_TLS_KEY must be set together" >&2
        exit 1
      fi
      mkdir -p /tmp/distensor-tls
      printf '%s\n' "${DISTENSOR_HUB_TLS_CERT}" > /tmp/distensor-tls/hub.crt
      printf '%s\n' "${DISTENSOR_HUB_TLS_KEY}" > /tmp/distensor-tls/hub.key
      chmod 600 /tmp/distensor-tls/hub.key
      HUB_TLS_FLAGS="--tls-cert /tmp/distensor-tls/hub.crt --tls-key /tmp/distensor-tls/hub.key"
      echo "Hub TLS termination enabled (cert from DISTENSOR_HUB_TLS_CERT)"
    fi

    if [ "${DISTENSOR_AUTH_ENABLED}" = "1" ]; then
      echo "Starting Hub (auth enabled) on port ${PORT:-50051}"
      exec python -m distensor.hub --port "${PORT:-50051}" ${HUB_TLS_FLAGS}
    else
      echo "Starting Hub (no auth) on port ${PORT:-50051}"
      exec python -m distensor.hub --port "${PORT:-50051}" --no-auth ${HUB_TLS_FLAGS}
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
