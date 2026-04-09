#!/bin/sh
# Entrypoint for the disTensor console container.
# Derives NGINX_PORT from Railway's PORT variable (falls back to 80).
# Then delegates to the standard nginx entrypoint which handles envsubst.

export NGINX_PORT="${PORT:-${NGINX_PORT:-80}}"

exec /docker-entrypoint.sh "$@"
