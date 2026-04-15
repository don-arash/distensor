FROM python:3.11-slim

# This image installs distensor + distensor-server + distensor-tui from
# locally-built wheels (not the published cloud index), so that any local
# code change is picked up by the next `docker compose build` without
# needing to republish to the cloud install endpoint. Run `uv build --wheel`
# in the repo root, in distributions/server, and in distributions/tui
# before building this image. The Makefile target `make tui-providers-build`
# wraps both steps.
#
# The dev hub CA (public half) is also baked in from secrets/hub/hub.crt
# so the worker can verify the Railway hub's self-signed cert when
# connecting through the TCP proxy. Generate it once with
# scripts/gen_dev_hub_cert.sh — it is gitignored.

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy wheels into the image. Build context is the repo root.
COPY dist/distensor-0.1.0-py3-none-any.whl /tmp/wheels/
COPY distributions/server/dist/distensor_server-0.1.0-py3-none-any.whl /tmp/wheels/
COPY distributions/tui/dist/distensor_tui-0.1.0-py3-none-any.whl /tmp/wheels/

RUN pip install /tmp/wheels/distensor-0.1.0-py3-none-any.whl \
                /tmp/wheels/distensor_server-0.1.0-py3-none-any.whl \
                /tmp/wheels/distensor_tui-0.1.0-py3-none-any.whl \
    && rm -rf /tmp/wheels

# Bake in the dev hub CA so the worker can verify the Railway hub's
# self-signed cert. The corresponding private key never leaves
# secrets/hub/ — it is uploaded as a Railway env var separately.
COPY secrets/hub/hub.crt /etc/distensor/hub-ca.pem

ENV TERM=xterm-256color \
    DISTENSOR_HUB_ENDPOINT=yamabiko.proxy.rlwy.net:33131 \
    DISTENSOR_DEVICE=cpu \
    DISTENSOR_STATUS_PORT=50054 \
    DISTENSOR_HUB_TLS=1 \
    DISTENSOR_HUB_TLS_CA=/etc/distensor/hub-ca.pem

EXPOSE 50054

CMD ["distensor-server", "run"]
