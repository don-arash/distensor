FROM python:3.11-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

ARG DISTENSOR_INDEX_URL=https://console-development-b927.up.railway.app/api/install/simple/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install \
        --extra-index-url "${DISTENSOR_INDEX_URL}" \
        distensor \
        distensor-server \
        distensor-tui

ENV TERM=xterm-256color \
    DISTENSOR_HUB_ENDPOINT=yamabiko.proxy.rlwy.net:33131 \
    DISTENSOR_DEVICE=cpu \
    DISTENSOR_STATUS_PORT=50054

EXPOSE 50054

CMD ["distensor-server", "run"]
