# disTensor provider node — CPU-only image.
#
# Installs distensor + distensor-server + distensor-tui from the cloud
# PEP 503 index (https://<cloud-api>/install/simple/). Transitive
# dependencies (torch, safetensors, psutil, ...) come from PyPI via
# --extra-index-url.
#
# Build:
#   docker build \
#     --build-arg DISTENSOR_VERSION=0.1.0 \
#     --build-arg DISTENSOR_INDEX_URL=https://<cloud-api>/install/simple/ \
#     -t distensor-provider:local \
#     distributions/docker/
#
# Run (minimum):
#   docker run --rm -it \
#     -e DISTENSOR_HUB_ENDPOINT=<host>:<port> \
#     -e DISTENSOR_API_KEY=dt_p_... \
#     ghcr.io/don-arash/distensor-provider:latest
#
# TLS against a self-signed hub:
#   -e DISTENSOR_HUB_CA_URL=https://<cloud-api>/install/hub-ca.pem
# or mount a CA bundle and set DISTENSOR_HUB_TLS_CA=/path/in/container.

FROM python:3.12-slim

ARG DISTENSOR_VERSION=0.1.0
ARG DISTENSOR_INDEX_URL=https://api-development-205c.up.railway.app/install/simple/
ARG DISTENSOR_EXTRA_INDEX_URL=https://pypi.org/simple/
# Trusted-host override for plain-HTTP dev indexes (e.g. a locally-running
# cloud API at http://host.docker.internal:8000/install/simple/). Leave
# empty for production TLS-fronted deployments.
ARG DISTENSOR_PIP_TRUSTED_HOST=
# CPU-only torch. GPU variants will override this in PR #2.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TERM=xterm-256color \
    DISTENSOR_DEVICE=auto \
    DISTENSOR_STATUS_PORT=50054

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install torch first from the CPU-only index so the CUDA-bundled wheels
# from PyPI don't get pulled as a transitive dep (~5 GB otherwise).
RUN pip install --index-url "${TORCH_INDEX_URL}" "torch>=2.0"

RUN pip install \
        --index-url "${DISTENSOR_INDEX_URL}" \
        --extra-index-url "${DISTENSOR_EXTRA_INDEX_URL}" \
        ${DISTENSOR_PIP_TRUSTED_HOST:+--trusted-host ${DISTENSOR_PIP_TRUSTED_HOST}} \
        "distensor==${DISTENSOR_VERSION}" \
        "distensor-server==${DISTENSOR_VERSION}" \
        "distensor-tui==${DISTENSOR_VERSION}"

EXPOSE 50054

CMD ["distensor-server", "run"]
