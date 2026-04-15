#!/usr/bin/env bash
# Generate a self-signed TLS cert for the development hub.
#
# Output goes to secrets/hub/, which is gitignored. The PEM cert (public)
# is also copied to distensor/cloud/api/assets/hub-ca.pem so the cloud
# install router can serve it to providers via /install/hub-ca.pem at
# build time. The private key NEVER leaves secrets/hub/ — it is uploaded
# to the deployment as an env var separately.
#
# Usage:
#   ./scripts/gen_dev_hub_cert.sh                          # default SANs
#   HUB_HOST=other.proxy.rlwy.net ./scripts/gen_dev_hub_cert.sh
#
# After running:
#   railway service hub
#   railway variables --set "DISTENSOR_HUB_TLS_CERT=$(cat secrets/hub/hub.crt)"
#   railway variables --set "DISTENSOR_HUB_TLS_KEY=$(cat secrets/hub/hub.key)"
#   railway redeploy

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/secrets/hub"
ASSETS_CA_PATH="${REPO_ROOT}/distensor/cloud/api/assets/hub-ca.pem"

# Default SANs cover the current Railway dev TCP-proxy hostname + localhost.
# Override via HUB_HOST when the proxy hostname rotates.
HUB_HOST="${HUB_HOST:-yamabiko.proxy.rlwy.net}"
DAYS="${DAYS:-365}"

mkdir -p "${OUT_DIR}"

CONFIG_FILE="$(mktemp)"
trap 'rm -f "${CONFIG_FILE}"' EXIT

cat > "${CONFIG_FILE}" <<EOF
[req]
distinguished_name = req_distinguished_name
x509_extensions = v3_req
prompt = no

[req_distinguished_name]
CN = ${HUB_HOST}
O  = disTensor
OU = dev hub TLS

[v3_req]
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt_names

[alt_names]
DNS.1 = ${HUB_HOST}
DNS.2 = localhost
DNS.3 = hub
IP.1  = 127.0.0.1
EOF

openssl req -x509 -newkey rsa:4096 -sha256 \
  -keyout "${OUT_DIR}/hub.key" \
  -out "${OUT_DIR}/hub.crt" \
  -days "${DAYS}" -nodes \
  -config "${CONFIG_FILE}" >/dev/null 2>&1

chmod 600 "${OUT_DIR}/hub.key"
chmod 644 "${OUT_DIR}/hub.crt"

# Mirror the public cert into the cloud assets dir so the install
# router (and any provider running `pip install distensor-server`)
# can pull it via /install/hub-ca.pem. Only the public half travels.
mkdir -p "$(dirname "${ASSETS_CA_PATH}")"
cp "${OUT_DIR}/hub.crt" "${ASSETS_CA_PATH}"

echo "✓ Wrote ${OUT_DIR}/hub.crt and ${OUT_DIR}/hub.key"
echo "✓ Copied public cert to ${ASSETS_CA_PATH}"
echo
echo "Cert SANs:"
openssl x509 -in "${OUT_DIR}/hub.crt" -noout -text \
  | awk '/Subject Alternative Name/{getline; print}' \
  | sed 's/^[[:space:]]*/  /'
echo
echo "Validity:"
openssl x509 -in "${OUT_DIR}/hub.crt" -noout -dates | sed 's/^/  /'
echo
echo "Next steps:"
echo "  railway service hub"
echo "  railway variables --set \"DISTENSOR_HUB_TLS_CERT=\$(cat ${OUT_DIR#${REPO_ROOT}/}/hub.crt)\""
echo "  railway variables --set \"DISTENSOR_HUB_TLS_KEY=\$(cat ${OUT_DIR#${REPO_ROOT}/}/hub.key)\""
echo "  railway redeploy"
