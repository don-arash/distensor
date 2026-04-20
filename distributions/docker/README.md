# disTensor provider — Docker distribution

Run `distensor-server` (supervisor) + `distensor-tui` (dashboard) as a
container. This is the install channel for Linux and headless providers;
macOS providers should use the native `.pkg` (no MPS passthrough through
Docker Desktop).

## Quick start

```bash
docker run -d --name distensor \
  -e DISTENSOR_HUB_ENDPOINT=<host>:<port> \
  -e DISTENSOR_API_KEY=dt_p_... \
  -e DISTENSOR_HUB_CA_URL=https://<cloud-api>/install/hub-ca.pem \
  ghcr.io/don-arash/distensor-provider:latest

# Open the TUI dashboard
docker exec -it distensor distensor
```

> **Until PR #2 lands**, the image is not yet on GHCR. Build it locally:
> `make docker-provider-build` then run `distensor-provider:local`.

## Image variants

| Tag       | Base               | GPU        | Status       |
|-----------|--------------------|------------|--------------|
| `cpu`     | `python:3.12-slim` | none       | **this PR**  |
| `cuda`    | `nvidia/cuda:...`  | NVIDIA     | PR #2        |
| `rocm`    | `rocm/...`         | AMD        | follow-up    |

Multi-arch (`linux/amd64`, `linux/arm64`) manifests land with PR #2.

## Environment variables

| Variable                     | Required | Purpose                                                          |
|------------------------------|----------|------------------------------------------------------------------|
| `DISTENSOR_HUB_ENDPOINT`     | yes      | `host:port` of the hub gRPC service. No default.                 |
| `DISTENSOR_API_KEY`          | yes      | Provider API key (starts with `dt_p_`).                          |
| `DISTENSOR_HUB_TLS`          | no       | `1` to connect over TLS. Implied when a CA is set.               |
| `DISTENSOR_HUB_TLS_CA`       | no       | Path (inside container) to a PEM CA bundle.                      |
| `DISTENSOR_HUB_CA_URL`       | no       | URL to fetch the hub CA at startup (writes to `~/.distensor/hub-ca.pem` and sets `DISTENSOR_HUB_TLS_CA`). |
| `DISTENSOR_DEVICE`           | no       | `auto` (default), `cpu`, `cuda:N`, or `mps`.                     |
| `DISTENSOR_NODE_ID`          | no       | Stable ID for this worker; defaults to a generated UUID.         |
| `DISTENSOR_ADVERTISE_HOST`   | no       | Hostname/IP the hub and peers should dial. Required behind NAT.  |
| `DISTENSOR_ADVERTISE_PORT`   | no       | External compute port when container ports are remapped.         |
| `DISTENSOR_ADVERTISE_P2P_PORT`| no      | External P2P port when container ports are remapped.             |
| `DISTENSOR_STATUS_PORT`      | no       | Local HTTP status endpoint port (default `50054`).               |

## Ports

| Port  | Purpose                 | Expose to                 |
|-------|-------------------------|---------------------------|
| 50052 | Compute gRPC (control)  | hub                       |
| 50053 | P2P data plane          | peer workers              |
| 50054 | Local status HTTP       | localhost / TUI only      |

Expose 50052/50053 to the network when the provider is directly
reachable; behind NAT, wait for the reverse-tunnel work (tracking in
#34) rather than opening ports.

## Starts-on-boot (systemd)

A systemd unit template for headless Linux providers will be served from
the cloud API install page in PR #3. Until then, use
`docker run --restart=unless-stopped` or Docker Compose.

## Uninstall

```bash
docker rm -f distensor
docker rmi ghcr.io/don-arash/distensor-provider:latest
```
