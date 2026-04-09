# Add object storage support to weights module

**Priority:** Medium
**Component:** `distensor/weights/`
**Labels:** `feature`, `weights`, `cloud`

## Problem

`distensor/weights/` has a real weight loading pipeline (`loader.py`, `manifest.py`, `sources.py`, `cache.py`, `credentials.py`) with TP/PP partitioning support, but the sources are local/file-based. The cloud stack includes MinIO (S3-compatible object storage) in the Docker Compose, but nothing in the weights module connects to it.

For large models (7B+), weights are typically stored in object storage (S3, GCS, HuggingFace Hub) and need to be pulled to workers on demand. Without this, every worker must have local access to the full model weights — impractical for a decentralized network of consumer machines.

## Current architecture

```
weights/sources.py   → WeightsSource interface
weights/loader.py    → WeightLoader (loads from source, applies TP sharding)
weights/manifest.py  → ShardManifest, ShardConfig, ShardInfo
weights/cache.py     → local cache for downloaded shards
weights/credentials.py → credential management
```

## Requirements

### Object storage sources

- `S3WeightsSource` — load from S3/MinIO (boto3)
  - Supports S3-compatible endpoints (MinIO, R2, etc.)
  - Credentials via `weights/credentials.py`
- `HuggingFaceSource` — load from HuggingFace Hub (huggingface_hub)
  - Support private repos via HF token
  - Support safetensors and PyTorch formats

### Parallel/streaming download

- Download shard files in parallel (multiple files per model)
- Stream large files to disk rather than buffering in memory
- Resume interrupted downloads (ETag / Content-Range)
- Cache downloaded files locally (`weights/cache.py` already exists)

### Worker integration

- Worker receives a `WeightsSource` config (type + URL + credentials) in `LoadShardRequest`
- Worker downloads only the shard files it needs (based on PP stage + TP rank)
- TP sharding applied after download (existing `apply_tp_spec_to_state_dict`)

## Acceptance criteria

- [ ] `S3WeightsSource` loads weights from MinIO in Docker Compose setup
- [ ] `HuggingFaceSource` loads weights from HF Hub
- [ ] Parallel download of multi-file shards
- [ ] Cache hit skips download (checksum validation)
- [ ] Resume interrupted download
- [ ] Worker downloads only needed shards (not full model)
- [ ] Integration test: load a small model from MinIO with TP sharding
- [ ] Proto: `LoadShardRequest` extended with source config

## Files to touch

- `distensor/weights/sources.py` — add `S3WeightsSource`, `HuggingFaceSource`
- `distensor/weights/loader.py` — parallel download, streaming
- `distensor/weights/cache.py` — resume support, checksum validation
- `distensor/weights/credentials.py` — S3 and HF credential types
- `distensor/proto/worker.proto` — extend `LoadShardRequest` with source config
- `distensor/node/services/compute.py` — construct source from request
- `pyproject.toml` — add `boto3` to worker extras, `huggingface_hub` optional
- `tests/weights/test_s3_source.py` — new (can use moto for S3 mocking)

## References

- Existing sources: `distensor/weights/sources.py`
- Existing cache: `distensor/weights/cache.py`
- MinIO in cloud compose: `docker/docker-compose.cloud.yml`
- HuggingFace safetensors format: widely used for model distribution
