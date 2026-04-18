"""Tests for ``SandboxOrchestrator.verify_checkpoint``'s new invariants.

The Track C audit ask (§2026-04-17 follow-up) extended the sandbox
``verify_checkpoint`` from "manifest parses, shard files exist" to
two value-level invariants that a silent-stub trainer would fail:

1. Every shard's manifest ``checksum`` must match ``sha256sum`` of the
   file bytes — catches a regressed worker save path that fabricates a
   digest.
2. Every ``(dp_rank, tp_rank, stage_id)`` triple in the manifest must
   be unique — catches a regressed ``AllocationService`` that hands
   two workers the same coordinate (the audit #14 shape).

These tests build a hand-crafted checkpoint on disk and poke each
invariant independently.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import torch
from absl.testing import absltest

from distensor.checkpoint.manifest import (
    MANIFEST_FILENAME,
    CheckpointManifest,
    ModelCheckpointInfo,
    ShardFileInfo,
    TrainingState,
)
from sandbox.orchestrator import SandboxOrchestrator


def _write_shard(path: Path, content: dict) -> str:
    """Serialize ``content`` to ``path`` via torch.save and return its
    SHA-256 digest in the ``sha256:hex`` manifest convention.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(content, path)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(ckpt_dir: Path, manifest: CheckpointManifest) -> None:
    (ckpt_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest.to_dict()))


def _build_orch(tmpdir: Path) -> SandboxOrchestrator:
    return SandboxOrchestrator(
        hub_endpoint="localhost:0",  # unused — verify_checkpoint is offline
        checkpoint_dir=str(tmpdir),
        num_layers=2,
    )


class VerifyCheckpointChecksumTest(absltest.TestCase):
    def test_passes_when_every_shard_checksum_matches_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            scenario = "ok"
            ckpt_dir = tmpdir / scenario

            shard_a_path = ckpt_dir / "model_pp0_tp0.pt"
            shard_b_path = ckpt_dir / "model_pp1_tp0.pt"
            checksum_a = _write_shard(shard_a_path, {"w": torch.tensor([1.0])})
            checksum_b = _write_shard(shard_b_path, {"w": torch.tensor([2.0])})

            manifest = CheckpointManifest(
                step=1,
                model_info=ModelCheckpointInfo(
                    pipeline_parallel=2, tensor_parallel=1, data_parallel=1
                ),
                shard_files=[
                    ShardFileInfo(
                        filename="model_pp0_tp0.pt",
                        checksum=checksum_a,
                        stage_id=0,
                        dp_rank=0,
                        tp_rank=0,
                    ),
                    ShardFileInfo(
                        filename="model_pp1_tp0.pt",
                        checksum=checksum_b,
                        stage_id=1,
                        dp_rank=0,
                        tp_rank=0,
                    ),
                ],
                training_state=TrainingState(step=1),
            )
            _write_manifest(ckpt_dir, manifest)

            self.assertTrue(_build_orch(tmpdir).verify_checkpoint(scenario))

    def test_rejects_mismatched_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            scenario = "bad-checksum"
            ckpt_dir = tmpdir / scenario

            shard_path = ckpt_dir / "model_pp0_tp0.pt"
            _write_shard(shard_path, {"w": torch.tensor([1.0])})

            manifest = CheckpointManifest(
                step=1,
                model_info=ModelCheckpointInfo(),
                shard_files=[
                    ShardFileInfo(
                        filename="model_pp0_tp0.pt",
                        # Wrong digest on purpose.
                        checksum="sha256:deadbeef" + "0" * 56,
                        stage_id=0,
                        dp_rank=0,
                        tp_rank=0,
                    ),
                ],
                training_state=TrainingState(step=1),
            )
            _write_manifest(ckpt_dir, manifest)

            self.assertFalse(_build_orch(tmpdir).verify_checkpoint(scenario))

    def test_skips_checksum_when_manifest_omits_it(self) -> None:
        """Empty-string checksum is a pre-#11 legacy signal — skip,
        don't fail. A future strict-mode flag could promote this to
        a hard requirement."""
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            scenario = "no-checksum"
            ckpt_dir = tmpdir / scenario

            shard_path = ckpt_dir / "model_pp0_tp0.pt"
            _write_shard(shard_path, {"w": torch.tensor([1.0])})

            manifest = CheckpointManifest(
                step=1,
                model_info=ModelCheckpointInfo(),
                shard_files=[
                    ShardFileInfo(
                        filename="model_pp0_tp0.pt",
                        checksum="",  # legacy: no digest recorded
                        stage_id=0,
                        dp_rank=0,
                        tp_rank=0,
                    ),
                ],
                training_state=TrainingState(step=1),
            )
            _write_manifest(ckpt_dir, manifest)

            self.assertTrue(_build_orch(tmpdir).verify_checkpoint(scenario))


class VerifyCheckpointDistinctRanksTest(absltest.TestCase):
    def test_rejects_duplicate_rank_triple(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            scenario = "dupe-ranks"
            ckpt_dir = tmpdir / scenario

            shard_a_path = ckpt_dir / "model_pp0_tp0_a.pt"
            shard_b_path = ckpt_dir / "model_pp0_tp0_b.pt"
            checksum_a = _write_shard(shard_a_path, {"w": torch.tensor([1.0])})
            checksum_b = _write_shard(shard_b_path, {"w": torch.tensor([2.0])})

            manifest = CheckpointManifest(
                step=1,
                model_info=ModelCheckpointInfo(),
                shard_files=[
                    ShardFileInfo(
                        filename="model_pp0_tp0_a.pt",
                        checksum=checksum_a,
                        stage_id=0,
                        dp_rank=0,
                        tp_rank=0,
                    ),
                    # Same (dp=0, tp=0, stage=0) — forbidden.
                    ShardFileInfo(
                        filename="model_pp0_tp0_b.pt",
                        checksum=checksum_b,
                        stage_id=0,
                        dp_rank=0,
                        tp_rank=0,
                    ),
                ],
                training_state=TrainingState(step=1),
            )
            _write_manifest(ckpt_dir, manifest)

            self.assertFalse(_build_orch(tmpdir).verify_checkpoint(scenario))

    def test_accepts_full_3d_distinct_triples(self) -> None:
        """Eight shards at every (dp,tp,pp) for DP=2, TP=2, PP=2."""
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            scenario = "distinct-3d"
            ckpt_dir = tmpdir / scenario

            shards = []
            for dp in range(2):
                for tp in range(2):
                    for pp in range(2):
                        fn = f"model_dp{dp}_tp{tp}_pp{pp}.pt"
                        fpath = ckpt_dir / fn
                        cksum = _write_shard(fpath, {"w": torch.tensor([float(dp + tp + pp)])})
                        shards.append(
                            ShardFileInfo(
                                filename=fn,
                                checksum=cksum,
                                stage_id=pp,
                                dp_rank=dp,
                                tp_rank=tp,
                            )
                        )

            manifest = CheckpointManifest(
                step=1,
                model_info=ModelCheckpointInfo(
                    data_parallel=2, tensor_parallel=2, pipeline_parallel=2
                ),
                shard_files=shards,
                training_state=TrainingState(step=1),
            )
            _write_manifest(ckpt_dir, manifest)

            self.assertTrue(_build_orch(tmpdir).verify_checkpoint(scenario))


if __name__ == "__main__":
    absltest.main()
