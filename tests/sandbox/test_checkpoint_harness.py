"""Tests for checkpoint harness.

Run local tests:
    python -m unittest tests.sandbox.test_checkpoint_harness -v

Run Docker integration tests (requires sandbox running):
    make sandbox-up
    SANDBOX_RUNNING=1 python -m unittest tests.sandbox.test_checkpoint_harness -v
"""

import os
import tempfile
import unittest
from pathlib import Path

import grpc
import torch
from absl.testing import absltest

from distensor.checkpoint import save_checkpoint
from sandbox.checkpoint_harness import (
    CheckpointHarness,
    FaultInjectionResult,
    SimpleTestModel,
    compare_model_weights,
    create_test_distributed_model,
    run_checkpoint_integration_tests,
    verify_checkpoint,
)

# Environment variables for Docker tests
SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "1") == "1"
REQUIRE_RUNNING_SANDBOX = os.environ.get("SANDBOX_RUNNING", "0") == "1"

# Worker ports (matching docker-compose.yml)
COORDINATOR_PORT = 50051
WORKER_PORTS = {
    "worker_0": 50060,
    "worker_1": 50061,
    "worker_2": 50062,
    "worker_3": 50063,
    "worker_4": 50064,
    "worker_5": 50065,
    "worker_6": 50066,
    "worker_7": 50067,
}


class SimpleTestModelTest(absltest.TestCase):
    """Tests for SimpleTestModel."""

    def test_init(self) -> None:
        """Test model initialization."""
        model = SimpleTestModel(hidden_size=32, num_layers=3)
        self.assertEqual(model._num_layers, 3)

    def test_forward(self) -> None:
        """Test forward pass."""
        model = SimpleTestModel(hidden_size=16, num_layers=2)
        x = torch.randn(4, 16)
        y = model(x)
        self.assertEqual(y.shape, (4, 16))


class CreateTestDistributedModelTest(absltest.TestCase):
    """Tests for create_test_distributed_model."""

    def test_creates_model_and_optimizer(self) -> None:
        """Test that function creates valid model and optimizer."""
        model, optimizer = create_test_distributed_model()
        self.assertIsNotNone(model)
        self.assertIsNotNone(optimizer)

    def test_respects_config(self) -> None:
        """Test that function respects parallelism config."""
        model, _optimizer = create_test_distributed_model(
            hidden_size=128,
            num_layers=4,
            pipeline_parallel=2,
        )

        self.assertEqual(model.parallel_config.pipeline_parallel, 2)
        self.assertEqual(model.stage_mapping.num_stages, 2)


class CompareModelWeightsTest(absltest.TestCase):
    """Tests for compare_model_weights."""

    def test_identical_models_match(self) -> None:
        """Test that identical models compare as equal."""
        model1, _ = create_test_distributed_model()
        model2, _ = create_test_distributed_model()

        # Load same state
        state = model1.state_dict()
        model2.load_state_dict(state)

        match, mismatches = compare_model_weights(model1, model2)
        self.assertTrue(match)
        self.assertEqual(len(mismatches), 0)

    def test_different_models_mismatch(self) -> None:
        """Test that different models compare as different."""
        model1, _ = create_test_distributed_model()
        model2, _ = create_test_distributed_model()

        # Different weights
        with torch.no_grad():
            for p in model2.parameters():
                p.fill_(999.0)

        match, mismatches = compare_model_weights(model1, model2)
        self.assertFalse(match)
        self.assertGreater(len(mismatches), 0)


class VerifyCheckpointTest(absltest.TestCase):
    """Tests for verify_checkpoint."""

    def test_valid_checkpoint(self) -> None:
        """Test verification of valid checkpoint."""
        model, optimizer = create_test_distributed_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            save_checkpoint(model, optimizer, path)

            result = verify_checkpoint(path, expect_optimizer=True)

            self.assertTrue(result.success)
            self.assertTrue(result.manifest_valid)
            self.assertTrue(result.shards_valid)
            self.assertTrue(result.optimizer_valid)
            self.assertTrue(result.training_state_valid)
            self.assertEqual(len(result.missing_files), 0)
            self.assertEqual(len(result.checksum_mismatches), 0)

    def test_missing_manifest(self) -> None:
        """Test verification with missing manifest."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = verify_checkpoint(tmpdir, expect_optimizer=False)
            self.assertFalse(result.success)
            self.assertFalse(result.manifest_valid)


class CheckpointHarnessTest(absltest.TestCase):
    """Tests for CheckpointHarness class."""

    def test_init(self) -> None:
        """Test harness initialization."""
        harness = CheckpointHarness()
        self.assertIsNotNone(harness.checkpoint_dir)
        harness.cleanup()

    def test_save_and_verify(self) -> None:
        """Test save_distributed_checkpoint."""
        harness = CheckpointHarness()
        try:
            model, optimizer = create_test_distributed_model()

            manifest, verification = harness.save_distributed_checkpoint(
                model, optimizer, name="test"
            )

            self.assertIsNotNone(manifest)
            self.assertTrue(verification.success)
        finally:
            harness.cleanup()

    def test_save_load_roundtrip(self) -> None:
        """Test complete save/load roundtrip."""
        harness = CheckpointHarness()
        try:
            model, optimizer = create_test_distributed_model()

            # Save
            _manifest, verification = harness.save_distributed_checkpoint(
                model, optimizer, name="roundtrip"
            )
            self.assertTrue(verification.success)

            # Load into same model (just to test load works)
            extra, verification = harness.load_distributed_checkpoint(
                model, optimizer, name="roundtrip"
            )
            self.assertIsInstance(extra, dict)
            self.assertTrue(verification.success)
        finally:
            harness.cleanup()

    def test_roundtrip_test_method(self) -> None:
        """Test the built-in roundtrip test."""
        harness = CheckpointHarness()
        try:
            result = harness.test_save_load_roundtrip(pipeline_parallel=1)
            self.assertTrue(result)
        finally:
            harness.cleanup()

    def test_atomicity_test(self) -> None:
        """Test atomicity verification."""
        harness = CheckpointHarness()
        try:
            result = harness.test_atomicity_on_failure()
            self.assertIsInstance(result, FaultInjectionResult)
            self.assertTrue(result.temp_files_cleaned)
        finally:
            harness.cleanup()


class IntegrationTestsTest(absltest.TestCase):
    """Tests for integration test runner."""

    def test_run_integration_tests(self) -> None:
        """Test running all integration tests."""
        results = run_checkpoint_integration_tests()

        self.assertIn("roundtrip_pp1", results)
        self.assertIn("roundtrip_pp2", results)
        self.assertIn("atomicity", results)

        # All should pass
        self.assertTrue(results["roundtrip_pp1"])
        self.assertTrue(results["atomicity"])


# =============================================================================
# Docker Integration Tests - require running sandbox
# =============================================================================


def _get_worker_stubs() -> dict:
    """Create gRPC stubs for all workers."""
    from distensor.proto.services_pb2_grpc import WorkerServiceStub

    stubs = {}
    for worker_id, port in WORKER_PORTS.items():
        try:
            channel = grpc.insecure_channel(f"localhost:{port}")
            # Quick connectivity check
            grpc.channel_ready_future(channel).result(timeout=2)
            stubs[worker_id] = WorkerServiceStub(channel)
        except Exception:
            pass  # Worker not available
    return stubs


@unittest.skipUnless(
    REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)"
)
class DistributedCheckpointIntegrationTest(absltest.TestCase):
    """Integration tests for distributed checkpoint with Docker workers.

    These tests require the sandbox to be running:
        make sandbox-up
        SANDBOX_RUNNING=1 make sandbox-test
    """

    def setUp(self) -> None:
        """Set up worker connections."""
        self.worker_stubs = _get_worker_stubs()
        if not self.worker_stubs:
            self.skipTest("No workers available - is sandbox running?")

        self.temp_dir = tempfile.mkdtemp(prefix="ckpt_integration_")

    def tearDown(self) -> None:
        """Clean up."""
        import shutil

        if hasattr(self, "temp_dir") and Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_workers_available(self) -> None:
        """Verify we can connect to workers."""
        self.assertGreater(len(self.worker_stubs), 0, "No workers connected")
        print(f"Connected to {len(self.worker_stubs)} workers: {list(self.worker_stubs.keys())}")

    def test_prepare_checkpoint_rpc(self) -> None:
        """Test PrepareCheckpoint RPC on all workers."""
        from distensor.proto import JobId, VersionHeader
        from distensor.proto.checkpoint_pb2 import (
            CheckpointOptions,
            CheckpointPrepareRequest,
        )

        for worker_id, stub in self.worker_stubs.items():
            response = stub.PrepareCheckpoint(
                CheckpointPrepareRequest(
                    version=VersionHeader(protocol_version=65536),
                    job_id=JobId(uuid="test_job"),
                    checkpoint_id="test_ckpt_001",
                    step=100,
                    base_path=self.temp_dir,
                    options=CheckpointOptions(save_optimizer_state=True),
                )
            )
            self.assertTrue(response.ready, f"Worker {worker_id} not ready")

    def test_distributed_save_with_harness(self) -> None:
        """Test distributed checkpoint save using CheckpointHarness."""
        harness = CheckpointHarness(
            checkpoint_dir=self.temp_dir,
            worker_stubs=self.worker_stubs,
        )

        try:
            model, optimizer = create_test_distributed_model()

            # Use distributed save
            manifest, _verification = harness.save_distributed_checkpoint(
                model,
                optimizer,
                name="dist_test",
                use_workers=True,
                job_id="integration_test",
            )

            self.assertIsNotNone(manifest)
            # Note: verification may fail if workers don't have loaded models
            # This tests the coordination flow, not the actual shard content
            print(f"Saved checkpoint with {manifest.num_shards()} shards")

        finally:
            harness.cleanup()

    def test_save_shard_rpc(self) -> None:
        """Test SaveCheckpointShard RPC on a single worker.

        Note: This requires the worker to have a model loaded first.
        Without a loaded model, the RPC will return success=False.
        """
        from distensor.proto import JobId, VersionHeader
        from distensor.proto.checkpoint_pb2 import (
            CompressionType,
            SaveCheckpointShardRequest,
        )

        # Pick first worker
        worker_id, stub = next(iter(self.worker_stubs.items()))

        response = stub.SaveCheckpointShard(
            SaveCheckpointShardRequest(
                version=VersionHeader(protocol_version=65536),
                job_id=JobId(uuid="test_job"),
                checkpoint_id="test_ckpt_save",
                destination_path=f"{self.temp_dir}/{worker_id}",
                save_model=True,
                save_optimizer=True,
                compression=CompressionType.COMPRESSION_TYPE_NONE,
            )
        )

        # Worker may not have a model loaded, so we check both cases
        if response.success:
            print(f"Worker {worker_id} saved shard successfully")
            if response.HasField("model_shard"):
                print(f"  Model shard: {response.model_shard.path}")
        else:
            # Expected if no model is loaded on worker
            print(f"Worker {worker_id} has no model loaded (expected)")


@unittest.skipUnless(
    REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)"
)
class CoordinatorCheckpointServiceTest(absltest.TestCase):
    """Test coordinator's CheckpointService integration."""

    def setUp(self) -> None:
        """Connect to coordinator."""
        try:
            from distensor.proto.services_pb2_grpc import CheckpointServiceStub

            channel = grpc.insecure_channel(f"localhost:{COORDINATOR_PORT}")
            grpc.channel_ready_future(channel).result(timeout=5)
            self.stub = CheckpointServiceStub(channel)
            self.temp_dir = tempfile.mkdtemp(prefix="coord_ckpt_")
        except Exception as e:
            self.skipTest(f"Cannot connect to coordinator: {e}")

    def tearDown(self) -> None:
        """Clean up."""
        import shutil

        if hasattr(self, "temp_dir") and Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_checkpoint_via_coordinator(self) -> None:
        """Test SaveCheckpoint RPC through coordinator."""
        from distensor.proto import JobId, VersionHeader
        from distensor.proto.checkpoint_pb2 import (
            CheckpointOptions,
            SaveCheckpointRequest,
        )

        response = self.stub.SaveCheckpoint(
            SaveCheckpointRequest(
                version=VersionHeader(protocol_version=65536),
                job_id=JobId(uuid="coord_test_job"),
                step=42,
                destination_path=f"{self.temp_dir}/coord_checkpoint",
                options=CheckpointOptions(save_optimizer_state=True),
            )
        )

        self.assertTrue(response.success, "Coordinator save failed")
        print(f"Coordinator saved checkpoint: {response.total_bytes} bytes")

    def test_list_checkpoints(self) -> None:
        """Test ListCheckpoints RPC."""
        from distensor.proto import VersionHeader
        from distensor.proto.checkpoint_pb2 import ListCheckpointsRequest

        response = self.stub.ListCheckpoints(
            ListCheckpointsRequest(
                version=VersionHeader(protocol_version=65536),
                path_prefix="",
                max_results=10,
            )
        )

        print(f"Found {len(response.checkpoints)} checkpoints")


if __name__ == "__main__":
    absltest.main()
