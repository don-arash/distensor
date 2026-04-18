"""Tests for proto converters."""

from absl.testing import absltest

from distensor.comm.converters import (
    error_from_proto,
    error_to_proto,
    job_config_from_proto,
    job_config_to_proto,
    parallel_config_from_proto,
    parallel_config_to_proto,
    requirements_from_proto,
    requirements_to_proto,
)
from distensor.core.config import JobConfig, ParallelConfig, Requirements
from distensor.core.exceptions import (
    CheckpointError,
    CommunicationError,
    ConfigurationError,
    DisTensorError,
    JobError,
    MeshError,
    ValidationError,
)


class ParallelConfigConverterTest(absltest.TestCase):
    def test_default_config_roundtrip(self) -> None:
        original = ParallelConfig()
        proto = parallel_config_to_proto(original)
        restored = parallel_config_from_proto(proto)

        self.assertEqual(restored.data_parallel, original.data_parallel)
        self.assertEqual(restored.tensor_parallel, original.tensor_parallel)
        self.assertEqual(restored.pipeline_parallel, original.pipeline_parallel)
        self.assertEqual(restored.sequence_parallel, original.sequence_parallel)
        self.assertEqual(restored.allreduce_op, original.allreduce_op)

    def test_custom_config_roundtrip(self) -> None:
        # ``sequence_parallel`` must stay at 1 — SP > 1 is rejected at
        # ``ParallelConfig.__post_init__`` as not-yet-implemented, so we
        # cannot construct a domain object with SP > 1 to round-trip.
        # The proto wire format itself preserves SP > 1 for
        # forward-compatibility; see tests/proto/test_roundtrip.py.
        original = ParallelConfig(
            data_parallel=8,
            tensor_parallel=2,
            pipeline_parallel=4,
            allreduce_op="tree",
        )
        proto = parallel_config_to_proto(original)
        restored = parallel_config_from_proto(proto)

        self.assertEqual(restored.data_parallel, 8)
        self.assertEqual(restored.tensor_parallel, 2)
        self.assertEqual(restored.pipeline_parallel, 4)
        self.assertEqual(restored.sequence_parallel, 1)
        self.assertEqual(restored.allreduce_op, "tree")

    def test_to_proto_field_values(self) -> None:
        config = ParallelConfig(data_parallel=4, tensor_parallel=2)
        proto = parallel_config_to_proto(config)

        self.assertEqual(proto.data_parallel, 4)
        self.assertEqual(proto.tensor_parallel, 2)
        self.assertEqual(proto.pipeline_parallel, 1)
        self.assertEqual(proto.sequence_parallel, 1)
        self.assertEqual(proto.allreduce_op, "ring")


class RequirementsConverterTest(absltest.TestCase):
    def test_empty_requirements_roundtrip(self) -> None:
        original = Requirements()
        proto = requirements_to_proto(original)
        restored = requirements_from_proto(proto)

        self.assertIsNone(restored.min_gpu_memory_gb)
        self.assertIsNone(restored.gpu_types)
        self.assertIsNone(restored.regions)
        self.assertIsNone(restored.max_workers)

    def test_full_requirements_roundtrip(self) -> None:
        original = Requirements(
            min_gpu_memory_gb=24.0,
            gpu_types=["A100", "H100"],
            regions=["us-west-2", "eu-west-1"],
            max_workers=64,
        )
        proto = requirements_to_proto(original)
        restored = requirements_from_proto(proto)

        self.assertEqual(restored.min_gpu_memory_gb, 24.0)
        self.assertEqual(restored.gpu_types, ["A100", "H100"])
        self.assertEqual(restored.regions, ["us-west-2", "eu-west-1"])
        self.assertEqual(restored.max_workers, 64)


class JobConfigConverterTest(absltest.TestCase):
    def test_default_config_roundtrip(self) -> None:
        original = JobConfig()
        proto = job_config_to_proto(original)
        restored = job_config_from_proto(proto)

        self.assertEqual(restored.timeout_hours, original.timeout_hours)
        self.assertEqual(restored.packages, original.packages)
        self.assertEqual(restored.environment, original.environment)

    def test_custom_config_roundtrip(self) -> None:
        original = JobConfig(
            timeout_hours=48.0,
            packages=["transformers>=4.35", "accelerate"],
            environment={"CUDA_VISIBLE_DEVICES": "0,1", "DEBUG": "1"},
        )
        proto = job_config_to_proto(original)
        restored = job_config_from_proto(proto)

        self.assertEqual(restored.timeout_hours, 48.0)
        self.assertEqual(restored.packages, ["transformers>=4.35", "accelerate"])
        self.assertEqual(
            restored.environment,
            {"CUDA_VISIBLE_DEVICES": "0,1", "DEBUG": "1"},
        )


class ErrorConverterTest(absltest.TestCase):
    def test_configuration_error_roundtrip(self) -> None:
        original = ConfigurationError("invalid config", {"field": "data_parallel"})
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, ConfigurationError)
        self.assertEqual(restored.message, "invalid config")
        self.assertEqual(restored.details, {"field": "data_parallel"})

    def test_mesh_error_roundtrip(self) -> None:
        original = MeshError("query failed")
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, MeshError)
        self.assertEqual(restored.message, "query failed")

    def test_job_error_roundtrip(self) -> None:
        original = JobError("submission failed")
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, JobError)

    def test_communication_error_roundtrip(self) -> None:
        original = CommunicationError("network timeout")
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, CommunicationError)

    def test_checkpoint_error_roundtrip(self) -> None:
        original = CheckpointError("save failed")
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, CheckpointError)

    def test_validation_error_roundtrip(self) -> None:
        original = ValidationError("invalid input")
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, ValidationError)

    def test_base_error_falls_back_to_distensor_error(self) -> None:
        original = DisTensorError("generic error")
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertIsInstance(restored, DisTensorError)
        self.assertEqual(restored.message, "generic error")


class MalformedProtoConverterTest(absltest.TestCase):
    """Tests for converter behavior with malformed or edge-case proto messages."""

    def test_error_from_proto_unknown_code_falls_back(self) -> None:
        """Test error_from_proto with an unrecognized code falls back to DisTensorError."""
        from distensor.proto import common_pb2

        proto = common_pb2.Error(
            code=common_pb2.ERROR_CODE_INTERNAL,  # Not in code_map
            message="unknown failure",
        )
        err = error_from_proto(proto)
        self.assertIsInstance(err, DisTensorError)
        self.assertEqual(err.message, "unknown failure")

    def test_error_from_proto_empty_message(self) -> None:
        """Test error_from_proto with empty message string."""
        from distensor.proto import common_pb2

        proto = common_pb2.Error(
            code=common_pb2.ERROR_CODE_CONFIGURATION,
            message="",
        )
        err = error_from_proto(proto)
        self.assertIsInstance(err, ConfigurationError)
        self.assertEqual(err.message, "")

    def test_error_from_proto_with_details(self) -> None:
        """Test error_from_proto preserves details map."""
        from distensor.proto import common_pb2

        proto = common_pb2.Error(
            code=common_pb2.ERROR_CODE_VALIDATION,
            message="bad input",
            details={"field": "name", "reason": "too long"},
        )
        err = error_from_proto(proto)
        self.assertIsInstance(err, ValidationError)
        self.assertEqual(err.details["field"], "name")
        self.assertEqual(err.details["reason"], "too long")

    def test_parallel_config_from_proto_zero_values(self) -> None:
        """Test parallel config converter defaults zero values to 1 (zero degree is invalid)."""
        from distensor.proto import config_pb2

        proto = config_pb2.ParallelConfig(
            data_parallel=0,
            tensor_parallel=0,
            pipeline_parallel=0,
            sequence_parallel=0,
            allreduce_op="",
        )
        restored = parallel_config_from_proto(proto)
        # Converter coerces 0 → 1 as a safety default; zero degree is never valid.
        self.assertEqual(restored.data_parallel, 1)
        self.assertEqual(restored.tensor_parallel, 1)

    def test_requirements_from_proto_partial_fields(self) -> None:
        """Test requirements converter with only some fields set."""

        proto = requirements_to_proto(Requirements(min_gpu_memory_gb=16.0))
        restored = requirements_from_proto(proto)
        self.assertEqual(restored.min_gpu_memory_gb, 16.0)
        self.assertIsNone(restored.gpu_types)

    def test_error_roundtrip_preserves_details_with_special_chars(self) -> None:
        """Test error roundtrip with special characters in details."""
        original = ConfigurationError(
            "config error",
            {"path": "/tmp/foo bar", "msg": 'contains "quotes"'},
        )
        proto = error_to_proto(original)
        restored = error_from_proto(proto)

        self.assertEqual(restored.details["path"], "/tmp/foo bar")
        self.assertEqual(restored.details["msg"], 'contains "quotes"')


if __name__ == "__main__":
    absltest.main()
