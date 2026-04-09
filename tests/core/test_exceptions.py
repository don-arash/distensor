"""Tests for core.exceptions module."""

from absl.testing import absltest

from distensor.core.exceptions import (
    CheckpointError,
    CommunicationError,
    ConfigurationError,
    DisTensorError,
    JobError,
    MeshError,
    RateLimitError,
    SessionError,
    ValidationError,
)


class ExceptionsTest(absltest.TestCase):
    def test_base_exception_with_message(self) -> None:
        error = DisTensorError("test error")
        self.assertEqual(error.message, "test error")
        self.assertEqual(error.details, {})

    def test_base_exception_with_details(self) -> None:
        error = DisTensorError("test error", {"key": "value"})
        self.assertEqual(error.message, "test error")
        self.assertEqual(error.details, {"key": "value"})

    def test_exception_to_dict(self) -> None:
        error = ConfigurationError("invalid config", {"field": "data_parallel"})
        result = error.to_dict()
        self.assertEqual(result["type"], "ConfigurationError")
        self.assertEqual(result["message"], "invalid config")
        self.assertEqual(result["details"], {"field": "data_parallel"})

    def test_configuration_error(self) -> None:
        error = ConfigurationError("invalid config")
        self.assertIsInstance(error, DisTensorError)

    def test_session_error(self) -> None:
        error = SessionError("not initialized")
        self.assertIsInstance(error, DisTensorError)

    def test_mesh_error(self) -> None:
        error = MeshError("query failed")
        self.assertIsInstance(error, DisTensorError)

    def test_job_error(self) -> None:
        error = JobError("submission failed")
        self.assertIsInstance(error, DisTensorError)

    def test_communication_error(self) -> None:
        error = CommunicationError("network timeout")
        self.assertIsInstance(error, DisTensorError)

    def test_checkpoint_error(self) -> None:
        error = CheckpointError("save failed")
        self.assertIsInstance(error, DisTensorError)

    def test_validation_error(self) -> None:
        error = ValidationError("invalid input")
        self.assertIsInstance(error, DisTensorError)

    def test_rate_limit_error_serialization(self) -> None:
        err = RateLimitError("slow down", retry_after_seconds=30)
        self.assertEqual(err.retry_after_seconds, 30)
        d = err.to_dict()
        self.assertEqual(d["details"]["retry_after_seconds"], 30)


if __name__ == "__main__":
    absltest.main()
