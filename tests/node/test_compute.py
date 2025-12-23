"""Tests for compute backends."""

import unittest

from distensor.node import (
    ComputeBackend,
    CPUBackend,
    DeviceCapabilities,
    detect_backend,
)


class TestCPUBackend(unittest.TestCase):
    """Tests for CPU backend."""

    def test_is_always_available(self) -> None:
        """Test CPU backend is always available."""
        backend = CPUBackend()
        self.assertTrue(backend.is_available())

    def test_device_is_cpu(self) -> None:
        """Test device string is cpu."""
        backend = CPUBackend()
        self.assertEqual(str(backend.device), "cpu")

    def test_capabilities(self) -> None:
        """Test capabilities detection."""
        backend = CPUBackend()
        caps = backend.capabilities
        self.assertIsInstance(caps, DeviceCapabilities)
        self.assertEqual(caps.device_type, "cpu")
        self.assertEqual(caps.device_name, "CPU")
        self.assertGreater(caps.total_memory_bytes, 0)

    def test_synchronize_is_noop(self) -> None:
        """Test synchronize doesn't error."""
        backend = CPUBackend()
        backend.synchronize()  # Should not raise

    def test_memory_allocated_returns_zero(self) -> None:
        """Test memory_allocated returns 0 for CPU."""
        backend = CPUBackend()
        self.assertEqual(backend.memory_allocated(), 0)


class TestDetectBackend(unittest.TestCase):
    """Tests for backend detection."""

    def test_detect_returns_backend(self) -> None:
        """Test detect_backend returns a valid backend."""
        backend = detect_backend()
        self.assertIsInstance(backend, ComputeBackend)
        self.assertTrue(backend.is_available())

    def test_detected_backend_has_device(self) -> None:
        """Test detected backend has valid device."""
        backend = detect_backend()
        device = backend.device
        self.assertIn(str(device), ["cpu", "mps", "cuda:0", "cuda"])


class TestDeviceCapabilities(unittest.TestCase):
    """Tests for DeviceCapabilities dataclass."""

    def test_create_capabilities(self) -> None:
        """Test creating capabilities."""
        caps = DeviceCapabilities(
            device_type="cuda",
            device_name="NVIDIA A100",
            total_memory_bytes=40 * 1024**3,
            compute_capability=(8, 0),
            supports_fp16=True,
            supports_bf16=True,
            supports_tf32=True,
        )
        self.assertEqual(caps.device_type, "cuda")
        self.assertEqual(caps.device_name, "NVIDIA A100")
        self.assertEqual(caps.compute_capability, (8, 0))
        self.assertTrue(caps.supports_bf16)


if __name__ == "__main__":
    unittest.main()
