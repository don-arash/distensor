"""Tests for compute backends."""

import unittest

from distensor.node.compute import (
    BackendCapabilities,
    ComputeBackend,
    CPUBackend,
    DeviceCapabilities,
    cuda_available,
    detect_backend,
    list_available_backends,
    mps_available,
)


class TestBackendCapabilities(unittest.TestCase):
    """Tests for BackendCapabilities dataclass."""

    def test_create_capabilities(self) -> None:
        """Test creating capabilities."""
        caps = BackendCapabilities(
            backend_type="cuda",
            device_name="NVIDIA A100",
            compute_capability="8.0",
            memory_total_bytes=40 * 1024**3,
            memory_available_bytes=35 * 1024**3,
            supports_fp16=True,
            supports_bf16=True,
            supports_tf32=True,
            supports_fp8=False,
            supports_flash_attention=True,
            tensor_cores=True,
            max_threads_per_block=1024,
            multiprocessor_count=108,
            bandwidth_gb_s=2039.0,
        )
        self.assertEqual(caps.backend_type, "cuda")
        self.assertEqual(caps.device_name, "NVIDIA A100")
        self.assertEqual(caps.compute_capability, "8.0")
        self.assertTrue(caps.supports_bf16)
        self.assertTrue(caps.tensor_cores)

    def test_memory_properties(self) -> None:
        """Test memory helper properties."""
        caps = BackendCapabilities(
            backend_type="cpu",
            memory_total_bytes=16 * 1024**3,
            memory_available_bytes=8 * 1024**3,
        )
        self.assertAlmostEqual(caps.memory_total_gb, 16.0, places=1)
        self.assertAlmostEqual(caps.memory_available_gb, 8.0, places=1)

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        caps = BackendCapabilities(
            backend_type="mps",
            device_name="Apple M2",
            memory_total_bytes=16 * 1024**3,
            memory_available_bytes=12 * 1024**3,
            supports_fp16=True,
            supports_bf16=False,
        )
        d = caps.to_dict()
        self.assertEqual(d["backend_type"], "mps")
        self.assertEqual(d["device_name"], "Apple M2")
        self.assertAlmostEqual(d["memory_total_gb"], 16.0, places=1)
        self.assertAlmostEqual(d["memory_available_gb"], 12.0, places=1)
        self.assertTrue(d["supports_fp16"])
        self.assertFalse(d["supports_bf16"])

    def test_extra_metadata(self) -> None:
        """Test extra metadata field."""
        caps = BackendCapabilities(
            backend_type="cuda",
            extra={"driver_version": "12.1", "device_index": "0"},
        )
        self.assertEqual(caps.extra["driver_version"], "12.1")
        self.assertEqual(caps.extra["device_index"], "0")

    def test_backward_compat_alias(self) -> None:
        """Test DeviceCapabilities is alias for BackendCapabilities."""
        self.assertIs(DeviceCapabilities, BackendCapabilities)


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

    def test_device_type(self) -> None:
        """Test device_type property."""
        backend = CPUBackend()
        self.assertEqual(backend.device_type, "cpu")

    def test_capabilities(self) -> None:
        """Test capabilities detection."""
        backend = CPUBackend()
        caps = backend.capabilities()
        self.assertIsInstance(caps, BackendCapabilities)
        self.assertEqual(caps.backend_type, "cpu")
        self.assertGreater(caps.memory_total_bytes, 0)

    def test_synchronize_is_noop(self) -> None:
        """Test synchronize doesn't error."""
        backend = CPUBackend()
        backend.synchronize()  # Should not raise

    def test_memory_stats(self) -> None:
        """Test memory_stats returns dict with expected keys."""
        backend = CPUBackend()
        stats = backend.memory_stats()
        self.assertIn("allocated", stats)
        self.assertIn("available", stats)
        self.assertIn("reserved", stats)
        self.assertGreaterEqual(stats["available"], 0)

    def test_memory_available(self) -> None:
        """Test memory_available returns positive value."""
        backend = CPUBackend()
        available = backend.memory_available()
        self.assertGreater(available, 0)

    def test_num_threads_parameter(self) -> None:
        """Test num_threads constructor parameter."""
        import torch

        original = torch.get_num_threads()
        try:
            backend = CPUBackend(num_threads=2)
            self.assertEqual(backend._num_threads, 2)
        finally:
            torch.set_num_threads(original)

    def test_repr(self) -> None:
        """Test string representation."""
        backend = CPUBackend()
        repr_str = repr(backend)
        self.assertIn("CPUBackend", repr_str)
        self.assertIn("device=cpu", repr_str)
        self.assertIn("GB", repr_str)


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
        self.assertIn(str(device), ["cpu", "mps", "cuda:0"])

    def test_detected_backend_has_device_type(self) -> None:
        """Test detected backend has valid device_type."""
        backend = detect_backend()
        self.assertIn(backend.device_type, ["cpu", "mps", "cuda"])

    def test_prefer_cpu(self) -> None:
        """Test prefer=cpu always returns CPUBackend."""
        backend = detect_backend(prefer="cpu")
        self.assertIsInstance(backend, CPUBackend)
        self.assertEqual(backend.device_type, "cpu")

    def test_prefer_invalid_raises(self) -> None:
        """Test invalid prefer value raises ValueError."""
        with self.assertRaises(ValueError):
            detect_backend(prefer="invalid_backend")

    def test_prefer_unavailable_raises(self) -> None:
        """Test requesting unavailable backend raises RuntimeError."""
        if not cuda_available():
            with self.assertRaises(RuntimeError):
                detect_backend(prefer="cuda")
        if not mps_available():
            with self.assertRaises(RuntimeError):
                detect_backend(prefer="mps")


class TestListAvailableBackends(unittest.TestCase):
    """Tests for list_available_backends."""

    def test_cpu_always_available(self) -> None:
        """Test CPU is always in available backends."""
        backends = list_available_backends()
        self.assertIn("cpu", backends)

    def test_returns_list_of_strings(self) -> None:
        """Test returns list of strings."""
        backends = list_available_backends()
        self.assertIsInstance(backends, list)
        for b in backends:
            self.assertIsInstance(b, str)

    def test_cuda_in_list_if_available(self) -> None:
        """Test CUDA in list if available."""
        backends = list_available_backends()
        if cuda_available():
            self.assertIn("cuda", backends)
        else:
            self.assertNotIn("cuda", backends)

    def test_mps_in_list_if_available(self) -> None:
        """Test MPS in list if available."""
        backends = list_available_backends()
        if mps_available():
            self.assertIn("mps", backends)
        else:
            self.assertNotIn("mps", backends)


if __name__ == "__main__":
    unittest.main()
