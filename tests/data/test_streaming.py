"""Tests for streaming to workers."""

import torch
from absl.testing import absltest

from distensor.data.streaming import (
    LocalStreamManager,
    StreamManager,
    StreamResult,
    StreamStats,
    deserialize_batch,
    deserialize_tensor,
    serialize_batch,
    serialize_tensor,
)


class SerializationTest(absltest.TestCase):
    """Tests for tensor serialization."""

    def test_serialize_tensor(self) -> None:
        """Test tensor serialization."""
        tensor = torch.randn(10, 5)
        data = serialize_tensor(tensor)

        self.assertIsInstance(data, bytes)
        self.assertGreater(len(data), 0)

    def test_deserialize_tensor(self) -> None:
        """Test tensor deserialization."""
        original = torch.randn(10, 5)
        data = serialize_tensor(original)

        restored = deserialize_tensor(data)

        torch.testing.assert_close(restored, original)

    def test_tensor_roundtrip_dtypes(self) -> None:
        """Test roundtrip for various dtypes."""
        dtypes = [torch.float32, torch.float16, torch.int64, torch.bool]

        for dtype in dtypes:
            if dtype == torch.bool:
                original = torch.randint(0, 2, (5, 3)).bool()
            elif dtype in (torch.int64,):
                original = torch.randint(0, 100, (5, 3), dtype=dtype)
            else:
                original = torch.randn(5, 3, dtype=dtype)

            data = serialize_tensor(original)
            restored = deserialize_tensor(data)

            torch.testing.assert_close(restored, original)


class BatchSerializationTest(absltest.TestCase):
    """Tests for batch serialization."""

    def test_serialize_batch(self) -> None:
        """Test batch serialization."""
        batch = {
            "input_ids": torch.randint(0, 100, (8, 32)),
            "labels": torch.randint(0, 10, (8,)),
        }

        data = serialize_batch(batch)

        self.assertIsInstance(data, bytes)
        self.assertGreater(len(data), 0)

    def test_deserialize_batch(self) -> None:
        """Test batch deserialization."""
        original = {
            "input_ids": torch.randint(0, 100, (8, 32)),
            "labels": torch.randint(0, 10, (8,)),
        }

        data = serialize_batch(original)
        restored = deserialize_batch(data)

        self.assertEqual(set(restored.keys()), set(original.keys()))
        for key in original:
            torch.testing.assert_close(restored[key], original[key])


class StreamResultTest(absltest.TestCase):
    """Tests for StreamResult dataclass."""

    def test_create_success(self) -> None:
        """Test creating successful result."""
        result = StreamResult(
            success=True,
            dp_rank=0,
            micro_batch_id=5,
            bytes_sent=1024,
            latency_ms=10.5,
        )

        self.assertTrue(result.success)
        self.assertEqual(result.dp_rank, 0)
        self.assertEqual(result.bytes_sent, 1024)
        self.assertIsNone(result.error)

    def test_create_failure(self) -> None:
        """Test creating failed result."""
        result = StreamResult(
            success=False,
            dp_rank=1,
            micro_batch_id=0,
            error="Connection failed",
        )

        self.assertFalse(result.success)
        self.assertEqual(result.error, "Connection failed")


class StreamStatsTest(absltest.TestCase):
    """Tests for StreamStats."""

    def test_record_success(self) -> None:
        """Test recording successful result."""
        stats = StreamStats()

        result = StreamResult(
            success=True,
            dp_rank=0,
            micro_batch_id=0,
            bytes_sent=1024,
            latency_ms=10.0,
        )
        stats.record(result)

        self.assertEqual(stats.total_batches, 1)
        self.assertEqual(stats.total_bytes, 1024)
        self.assertEqual(stats.total_latency_ms, 10.0)
        self.assertEqual(stats.failed_count, 0)

    def test_record_failure(self) -> None:
        """Test recording failed result."""
        stats = StreamStats()

        result = StreamResult(
            success=False,
            dp_rank=0,
            micro_batch_id=0,
            error="Failed",
        )
        stats.record(result)

        self.assertEqual(stats.total_batches, 1)
        self.assertEqual(stats.failed_count, 1)

    def test_avg_latency(self) -> None:
        """Test average latency calculation."""
        stats = StreamStats()

        for latency in [10.0, 20.0, 30.0]:
            result = StreamResult(
                success=True,
                dp_rank=0,
                micro_batch_id=0,
                latency_ms=latency,
            )
            stats.record(result)

        self.assertEqual(stats.avg_latency_ms, 20.0)

    def test_dp_stats(self) -> None:
        """Test per-DP statistics."""
        stats = StreamStats()

        for dp_rank in [0, 1, 0, 1]:
            result = StreamResult(
                success=True,
                dp_rank=dp_rank,
                micro_batch_id=0,
                bytes_sent=100,
            )
            stats.record(result)

        self.assertEqual(stats.dp_stats[0]["batches"], 2)
        self.assertEqual(stats.dp_stats[1]["batches"], 2)


class StreamManagerTest(absltest.TestCase):
    """Tests for StreamManager."""

    def test_create(self) -> None:
        """Test basic creation."""
        manager = StreamManager(
            worker_stubs=None,
            micro_batch_size=32,
        )

        self.assertEqual(manager._micro_batch_size, 32)
        self.assertEqual(manager.dp_degree, 1)

    def test_stream_batch_no_stubs(self) -> None:
        """Test streaming without worker stubs (local mode)."""
        manager = StreamManager(micro_batch_size=8)

        batch = {"x": torch.randn(16, 10)}
        results = manager.stream_batch(batch)

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)

    def test_reset_stats(self) -> None:
        """Test resetting statistics."""
        manager = StreamManager(micro_batch_size=8)

        batch = {"x": torch.randn(16, 10)}
        manager.stream_batch(batch)
        manager.stream_batch(batch)

        self.assertEqual(manager.stats.total_batches, 2)

        manager.reset_stats()

        self.assertEqual(manager.stats.total_batches, 0)


class LocalStreamManagerTest(absltest.TestCase):
    """Tests for LocalStreamManager."""

    def test_create(self) -> None:
        """Test creation."""
        manager = LocalStreamManager(micro_batch_size=8)

        self.assertEqual(manager._micro_batch_size, 8)
        self.assertEqual(len(manager.get_collected_batches()), 0)

    def test_stream_collects_batches(self) -> None:
        """Test that streaming collects batches."""
        manager = LocalStreamManager(micro_batch_size=8)

        batch1 = {"x": torch.randn(16, 10)}
        batch2 = {"x": torch.randn(16, 10)}

        manager.stream_batch(batch1)
        manager.stream_batch(batch2)

        collected = manager.get_collected_batches()
        self.assertEqual(len(collected), 2)

    def test_stream_creates_microbatches(self) -> None:
        """Test that streaming creates micro-batches."""
        manager = LocalStreamManager(micro_batch_size=4)

        batch = {"x": torch.randn(16, 10)}  # Will split into 4 micro-batches
        manager.stream_batch(batch)

        micros = manager.get_microbatches()
        self.assertEqual(len(micros), 4)
        for micro in micros:
            self.assertEqual(micro["x"].shape, (4, 10))

    def test_clear(self) -> None:
        """Test clearing collected batches."""
        manager = LocalStreamManager(micro_batch_size=8)

        manager.stream_batch({"x": torch.randn(16, 10)})
        self.assertGreater(len(manager.get_collected_batches()), 0)

        manager.clear()

        self.assertEqual(len(manager.get_collected_batches()), 0)
        self.assertEqual(len(manager.get_microbatches()), 0)

    def test_stream_result_bytes(self) -> None:
        """Test that stream result includes bytes sent."""
        manager = LocalStreamManager(micro_batch_size=8)

        batch = {"x": torch.randn(16, 10)}  # 16 * 10 * 4 bytes = 640 bytes
        results = manager.stream_batch(batch)

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)
        self.assertGreater(results[0].bytes_sent, 0)


if __name__ == "__main__":
    absltest.main()
