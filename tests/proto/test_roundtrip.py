"""Tests for protobuf roundtrip serialization."""

from absl.testing import absltest

from distensor.proto import common_pb2, config_pb2, mesh_pb2, training_pb2


class CommonTypesRoundtripTest(absltest.TestCase):
    def test_version_header_roundtrip(self) -> None:
        original = common_pb2.VersionHeader(protocol_version=0x00010000)
        serialized = original.SerializeToString()
        restored = common_pb2.VersionHeader()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.protocol_version, 0x00010000)

    def test_timestamp_roundtrip(self) -> None:
        original = common_pb2.Timestamp(seconds=1702656000, nanos=123456789)
        serialized = original.SerializeToString()
        restored = common_pb2.Timestamp()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.seconds, 1702656000)
        self.assertEqual(restored.nanos, 123456789)

    def test_duration_roundtrip(self) -> None:
        original = common_pb2.Duration(seconds=3600, nanos=500000000)
        serialized = original.SerializeToString()
        restored = common_pb2.Duration()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.seconds, 3600)
        self.assertEqual(restored.nanos, 500000000)

    def test_worker_id_roundtrip(self) -> None:
        uuid = "550e8400-e29b-41d4-a716-446655440000"
        original = common_pb2.WorkerId(uuid=uuid)
        serialized = original.SerializeToString()
        restored = common_pb2.WorkerId()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.uuid, uuid)

    def test_job_id_roundtrip(self) -> None:
        uuid = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
        original = common_pb2.JobId(uuid=uuid)
        serialized = original.SerializeToString()
        restored = common_pb2.JobId()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.uuid, uuid)

    def test_tensor_metadata_roundtrip(self) -> None:
        original = common_pb2.TensorMetadata(
            shape=[2, 3, 224, 224],
            dtype="float32",
            device="cuda:0",
            numel=301056,
            size_bytes=1204224,
        )
        serialized = original.SerializeToString()
        restored = common_pb2.TensorMetadata()
        restored.ParseFromString(serialized)
        self.assertEqual(list(restored.shape), [2, 3, 224, 224])
        self.assertEqual(restored.dtype, "float32")
        self.assertEqual(restored.device, "cuda:0")
        self.assertEqual(restored.numel, 301056)
        self.assertEqual(restored.size_bytes, 1204224)

    def test_error_roundtrip(self) -> None:
        original = common_pb2.Error(
            code=common_pb2.ERROR_CODE_CONFIGURATION,
            message="Invalid configuration",
            details={"field": "data_parallel", "value": "-1"},
        )
        serialized = original.SerializeToString()
        restored = common_pb2.Error()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.code, common_pb2.ERROR_CODE_CONFIGURATION)
        self.assertEqual(restored.message, "Invalid configuration")
        self.assertEqual(dict(restored.details), {"field": "data_parallel", "value": "-1"})


class ConfigTypesRoundtripTest(absltest.TestCase):
    def test_parallel_config_roundtrip(self) -> None:
        original = config_pb2.ParallelConfig(
            data_parallel=8,
            tensor_parallel=2,
            pipeline_parallel=4,
            sequence_parallel=2,
            allreduce_op="ring",
        )
        serialized = original.SerializeToString()
        restored = config_pb2.ParallelConfig()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.data_parallel, 8)
        self.assertEqual(restored.tensor_parallel, 2)
        self.assertEqual(restored.pipeline_parallel, 4)
        self.assertEqual(restored.sequence_parallel, 2)
        self.assertEqual(restored.allreduce_op, "ring")

    def test_sharding_config_auto_roundtrip(self) -> None:
        original = config_pb2.ShardingConfig(auto=config_pb2.AutoSharding())
        serialized = original.SerializeToString()
        restored = config_pb2.ShardingConfig()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.WhichOneof("config"), "auto")

    def test_sharding_config_hints_roundtrip(self) -> None:
        hints = config_pb2.ShardingHints(
            preferred_stages=4,
            memory_budget_fraction=0.8,
            prefer_compute_balance=True,
        )
        original = config_pb2.ShardingConfig(hints=hints)
        serialized = original.SerializeToString()
        restored = config_pb2.ShardingConfig()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.WhichOneof("config"), "hints")
        self.assertEqual(restored.hints.preferred_stages, 4)
        self.assertAlmostEqual(restored.hints.memory_budget_fraction, 0.8, places=5)

    def test_stage_mapping_roundtrip(self) -> None:
        stage = config_pb2.StageDefinition(
            stage_id=0,
            layer_names=["embed", "layer_0", "layer_1"],
            start_layer=0,
            end_layer=2,
            estimated_compute_fraction=0.25,
        )
        original = config_pb2.StageMapping(stages=[stage])
        serialized = original.SerializeToString()
        restored = config_pb2.StageMapping()
        restored.ParseFromString(serialized)
        self.assertEqual(len(restored.stages), 1)
        self.assertEqual(restored.stages[0].stage_id, 0)
        self.assertEqual(list(restored.stages[0].layer_names), ["embed", "layer_0", "layer_1"])


class MeshTypesRoundtripTest(absltest.TestCase):
    def test_mesh_info_roundtrip(self) -> None:
        original = mesh_pb2.MeshInfo(
            total_workers=100,
            available_workers=75,
            gpu_breakdown={"A100": 50, "H100": 25},
            region_breakdown={"us-west-2": 60, "eu-west-1": 40},
        )
        serialized = original.SerializeToString()
        restored = mesh_pb2.MeshInfo()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.total_workers, 100)
        self.assertEqual(restored.available_workers, 75)
        self.assertEqual(dict(restored.gpu_breakdown), {"A100": 50, "H100": 25})

    def test_feasible_config_roundtrip(self) -> None:
        config = config_pb2.ParallelConfig(
            data_parallel=4,
            tensor_parallel=2,
            pipeline_parallel=2,
        )
        original = mesh_pb2.FeasibleConfig(
            config=config,
            estimated_throughput=1000.0,
            estimated_cost_per_hour=5.0,
            confidence=0.95,
            notes=["Optimal for your model size"],
        )
        serialized = original.SerializeToString()
        restored = mesh_pb2.FeasibleConfig()
        restored.ParseFromString(serialized)
        self.assertEqual(restored.config.data_parallel, 4)
        self.assertAlmostEqual(restored.estimated_throughput, 1000.0, places=2)
        self.assertAlmostEqual(restored.confidence, 0.95, places=2)


class TrainingTypesRoundtripTest(absltest.TestCase):
    def test_loss_result_roundtrip(self) -> None:
        original = training_pb2.LossResult(
            loss=2.5,
            gradient_norm=1.2,
            micro_batch_losses=[2.4, 2.5, 2.6],
            success=True,
        )
        serialized = original.SerializeToString()
        restored = training_pb2.LossResult()
        restored.ParseFromString(serialized)
        self.assertAlmostEqual(restored.loss, 2.5, places=5)
        self.assertAlmostEqual(restored.gradient_norm, 1.2, places=5)
        # Float32 has limited precision, use approximate comparison
        self.assertEqual(len(restored.micro_batch_losses), 3)
        for actual, expected in zip(restored.micro_batch_losses, [2.4, 2.5, 2.6], strict=True):
            self.assertAlmostEqual(actual, expected, places=5)
        self.assertTrue(restored.success)

    def test_attribution_roundtrip(self) -> None:
        worker_list = training_pb2.WorkerList(
            workers=[common_pb2.WorkerId(uuid="worker-1")]
        )
        original = training_pb2.Attribution(
            dp_replicas_used=[0, 1, 2, 3],
            workers_by_stage={0: worker_list},
            stage_forward_times_ms={0: 10.5, 1: 12.3},
            stage_backward_times_ms={0: 15.2, 1: 14.8},
        )
        serialized = original.SerializeToString()
        restored = training_pb2.Attribution()
        restored.ParseFromString(serialized)
        self.assertEqual(list(restored.dp_replicas_used), [0, 1, 2, 3])
        self.assertEqual(len(restored.workers_by_stage[0].workers), 1)

    def test_timing_roundtrip(self) -> None:
        original = training_pb2.Timing(
            total_ms=100.0,
            forward_ms=40.0,
            backward_ms=50.0,
            comm_ms=10.0,
        )
        serialized = original.SerializeToString()
        restored = training_pb2.Timing()
        restored.ParseFromString(serialized)
        self.assertAlmostEqual(restored.total_ms, 100.0, places=2)
        self.assertAlmostEqual(restored.forward_ms, 40.0, places=2)


if __name__ == "__main__":
    absltest.main()
