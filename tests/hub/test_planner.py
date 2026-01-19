"""Tests for hub.planner module."""

from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.hub.config import NodeInfo
from distensor.hub.planner import (
    BatchRecommendation,
    ModelSpecs,
    PlacementMapping,
    PlannerResult,
    _build_placement,
    _estimate_memory_per_rank_gb,
    _find_max_micro_batch,
    _get_divisors,
    _group_nodes_by_device,
    format_planner_result,
    plan_parallelism,
)


def _make_node(
    node_id: str,
    gpu_type: str = "H100",
    gpu_memory_gb: float = 80.0,
    compute_backend: str = "cuda",
) -> NodeInfo:
    """Create a test NodeInfo."""
    return NodeInfo(
        node_id=node_id,
        endpoint=f"{node_id}:50052",
        p2p_endpoint=f"{node_id}:50053",
        gpu_type=gpu_type,
        gpu_memory_gb=gpu_memory_gb,
        compute_backend=compute_backend,
    )


class ModelSpecsTest(absltest.TestCase):
    """Tests for ModelSpecs validation."""

    def test_valid_model_specs(self) -> None:
        specs = ModelSpecs(
            num_params=1_000_000_000,
            dtype="bf16",
            optimizer_strategy="dp",
        )
        self.assertEqual(specs.num_params, 1_000_000_000)
        self.assertEqual(specs.dtype, "bf16")
        self.assertEqual(specs.optimizer_strategy, "dp")

    def test_invalid_num_params(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ModelSpecs(num_params=0)
        self.assertIn("num_params must be >= 1", str(cm.exception))

    def test_invalid_dtype(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ModelSpecs(num_params=1000, dtype="invalid")
        self.assertIn("dtype must be one of", str(cm.exception))

    def test_invalid_optimizer_strategy(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ModelSpecs(num_params=1000, optimizer_strategy="invalid")
        self.assertIn("optimizer_strategy must be one of", str(cm.exception))


class DivisorsTest(absltest.TestCase):
    """Tests for _get_divisors helper."""

    def test_divisors_of_1(self) -> None:
        self.assertEqual(_get_divisors(1), [1])

    def test_divisors_of_6(self) -> None:
        self.assertEqual(_get_divisors(6), [1, 2, 3, 6])

    def test_divisors_of_8(self) -> None:
        self.assertEqual(_get_divisors(8), [1, 2, 4, 8])

    def test_divisors_of_12(self) -> None:
        self.assertEqual(_get_divisors(12), [1, 2, 3, 4, 6, 12])

    def test_divisors_of_prime(self) -> None:
        self.assertEqual(_get_divisors(13), [1, 13])


class MemoryEstimationTest(absltest.TestCase):
    """Tests for memory estimation."""

    def test_basic_memory_estimation(self) -> None:
        specs = ModelSpecs(
            num_params=1_000_000_000,  # 1B params
            dtype="bf16",
            optimizer_strategy="dp",
        )
        mem = _estimate_memory_per_rank_gb(specs, tp_degree=1, pp_degree=1, dp_degree=1)
        # 1B params * 2 bytes (bf16) + optimizer states
        # Should be several GB
        self.assertGreater(mem, 2.0)

    def test_tp_reduces_memory(self) -> None:
        specs = ModelSpecs(num_params=1_000_000_000, dtype="bf16")
        mem_tp1 = _estimate_memory_per_rank_gb(specs, tp_degree=1, pp_degree=1, dp_degree=1)
        mem_tp2 = _estimate_memory_per_rank_gb(specs, tp_degree=2, pp_degree=1, dp_degree=1)
        mem_tp4 = _estimate_memory_per_rank_gb(specs, tp_degree=4, pp_degree=1, dp_degree=1)

        self.assertGreater(mem_tp1, mem_tp2)
        self.assertGreater(mem_tp2, mem_tp4)

    def test_pp_reduces_memory(self) -> None:
        specs = ModelSpecs(num_params=1_000_000_000, dtype="bf16")
        mem_pp1 = _estimate_memory_per_rank_gb(specs, tp_degree=1, pp_degree=1, dp_degree=1)
        mem_pp2 = _estimate_memory_per_rank_gb(specs, tp_degree=1, pp_degree=2, dp_degree=1)

        self.assertGreater(mem_pp1, mem_pp2)

    def test_zero3_reduces_memory(self) -> None:
        specs_dp = ModelSpecs(
            num_params=1_000_000_000,
            dtype="bf16",
            optimizer_strategy="dp",
        )
        specs_zero3 = ModelSpecs(
            num_params=1_000_000_000,
            dtype="bf16",
            optimizer_strategy="zero3",
        )
        mem_dp = _estimate_memory_per_rank_gb(specs_dp, 1, 1, 4)
        mem_zero3 = _estimate_memory_per_rank_gb(specs_zero3, 1, 1, 4)

        self.assertGreater(mem_dp, mem_zero3)


class GroupNodesTest(absltest.TestCase):
    """Tests for node grouping by device type."""

    def test_single_device_type(self) -> None:
        nodes = [
            _make_node("n1", "H100"),
            _make_node("n2", "H100"),
        ]
        groups = _group_nodes_by_device(nodes)
        self.assertEqual(len(groups), 1)
        self.assertIn("H100", groups)
        self.assertEqual(len(groups["H100"]), 2)

    def test_multiple_device_types(self) -> None:
        nodes = [
            _make_node("n1", "H100", 80.0),
            _make_node("n2", "A100", 40.0),
            _make_node("n3", "H100", 80.0),
        ]
        groups = _group_nodes_by_device(nodes)
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups["H100"]), 2)
        self.assertEqual(len(groups["A100"]), 1)

    def test_unknown_gpu_uses_backend(self) -> None:
        nodes = [
            _make_node("n1", "unknown", compute_backend="mps"),
        ]
        groups = _group_nodes_by_device(nodes)
        self.assertIn("mps", groups)


class BuildPlacementTest(absltest.TestCase):
    """Tests for placement building."""

    def test_homogeneous_nodes(self) -> None:
        nodes = [_make_node(f"n{i}", "H100") for i in range(4)]
        placement = _build_placement(nodes, tp_degree=2, pp_degree=1, dp_degree=2)

        self.assertEqual(len(placement.node_order), 4)
        self.assertIsNotNone(placement.tp_group_assignments)
        self.assertEqual(len(placement.tp_group_assignments), 2)  # 2 DP replicas

    def test_heterogeneous_prefers_homogeneous_groups(self) -> None:
        # 2 H100s and 2 A100s
        nodes = [
            _make_node("h1", "H100", 80.0),
            _make_node("h2", "H100", 80.0),
            _make_node("a1", "A100", 40.0),
            _make_node("a2", "A100", 40.0),
        ]
        placement = _build_placement(nodes, tp_degree=2, pp_degree=1, dp_degree=2)

        # Should form homogeneous TP groups: one H100 group, one A100 group
        self.assertEqual(len(placement.node_order), 4)
        self.assertIsNotNone(placement.tp_group_assignments)

        # First group should be high-memory (H100s)
        first_group = placement.tp_group_assignments[0]
        self.assertTrue(all(n.startswith("h") for n in first_group))

    def test_insufficient_nodes_raises(self) -> None:
        nodes = [_make_node("n1", "H100")]
        with self.assertRaises(ConfigurationError):
            _build_placement(nodes, tp_degree=2, pp_degree=1, dp_degree=2)


class FindMaxMicroBatchTest(absltest.TestCase):
    """Tests for max micro-batch finding."""

    def test_finds_valid_batch_size(self) -> None:
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")
        max_batch = _find_max_micro_batch(specs, 1, 1, 1, min_memory_gb=80.0)

        self.assertGreaterEqual(max_batch, 1)
        self.assertLessEqual(max_batch, 256)

    def test_larger_memory_allows_larger_batch(self) -> None:
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")
        batch_16gb = _find_max_micro_batch(specs, 1, 1, 1, min_memory_gb=16.0)
        batch_80gb = _find_max_micro_batch(specs, 1, 1, 1, min_memory_gb=80.0)

        self.assertLessEqual(batch_16gb, batch_80gb)


class PlanParallelismTest(absltest.TestCase):
    """Tests for the main plan_parallelism function."""

    def test_single_node(self) -> None:
        nodes = [_make_node("n1", "H100", 80.0)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs)

        self.assertTrue(result.feasible)
        self.assertEqual(result.parallel_config.data_parallel, 1)
        self.assertEqual(result.parallel_config.tensor_parallel, 1)
        self.assertEqual(result.parallel_config.pipeline_parallel, 1)

    def test_four_nodes_finds_valid_config(self) -> None:
        nodes = [_make_node(f"n{i}", "H100", 80.0) for i in range(4)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs)

        self.assertTrue(result.feasible)
        total = (
            result.parallel_config.data_parallel
            * result.parallel_config.tensor_parallel
            * result.parallel_config.pipeline_parallel
        )
        self.assertEqual(total, 4)

    def test_eight_nodes_uses_all(self) -> None:
        nodes = [_make_node(f"n{i}", "H100", 80.0) for i in range(8)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs)

        self.assertTrue(result.feasible)
        self.assertEqual(len(result.placement.node_order), 8)

    def test_target_batch_achievable(self) -> None:
        nodes = [_make_node(f"n{i}", "H100", 80.0) for i in range(4)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs, target_global_batch=16)

        # Should achieve some batch size
        self.assertGreater(result.batch_recommendation.global_batch_size, 0)

    def test_target_batch_not_exact_issues_warning(self) -> None:
        nodes = [_make_node(f"n{i}", "H100", 80.0) for i in range(4)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        # Use a prime number that's unlikely to be exactly achievable
        result = plan_parallelism(nodes, specs, target_global_batch=17)

        if result.batch_recommendation.global_batch_size != 17:
            self.assertGreater(len(result.issues), 0)

    def test_no_nodes_raises(self) -> None:
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")
        with self.assertRaises(ConfigurationError):
            plan_parallelism([], specs)

    def test_respects_min_tp_degree(self) -> None:
        nodes = [_make_node(f"n{i}", "H100", 80.0) for i in range(4)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs, min_tp_degree=2)

        self.assertGreaterEqual(result.parallel_config.tensor_parallel, 2)

    def test_respects_min_pp_degree(self) -> None:
        nodes = [_make_node(f"n{i}", "H100", 80.0) for i in range(4)]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs, min_pp_degree=2)

        self.assertGreaterEqual(result.parallel_config.pipeline_parallel, 2)

    def test_heterogeneous_mesh(self) -> None:
        # Mix of H100s and MacBooks
        nodes = [
            _make_node("h1", "H100", 80.0, "cuda"),
            _make_node("h2", "H100", 80.0, "cuda"),
            _make_node("m1", "M2", 24.0, "mps"),
            _make_node("m2", "M2", 24.0, "mps"),
        ]
        specs = ModelSpecs(num_params=100_000_000, dtype="bf16")

        result = plan_parallelism(nodes, specs)

        self.assertTrue(result.feasible)
        self.assertEqual(len(result.placement.node_order), 4)


class BatchRecommendationTest(absltest.TestCase):
    """Tests for BatchRecommendation."""

    def test_to_dict(self) -> None:
        rec = BatchRecommendation(
            micro_batch_size=4,
            grad_accum_steps=2,
            global_batch_size=32,
            max_micro_batch=8,
            reasoning="Test",
        )
        d = rec.to_dict()
        self.assertEqual(d["micro_batch_size"], 4)
        self.assertEqual(d["grad_accum_steps"], 2)
        self.assertEqual(d["global_batch_size"], 32)


class PlacementMappingTest(absltest.TestCase):
    """Tests for PlacementMapping."""

    def test_to_dict(self) -> None:
        placement = PlacementMapping(
            node_order=["n1", "n2"],
            device_groups={"H100": ["n1", "n2"]},
        )
        d = placement.to_dict()
        self.assertEqual(d["node_order"], ["n1", "n2"])
        self.assertEqual(d["device_groups"], {"H100": ["n1", "n2"]})


class PlannerResultTest(absltest.TestCase):
    """Tests for PlannerResult."""

    def test_to_dict(self) -> None:
        from distensor.core.config import ParallelConfig

        result = PlannerResult(
            parallel_config=ParallelConfig(data_parallel=2),
            placement=PlacementMapping(node_order=["n1", "n2"]),
            batch_recommendation=BatchRecommendation(
                micro_batch_size=4,
                grad_accum_steps=1,
                global_batch_size=8,
                max_micro_batch=8,
                reasoning="Test",
            ),
            memory_per_rank_gb=10.0,
        )
        d = result.to_dict()
        self.assertIn("parallel_config", d)
        self.assertIn("placement", d)
        self.assertIn("batch_recommendation", d)
        self.assertEqual(d["memory_per_rank_gb"], 10.0)


class FormatPlannerResultTest(absltest.TestCase):
    """Tests for format_planner_result."""

    def test_format_basic(self) -> None:
        from distensor.core.config import ParallelConfig

        result = PlannerResult(
            parallel_config=ParallelConfig(data_parallel=2, tensor_parallel=2),
            placement=PlacementMapping(
                node_order=["n1", "n2", "n3", "n4"],
                tp_group_assignments=[["n1", "n2"], ["n3", "n4"]],
            ),
            batch_recommendation=BatchRecommendation(
                micro_batch_size=4,
                grad_accum_steps=1,
                global_batch_size=8,
                max_micro_batch=8,
                reasoning="Test",
            ),
            memory_per_rank_gb=10.0,
        )
        formatted = format_planner_result(result)

        self.assertIn("Planner Result", formatted)
        self.assertIn("DP=2", formatted)
        self.assertIn("TP=2", formatted)
        self.assertIn("Micro-batch: 4", formatted)

    def test_format_with_issues(self) -> None:
        from distensor.core.config import ParallelConfig

        result = PlannerResult(
            parallel_config=ParallelConfig(),
            placement=PlacementMapping(node_order=["n1"]),
            batch_recommendation=BatchRecommendation(
                micro_batch_size=1,
                grad_accum_steps=1,
                global_batch_size=1,
                max_micro_batch=1,
                reasoning="Test",
            ),
            memory_per_rank_gb=5.0,
            issues=["Target batch not achievable"],
        )
        formatted = format_planner_result(result)

        self.assertIn("Issues", formatted)
        self.assertIn("Target batch not achievable", formatted)


if __name__ == "__main__":
    absltest.main()
