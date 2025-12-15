"""Tests for mesh.types module."""

from datetime import datetime, timedelta

from absl.testing import absltest

from distensor.mesh.types import (
    Availability,
    AvailabilityWindow,
    CostBreakdown,
    CostEstimate,
    FeasibilityReport,
    LayerProfile,
    MeshInfo,
    ModelProfile,
)


class AvailabilityWindowTest(absltest.TestCase):
    def test_creation(self) -> None:
        now = datetime.now()
        later = now + timedelta(hours=1)
        window = AvailabilityWindow(
            start_time=now,
            end_time=later,
            expected_workers=8,
            confidence=0.9,
        )
        self.assertEqual(window.expected_workers, 8)
        self.assertEqual(window.confidence, 0.9)

    def test_to_dict(self) -> None:
        now = datetime.now()
        later = now + timedelta(hours=1)
        window = AvailabilityWindow(
            start_time=now,
            end_time=later,
            expected_workers=8,
        )
        d = window.to_dict()
        self.assertIn("start_time", d)
        self.assertIn("end_time", d)
        self.assertEqual(d["expected_workers"], 8)
        self.assertEqual(d["confidence"], 1.0)


class MeshInfoTest(absltest.TestCase):
    def test_creation(self) -> None:
        info = MeshInfo(
            total_workers=16,
            available_workers=12,
            gpu_breakdown={"A100": 8, "V100": 8},
            region_breakdown={"us-east": 10, "us-west": 6},
        )
        self.assertEqual(info.total_workers, 16)
        self.assertEqual(info.available_workers, 12)
        self.assertEqual(info.gpu_breakdown["A100"], 8)

    def test_to_dict(self) -> None:
        info = MeshInfo(
            total_workers=16,
            available_workers=12,
            gpu_breakdown={"A100": 8},
            region_breakdown={"us-east": 16},
        )
        d = info.to_dict()
        self.assertEqual(d["total_workers"], 16)
        self.assertEqual(d["available_workers"], 12)
        self.assertIsInstance(d["queried_at"], str)  # ISO format

    def test_frozen(self) -> None:
        info = MeshInfo(
            total_workers=16,
            available_workers=12,
            gpu_breakdown={},
            region_breakdown={},
        )
        with self.assertRaises(AttributeError):
            info.total_workers = 20  # type: ignore[misc]


class LayerProfileTest(absltest.TestCase):
    def test_creation(self) -> None:
        layer = LayerProfile(
            name="layer1",
            layer_type="attention",
            params=1_000_000,
            memory_bytes=4_000_000,
            estimated_flops=2_000_000,
        )
        self.assertEqual(layer.name, "layer1")
        self.assertEqual(layer.layer_type, "attention")
        self.assertEqual(layer.params, 1_000_000)

    def test_to_dict(self) -> None:
        layer = LayerProfile(
            name="layer1",
            layer_type="mlp",
            params=1000,
            memory_bytes=4000,
        )
        d = layer.to_dict()
        self.assertEqual(d["name"], "layer1")
        self.assertEqual(d["layer_type"], "mlp")
        self.assertEqual(d["estimated_flops"], 0)


class ModelProfileTest(absltest.TestCase):
    def test_creation(self) -> None:
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=900_000,
            param_memory_bytes=4_000_000,
        )
        self.assertEqual(profile.total_params, 1_000_000)
        self.assertEqual(profile.trainable_params, 900_000)

    def test_with_layers(self) -> None:
        layer1 = LayerProfile("l1", "attention", 500_000, 2_000_000)
        layer2 = LayerProfile("l2", "mlp", 500_000, 2_000_000)
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=1_000_000,
            param_memory_bytes=4_000_000,
            layer_breakdown={"l1": layer1, "l2": layer2},
        )
        self.assertEqual(len(profile.layer_breakdown), 2)

    def test_to_dict(self) -> None:
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=900_000,
            param_memory_bytes=4_000_000,
            recommendations=["Use TP for attention"],
        )
        d = profile.to_dict()
        self.assertEqual(d["total_params"], 1_000_000)
        self.assertEqual(d["recommendations"], ["Use TP for attention"])


class AvailabilityTest(absltest.TestCase):
    def test_feasible(self) -> None:
        avail = Availability(
            feasible=True,
            workers_available=16,
            workers_required=8,
        )
        self.assertTrue(avail.feasible)
        self.assertEqual(avail.workers_available, 16)

    def test_not_feasible_with_issues(self) -> None:
        avail = Availability(
            feasible=False,
            workers_available=4,
            workers_required=8,
            issues=["Need 8 workers, only 4 available"],
        )
        self.assertFalse(avail.feasible)
        self.assertEqual(len(avail.issues), 1)

    def test_to_dict(self) -> None:
        avail = Availability(
            feasible=True,
            workers_available=16,
            workers_required=8,
            estimated_wait_minutes=5,
        )
        d = avail.to_dict()
        self.assertTrue(d["feasible"])
        self.assertEqual(d["estimated_wait_minutes"], 5)


class FeasibilityReportTest(absltest.TestCase):
    def test_feasible_report(self) -> None:
        report = FeasibilityReport(
            feasible=True,
            workers_required=8,
            workers_available=16,
            estimated_memory_per_stage={0: 10.5, 1: 12.3},
        )
        self.assertTrue(report.feasible)
        self.assertEqual(report.workers_required, 8)

    def test_with_issues(self) -> None:
        report = FeasibilityReport(
            feasible=False,
            workers_required=32,
            workers_available=16,
            issues=["Not enough workers"],
            warnings=["High network overhead expected"],
        )
        self.assertFalse(report.feasible)
        self.assertEqual(len(report.issues), 1)
        self.assertEqual(len(report.warnings), 1)

    def test_to_dict(self) -> None:
        report = FeasibilityReport(
            feasible=True,
            workers_required=8,
            workers_available=16,
            estimated_memory_per_stage={0: 10.5},
        )
        d = report.to_dict()
        self.assertTrue(d["feasible"])
        # Stage keys are converted to strings
        self.assertIn("0", d["estimated_memory_per_stage"])


class CostBreakdownTest(absltest.TestCase):
    def test_creation(self) -> None:
        breakdown = CostBreakdown(
            compute_cost=100.0,
            network_cost=10.0,
            storage_cost=5.0,
            overhead_cost=11.5,
        )
        self.assertEqual(breakdown.compute_cost, 100.0)
        self.assertEqual(breakdown.network_cost, 10.0)

    def test_to_dict(self) -> None:
        breakdown = CostBreakdown(compute_cost=100.0)
        d = breakdown.to_dict()
        self.assertEqual(d["compute_cost"], 100.0)
        self.assertEqual(d["network_cost"], 0.0)


class CostEstimateTest(absltest.TestCase):
    def test_creation(self) -> None:
        estimate = CostEstimate(
            total_cost=126.50,
            duration=timedelta(hours=2),
        )
        self.assertEqual(estimate.total_cost, 126.50)
        self.assertEqual(estimate.currency, "USD")

    def test_with_breakdown(self) -> None:
        breakdown = CostBreakdown(
            compute_cost=100.0,
            network_cost=10.0,
        )
        estimate = CostEstimate(
            total_cost=110.0,
            breakdown=breakdown,
            assumptions=["Assumed A100 GPUs"],
        )
        self.assertEqual(estimate.breakdown.compute_cost, 100.0)
        self.assertEqual(len(estimate.assumptions), 1)

    def test_to_dict(self) -> None:
        estimate = CostEstimate(
            total_cost=100.0,
            duration=timedelta(hours=1, minutes=30),
        )
        d = estimate.to_dict()
        self.assertEqual(d["total_cost"], 100.0)
        self.assertEqual(d["duration_seconds"], 5400.0)  # 1.5 hours


if __name__ == "__main__":
    absltest.main()
