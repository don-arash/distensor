"""Tests for collective registry."""

from typing import Any

import torch
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.primitives import (
    AllReduceOp,
    CollectiveContext,
    ReduceOp,
    clear_registry,
    create_collective_from_config,
    get_allreduce,
    list_allreduce_algorithms,
    list_collectives,
    register_allreduce,
    register_collective,
)
from distensor.primitives.registry import CollectiveRegistrationError


class TestRegisterCollective(absltest.TestCase):
    """Tests for register_collective decorator."""

    def setUp(self):
        clear_registry()

    def tearDown(self):
        clear_registry()

    def test_register_custom_allreduce(self):
        @register_collective("test_allreduce")
        class TestAllReduce(AllReduceOp):
            @property
            def name(self) -> str:
                return "test_allreduce"

            def execute(
                self,
                tensor: torch.Tensor,
                context: CollectiveContext,
                **kwargs: Any,
            ) -> torch.Tensor:
                del context, kwargs
                return tensor.clone()

            def estimate_time(
                self,
                tensor_size_bytes: int,
                context: CollectiveContext,
            ) -> float:
                del tensor_size_bytes, context
                return 0.1

        # Should be in registry
        self.assertIn("test_allreduce", list_collectives())

        # Should be gettable
        cls = get_allreduce("test_allreduce")
        self.assertEqual(cls, TestAllReduce)

    def test_register_duplicate_raises(self):
        @register_collective("dup_test")
        class First(AllReduceOp):
            @property
            def name(self) -> str:
                return "first"

            def execute(self, t: torch.Tensor, c: CollectiveContext, **k: Any) -> torch.Tensor:
                del c, k
                return t

            def estimate_time(self, s: int, c: CollectiveContext) -> float:
                del s, c
                return 0.0

        with self.assertRaises(CollectiveRegistrationError):

            @register_collective("dup_test")
            class Second(AllReduceOp):
                @property
                def name(self) -> str:
                    return "second"

                def execute(self, t: torch.Tensor, c: CollectiveContext, **k: Any) -> torch.Tensor:
                    del c, k
                    return t

                def estimate_time(self, s: int, c: CollectiveContext) -> float:
                    del s, c
                    return 0.0


class TestRegisterAllreduce(absltest.TestCase):
    """Tests for register_allreduce function."""

    def setUp(self):
        clear_registry()

    def tearDown(self):
        clear_registry()

    def test_register_valid(self):
        class MyAllReduce(AllReduceOp):
            @property
            def name(self) -> str:
                return "my_ar"

            def execute(self, t: torch.Tensor, c: CollectiveContext, **k: Any) -> torch.Tensor:
                del c, k
                return t

            def estimate_time(self, s: int, c: CollectiveContext) -> float:
                del s, c
                return 0.0

        register_allreduce("my_ar", MyAllReduce)
        self.assertIn("my_ar", list_collectives())


class TestGetAllreduce(absltest.TestCase):
    """Tests for get_allreduce."""

    def test_get_builtin(self):
        # Built-in algorithms should be available
        cls = get_allreduce("ring")
        self.assertIsNotNone(cls)

    def test_get_not_found(self):
        with self.assertRaises(ConfigurationError):
            get_allreduce("nonexistent_algorithm")


class TestListAlgorithms(absltest.TestCase):
    """Tests for list_*_algorithms functions."""

    def test_list_allreduce(self):
        algos = list_allreduce_algorithms()
        self.assertIn("ring", algos)
        self.assertIn("tree", algos)


class TestCreateCollectiveFromConfig(absltest.TestCase):
    """Tests for create_collective_from_config."""

    def test_create_allreduce(self):
        op = create_collective_from_config("allreduce", "ring")
        self.assertEqual(op.name, "ring_allreduce")

    def test_create_allgather(self):
        op = create_collective_from_config("allgather", "ring")
        self.assertEqual(op.name, "ring_allgather")

    def test_create_scatter(self):
        op = create_collective_from_config("scatter", "direct", root=0)
        self.assertEqual(op.name, "direct_scatter")

    def test_create_broadcast(self):
        op = create_collective_from_config("broadcast", "tree")
        self.assertEqual(op.name, "tree_broadcast")

    def test_create_reducescatter(self):
        op = create_collective_from_config("reducescatter", "ring")
        self.assertEqual(op.name, "ring_reducescatter")

    def test_create_unknown_type_raises(self):
        with self.assertRaises(ConfigurationError):
            create_collective_from_config("unknown_type", "ring")

    def test_create_with_reduce_op(self):
        op = create_collective_from_config("allreduce", "ring", reduce_op=ReduceOp.AVG)
        self.assertEqual(op.reduce_op, ReduceOp.AVG)


class TestClearRegistry(absltest.TestCase):
    """Tests for clear_registry."""

    def test_clear(self):
        @register_collective("to_clear")
        class ToClear(AllReduceOp):
            @property
            def name(self) -> str:
                return "to_clear"

            def execute(self, t: torch.Tensor, c: CollectiveContext, **k: Any) -> torch.Tensor:  # noqa: ARG002
                return t

            def estimate_time(self, s: int, c: CollectiveContext) -> float:  # noqa: ARG002
                return 0.0

        self.assertIn("to_clear", list_collectives())

        clear_registry()

        self.assertNotIn("to_clear", list_collectives())


if __name__ == "__main__":
    absltest.main()
