"""Tensor parallel specifications for distributed models.

TensorParallelSpec defines how model parameters are sharded across
tensor parallel workers. Required when tensor_parallel > 1.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from distensor.core.exceptions import ConfigurationError


@dataclass(frozen=True)
class Shard:
    """Marker for sharding a tensor along a specific dimension.

    Attributes:
        dim: Dimension to shard along (0 for row, 1 for column)

    Example:
        >>> # Shard weight matrix along output dimension
        >>> Shard(dim=0)
        >>> # Shard along input dimension
        >>> Shard(dim=1)
    """

    dim: int

    def __post_init__(self) -> None:
        """Validate shard dimension."""
        if self.dim < 0:
            raise ConfigurationError(
                f"Shard dimension must be non-negative, got {self.dim}",
                {"dim": self.dim},
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {"type": "shard", "dim": self.dim}


@dataclass(frozen=True)
class Replicate:
    """Marker for explicitly replicated weights (no sharding).

    Replicated parameters are duplicated across all tensor parallel workers.
    Use for small parameters where sharding overhead exceeds benefit.

    Example:
        >>> # LayerNorm weights should be replicated
        >>> Replicate()
    """

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {"type": "replicate"}


ShardSpec = Shard | Replicate


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a glob-style pattern to a compiled regex.

    Supports:
    - "*" matches any sequence of characters
    - "?" matches any single character

    Args:
        pattern: Glob pattern like "layers.*.self_attn.q_proj.weight"

    Returns:
        Compiled regex pattern
    """
    # Escape special regex chars except * and ?
    escaped = re.escape(pattern)
    # Convert glob wildcards to regex
    escaped = escaped.replace(r"\*", "[^.]*")
    escaped = escaped.replace(r"\?", ".")
    return re.compile(f"^{escaped}$")


@dataclass(frozen=True)
class TensorParallelSpec:
    """Tensor parallel specifications for model parameters.

    Defines how each parameter should be sharded across tensor parallel workers.
    Required when tensor_parallel > 1 in ParallelConfig.

    Attributes:
        specs: Dict mapping parameter name patterns to shard specifications

    Example:
        >>> spec = TensorParallelSpec(
        ...     {
        ...         "layers.*.self_attn.q_proj.weight": Shard(dim=0),
        ...         "layers.*.self_attn.k_proj.weight": Shard(dim=0),
        ...         "layers.*.self_attn.v_proj.weight": Shard(dim=0),
        ...         "layers.*.self_attn.o_proj.weight": Shard(dim=1),
        ...         "layers.*.mlp.gate_proj.weight": Shard(dim=0),
        ...         "layers.*.mlp.up_proj.weight": Shard(dim=0),
        ...         "layers.*.mlp.down_proj.weight": Shard(dim=1),
        ...         "layers.*.input_layernorm.weight": Replicate(),
        ...     }
        ... )
    """

    specs: dict[str, ShardSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate tensor parallel spec."""
        if not self.specs:
            raise ConfigurationError(
                "TensorParallelSpec must have at least one spec",
                {"num_specs": 0},
            )

        for pattern, spec in self.specs.items():
            if not isinstance(spec, (Shard, Replicate)):
                raise ConfigurationError(
                    f"Invalid spec type for '{pattern}': {type(spec).__name__}. "
                    "Use Shard(dim=N) or Replicate()",
                    {"pattern": pattern, "spec_type": type(spec).__name__},
                )

    @classmethod
    def from_dict(cls, specs: dict[str, Shard | Replicate]) -> TensorParallelSpec:
        """Create TensorParallelSpec from a dict.

        Args:
            specs: Dict mapping parameter patterns to Shard/Replicate

        Returns:
            TensorParallelSpec instance
        """
        return cls(specs=specs)

    def get_spec_for_param(self, param_name: str) -> ShardSpec | None:
        """Get the sharding spec for a parameter name.

        Matches parameter name against patterns in order.
        First match wins.

        Args:
            param_name: Full parameter name (e.g., "layers.0.self_attn.q_proj.weight")

        Returns:
            Shard or Replicate spec, or None if no pattern matches
        """
        for pattern, spec in self.specs.items():
            regex = _glob_to_regex(pattern)
            if regex.match(param_name):
                return spec
        return None

    def get_matching_params(
        self,
        param_names: list[str],
    ) -> dict[str, ShardSpec]:
        """Get all parameters that match specs with their sharding.

        Args:
            param_names: List of parameter names from the model

        Returns:
            Dict mapping matched param names to their ShardSpec
        """
        result = {}
        for param_name in param_names:
            spec = self.get_spec_for_param(param_name)
            if spec is not None:
                result[param_name] = spec
        return result

    def validate_against_params(
        self,
        param_shapes: dict[str, tuple[int, ...]],
        tp_degree: int,
    ) -> list[str]:
        """Validate specs against actual model parameters.

        Args:
            param_shapes: Dict of parameter name to shape
            tp_degree: Tensor parallel degree

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check each spec pattern matches at least one param
        for pattern in self.specs:
            regex = _glob_to_regex(pattern)
            matches = [p for p in param_shapes if regex.match(p)]
            if not matches:
                errors.append(f"Pattern '{pattern}' matches no parameters")

        # Check shard dimensions are valid
        for param_name, shape in param_shapes.items():
            spec = self.get_spec_for_param(param_name)
            if spec is None:
                continue

            if isinstance(spec, Shard):
                if spec.dim >= len(shape):
                    errors.append(
                        f"Shard dim={spec.dim} invalid for '{param_name}' with shape {shape}"
                    )
                elif shape[spec.dim] % tp_degree != 0:
                    errors.append(
                        f"Dimension {spec.dim} of '{param_name}' (size {shape[spec.dim]}) "
                        f"not divisible by TP degree {tp_degree}"
                    )

        return errors

    @property
    def num_specs(self) -> int:
        """Number of spec patterns."""
        return len(self.specs)

    @property
    def patterns(self) -> list[str]:
        """All spec patterns."""
        return list(self.specs.keys())

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "specs": {k: v.to_dict() for k, v in self.specs.items()},
            "num_specs": self.num_specs,
        }
