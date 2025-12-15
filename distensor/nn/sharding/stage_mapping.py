"""Pipeline stage mapping for distributed models.

StageMapping defines how model modules are partitioned across pipeline stages.
Users must provide this configuration - the system validates and executes it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from distensor.core.exceptions import ConfigurationError


def _parse_range_syntax(pattern: str) -> list[str]:
    """Parse range syntax into individual module names.

    Supports:
    - "layers.0:8" → layers.0, layers.1, ..., layers.7
    - "layers.0" → just layers.0
    - "embed_tokens" → exact match

    Args:
        pattern: Module name or range pattern

    Returns:
        List of expanded module names
    """
    # Check for range syntax: prefix.start:end
    match = re.match(r"^(.+)\.(\d+):(\d+)$", pattern)
    if match:
        prefix = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3))
        if start >= end:
            raise ConfigurationError(
                f"Invalid range: start ({start}) must be less than end ({end})",
                {"pattern": pattern},
            )
        return [f"{prefix}.{i}" for i in range(start, end)]

    # No range syntax, return as-is
    return [pattern]


def _expand_patterns(patterns: list[str]) -> list[str]:
    """Expand all patterns in a list, preserving order.

    Args:
        patterns: List of module names or range patterns

    Returns:
        Flattened list of expanded module names
    """
    result = []
    for pattern in patterns:
        result.extend(_parse_range_syntax(pattern))
    return result


@dataclass(frozen=True)
class StageMapping:
    """Explicit pipeline stage mapping for a model.

    StageMapping defines which model modules belong to which pipeline stage.
    This is required for distributed model execution.

    Attributes:
        stages: Dict mapping stage ID to list of module names

    Example:
        >>> mapping = StageMapping.from_dict(
        ...     {
        ...         0: ["embed_tokens", "layers.0:8"],
        ...         1: ["layers.8:16"],
        ...         2: ["layers.16:24"],
        ...         3: ["layers.24:32", "lm_head"],
        ...     }
        ... )
        >>> print(mapping.num_stages)
        4
    """

    stages: dict[int, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate stage mapping configuration."""
        if not self.stages:
            raise ConfigurationError(
                "StageMapping must have at least one stage",
                {"num_stages": 0},
            )

        stage_ids = sorted(self.stages.keys())
        expected = list(range(len(stage_ids)))
        if stage_ids != expected:
            raise ConfigurationError(
                f"Stage IDs must be contiguous from 0: got {stage_ids}, expected {expected}",
                {"stage_ids": stage_ids, "expected": expected},
            )

        for stage_id, modules in self.stages.items():
            if not modules:
                raise ConfigurationError(
                    f"Stage {stage_id} has no modules assigned",
                    {"stage_id": stage_id},
                )

    @classmethod
    def from_dict(cls, stages: dict[int, list[str]]) -> StageMapping:
        """Create StageMapping from a dict with range syntax support.

        Args:
            stages: Dict mapping stage ID to list of module names/patterns

        Returns:
            StageMapping instance

        Example:
            >>> StageMapping.from_dict(
            ...     {
            ...         0: ["embed", "layers.0:8"],
            ...         1: ["layers.8:16"],
            ...     }
            ... )
        """
        expanded = {}
        for stage_id, patterns in stages.items():
            expanded[stage_id] = tuple(_expand_patterns(patterns))
        return cls(stages=expanded)

    @classmethod
    def from_ranges(cls, stages: dict[int, list[str]]) -> StageMapping:
        """Alias for from_dict with range syntax support.

        Args:
            stages: Dict mapping stage ID to list of module names/patterns

        Returns:
            StageMapping instance
        """
        return cls.from_dict(stages)

    @classmethod
    def from_module_list(cls, stage_modules: list[list[str]]) -> StageMapping:
        """Create StageMapping from a list of module lists.

        Each inner list becomes a stage, with stage IDs assigned in order.

        Args:
            stage_modules: List where each element is a list of module names

        Returns:
            StageMapping instance

        Example:
            >>> StageMapping.from_module_list(
            ...     [
            ...         ["embed", "layer.0", "layer.1"],
            ...         ["layer.2", "layer.3", "head"],
            ...     ]
            ... )
        """
        stages = {}
        for i, modules in enumerate(stage_modules):
            stages[i] = tuple(_expand_patterns(modules))
        return cls(stages=stages)

    @property
    def num_stages(self) -> int:
        """Number of pipeline stages."""
        return len(self.stages)

    @property
    def all_modules(self) -> list[str]:
        """All module names across all stages in order."""
        result = []
        for stage_id in sorted(self.stages.keys()):
            result.extend(self.stages[stage_id])
        return result

    def get_stage_for_module(self, module_name: str) -> int | None:
        """Get stage ID for a given module name.

        Args:
            module_name: Name of the module

        Returns:
            Stage ID, or None if module not found
        """
        for stage_id, modules in self.stages.items():
            if module_name in modules:
                return stage_id
        return None

    def get_modules_for_stage(self, stage_id: int) -> tuple[str, ...]:
        """Get modules assigned to a specific stage.

        Args:
            stage_id: Pipeline stage ID

        Returns:
            Tuple of module names in this stage

        Raises:
            ConfigurationError: If stage_id is invalid
        """
        if stage_id not in self.stages:
            raise ConfigurationError(
                f"Invalid stage ID: {stage_id}",
                {"stage_id": stage_id, "valid_stages": list(self.stages.keys())},
            )
        return self.stages[stage_id]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stages": {str(k): list(v) for k, v in self.stages.items()},
            "num_stages": self.num_stages,
        }

    def validate_against_modules(
        self,
        model_modules: set[str],
    ) -> list[str]:
        """Validate that mapping covers all model modules.

        Args:
            model_modules: Set of module names from the model

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check all model modules are assigned
        assigned = set(self.all_modules)
        missing = model_modules - assigned
        if missing:
            errors.append(f"Modules not assigned to any stage: {sorted(missing)}")

        # Check for modules in mapping that don't exist
        extra = assigned - model_modules
        if extra:
            errors.append(f"Modules in mapping not found in model: {sorted(extra)}")

        # Check for duplicates
        seen: dict[str, int] = {}
        for stage_id, modules in self.stages.items():
            for module in modules:
                if module in seen:
                    errors.append(
                        f"Module '{module}' assigned to multiple stages: "
                        f"{seen[module]} and {stage_id}"
                    )
                seen[module] = stage_id

        return errors
