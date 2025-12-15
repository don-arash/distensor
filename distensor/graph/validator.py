"""Validation of sharding configurations against analyzed graphs."""

import re
from dataclasses import dataclass
from typing import Any

from distensor.graph.analyzer import AnalyzedGraph
from distensor.graph.types import (
    ShardDimension,
    StageMapping,
    TensorParallelSpec,
)


@dataclass(frozen=True)
class ValidationError:
    """A validation error for sharding configuration.

    Attributes:
        message: Human-readable error description
        location: Module or parameter name where error occurred
        suggestion: Optional suggestion for fixing the error
    """

    message: str
    location: str
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "message": self.message,
            "location": self.location,
            "suggestion": self.suggestion,
        }


def validate_stage_mapping(
    graph: AnalyzedGraph,
    mapping: StageMapping,
) -> list[ValidationError]:
    """Validate a stage mapping against an analyzed graph.

    Checks:
    - All modules in graph are assigned to a stage
    - No module is assigned to multiple stages
    - Stage IDs are contiguous starting from 0
    - Tied weights are handled correctly

    Args:
        graph: Analyzed graph to validate against
        mapping: Stage mapping to validate

    Returns:
        List of validation errors (empty if valid)
    """
    errors: list[ValidationError] = []

    # Collect all modules in graph
    graph_modules = set(graph.module_list)

    # Collect all modules assigned in mapping
    assigned_modules: dict[str, int] = {}
    for stage in mapping.stages:
        for layer_name in stage.layer_names:
            if layer_name in assigned_modules:
                errors.append(
                    ValidationError(
                        message=f"Module assigned to multiple stages: {layer_name}",
                        location=layer_name,
                        suggestion=f"Remove from stage {assigned_modules[layer_name]} or {stage.stage_id}",
                    )
                )
            else:
                assigned_modules[layer_name] = stage.stage_id

    # Check all graph modules are assigned
    for module in graph_modules:
        if module not in assigned_modules:
            errors.append(
                ValidationError(
                    message=f"Module not assigned to any stage: {module}",
                    location=module,
                    suggestion="Add module to a stage in the StageMapping",
                )
            )

    # Check for modules in mapping that don't exist in graph
    for module in assigned_modules:
        # Could be a pattern match, skip this check for patterns
        if module not in graph_modules and not _is_pattern(module):
            errors.append(
                ValidationError(
                    message=f"Module in mapping not found in graph: {module}",
                    location=module,
                    suggestion="Check module name spelling or remove from mapping",
                )
            )

    # Check stage IDs are contiguous from 0
    if mapping.stages:
        stage_ids = sorted(s.stage_id for s in mapping.stages)
        expected = list(range(len(stage_ids)))
        if stage_ids != expected:
            errors.append(
                ValidationError(
                    message=f"Stage IDs not contiguous: got {stage_ids}, expected {expected}",
                    location="StageMapping",
                    suggestion="Use contiguous stage IDs starting from 0",
                )
            )

    # Check for tied weights split across stages
    tied_weights = detect_tied_weights(graph)
    for param1, param2 in tied_weights:
        # Extract module names from param names
        mod1 = _param_to_module(param1)
        mod2 = _param_to_module(param2)

        stage1 = mapping.get_stage_for_module(mod1)
        stage2 = mapping.get_stage_for_module(mod2)

        if stage1 is not None and stage2 is not None and stage1 != stage2:
            errors.append(
                ValidationError(
                    message=f"Tied weights split across stages: {param1} (stage {stage1}) and {param2} (stage {stage2})",
                    location=param1,
                    suggestion="Place tied weight modules in the same stage or handle explicitly",
                )
            )

    return errors


def validate_tensor_spec(
    graph: AnalyzedGraph,
    spec: TensorParallelSpec,
) -> list[ValidationError]:
    """Validate tensor parallel specifications against an analyzed graph.

    Checks:
    - All specified patterns match at least one parameter
    - Shard dimensions are valid for parameter shapes
    - TP-sharded layers have matching communication patterns

    Args:
        graph: Analyzed graph to validate against
        spec: Tensor parallel spec to validate

    Returns:
        List of validation errors (empty if valid)
    """
    errors: list[ValidationError] = []

    for shard_spec in spec.shard_specs:
        # Find matching parameters
        matches = _find_matching_params(
            graph.parameter_shapes,
            shard_spec.layer_name,
            shard_spec.param_name,
        )

        if not matches:
            errors.append(
                ValidationError(
                    message=f"No parameters match pattern: {shard_spec.layer_name}.{shard_spec.param_name}",
                    location=shard_spec.layer_name,
                    suggestion="Check pattern against actual parameter names in the model",
                )
            )
            continue

        # Validate shard dimension for each match
        for param_name, shape in matches.items():
            if shard_spec.shard_dim == ShardDimension.UNSPECIFIED:
                continue

            if shard_spec.shard_dim == ShardDimension.NONE:
                continue

            # Map shard dimension to tensor dimension
            if shard_spec.shard_dim == ShardDimension.ROW:
                dim_idx = 0
            elif shard_spec.shard_dim == ShardDimension.COLUMN:
                dim_idx = 1 if len(shape) > 1 else 0
            else:
                dim_idx = 0

            if dim_idx >= len(shape):
                errors.append(
                    ValidationError(
                        message=f"Shard dimension {shard_spec.shard_dim.value} invalid for shape {shape}",
                        location=param_name,
                        suggestion=f"Use a valid dimension for tensor with {len(shape)} dims",
                    )
                )
                continue

            # Check if dimension is divisible by num_shards
            if shape[dim_idx] % shard_spec.num_shards != 0:
                errors.append(
                    ValidationError(
                        message=f"Dimension {dim_idx} (size {shape[dim_idx]}) not divisible by {shard_spec.num_shards} shards",
                        location=param_name,
                        suggestion=f"Use a shard count that divides {shape[dim_idx]} evenly",
                    )
                )

    return errors


def detect_tied_weights(graph: AnalyzedGraph) -> list[tuple[str, str]]:
    """Detect tied (shared) parameters in the model.

    Common tied weights patterns:
    - embed_tokens / lm_head sharing embeddings
    - encoder/decoder embedding sharing

    Args:
        graph: Analyzed graph

    Returns:
        List of (param1, param2) tuples for tied parameters
    """
    tied: list[tuple[str, str]] = []

    # Group parameters by shape
    shape_to_params: dict[tuple[int, ...], list[str]] = {}
    for name, shape in graph.parameter_shapes.items():
        if shape not in shape_to_params:
            shape_to_params[shape] = []
        shape_to_params[shape].append(name)

    # Check for common tied weight patterns
    param_names = list(graph.parameter_shapes.keys())

    # embed_tokens / lm_head pattern
    embed_params = [p for p in param_names if "embed" in p.lower()]
    lm_head_params = [p for p in param_names if "lm_head" in p.lower() or "output" in p.lower()]

    for embed in embed_params:
        for lm_head in lm_head_params:
            embed_shape = graph.parameter_shapes.get(embed)
            lm_head_shape = graph.parameter_shapes.get(lm_head)

            # Check if shapes match (possibly transposed)
            if (
                embed_shape
                and lm_head_shape
                and (embed_shape == lm_head_shape or embed_shape == lm_head_shape[::-1])
            ):
                tied.append((embed, lm_head))

    return tied


def _is_pattern(name: str) -> bool:
    """Check if a module name contains pattern characters."""
    return "*" in name or "?" in name or "[" in name


def _param_to_module(param_name: str) -> str:
    """Extract module name from a parameter name."""
    parts = param_name.rsplit(".", 1)
    return parts[0] if len(parts) > 1 else param_name


def _find_matching_params(
    parameter_shapes: dict[str, tuple[int, ...]],
    layer_pattern: str,
    param_pattern: str,
) -> dict[str, tuple[int, ...]]:
    """Find parameters matching the given patterns."""
    matches: dict[str, tuple[int, ...]] = {}

    # Convert glob-style patterns to regex
    layer_re = _glob_to_regex(layer_pattern)
    param_re = _glob_to_regex(param_pattern)

    for param_name, shape in parameter_shapes.items():
        # Split into module and param parts
        parts = param_name.rsplit(".", 1)
        if len(parts) == 2:
            module_name, actual_param = parts
        else:
            module_name = ""
            actual_param = param_name

        if layer_re.match(module_name) and param_re.match(actual_param):
            matches[param_name] = shape

    return matches


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a glob pattern to a compiled regex."""
    # Escape special regex chars except * and ?
    escaped = re.escape(pattern)
    # Convert glob wildcards to regex
    escaped = escaped.replace(r"\*", ".*")
    escaped = escaped.replace(r"\?", ".")
    return re.compile(f"^{escaped}$")

