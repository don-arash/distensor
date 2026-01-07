"""Graph analysis module for PyTorch FX model tracing and sharding validation."""

from distensor.graph.analyzer import AnalyzedGraph, GraphAnalyzer
from distensor.graph.estimator import (
    estimate_activation_flops,
    estimate_attention_flops,
    estimate_conv2d_flops,
    estimate_embedding_flops,
    estimate_linear_flops,
    estimate_matmul_flops,
    estimate_node_resources,
    estimate_norm_flops,
    estimate_tensor_memory,
    get_dtype_bytes,
)
from distensor.graph.node import NodeCategory, NodeInfo, classify_node
from distensor.graph.serialization import (
    partition_plan_from_proto,
    partition_plan_to_proto,
    stage_mapping_from_proto,
    stage_mapping_to_proto,
    tensor_parallel_spec_from_proto,
    tensor_parallel_spec_to_proto,
)
from distensor.graph.tracer import get_graph_signature, is_traceable, trace_model
from distensor.graph.types import (
    GatherMode,
    GraphTensorParallelSpec,
    PartitionPlan,
    ShardDimension,
    StageDefinition,
    StageMapping,
    TensorParallelSpec,
    TensorShardSpec,
    WorkerAssignment,
)
from distensor.graph.validator import (
    ValidationError,
    detect_tied_weights,
    validate_stage_mapping,
    validate_tensor_spec,
)
from distensor.graph.visualization import generate_graph_dot, generate_graph_mermaid

__all__ = [
    "AnalyzedGraph",
    "GatherMode",
    "GraphAnalyzer",
    "GraphTensorParallelSpec",
    "NodeCategory",
    "NodeInfo",
    "PartitionPlan",
    "ShardDimension",
    "StageDefinition",
    "StageMapping",
    "TensorParallelSpec",
    "TensorShardSpec",
    "ValidationError",
    "WorkerAssignment",
    "classify_node",
    "detect_tied_weights",
    "estimate_activation_flops",
    "estimate_attention_flops",
    "estimate_conv2d_flops",
    "estimate_embedding_flops",
    "estimate_linear_flops",
    "estimate_matmul_flops",
    "estimate_node_resources",
    "estimate_norm_flops",
    "estimate_tensor_memory",
    "generate_graph_dot",
    "generate_graph_mermaid",
    "get_dtype_bytes",
    "get_graph_signature",
    "is_traceable",
    "partition_plan_from_proto",
    "partition_plan_to_proto",
    "stage_mapping_from_proto",
    "stage_mapping_to_proto",
    "tensor_parallel_spec_from_proto",
    "tensor_parallel_spec_to_proto",
    "trace_model",
    "validate_stage_mapping",
    "validate_tensor_spec",
]
