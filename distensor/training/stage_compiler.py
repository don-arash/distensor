"""StageCompiler: extract pipeline stages and compile them into FX GraphModules.

Replaces the legacy leaf-flatten + ``layer_specs`` extraction path. The
compiler builds a thin ``_StageModule`` wrapper that preserves the source
model's block hierarchy, FX-traces it, then flattens the resulting graph so
every leaf submodule sits at the GraphModule root under a sanitized name. The
flat shape is what ``distensor.graph.fx_serde`` knows how to round-trip safely.

TP graph sharding is layered on top of this in Step 2 of the rework
(see ``plan/rework/shard-distribution-rework.md``). For now ``compile_stage``
rejects ``tp_degree > 1`` with a ``NotImplementedError``.
"""

from __future__ import annotations

import copy
import io
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.fx as fx
import torch.nn as nn

from distensor.graph.fx_serde import serialize_stage_as_fx
from distensor.graph.tp_transform import apply_tp_sharding, make_stage_target_to_param_name
from distensor.graph.tracer import trace_model

if TYPE_CHECKING:
    from distensor.nn.sharding import ShardingSpec
    from distensor.nn.sharding.stage_mapping import StageMapping

logger = logging.getLogger(__name__)


def _sanitize(name: str) -> str:
    """Replace dots with double underscores for valid Python attribute names.

    Step 2d replaces this with a proper bidirectional ``NameMap``. The double
    underscore is chosen to keep ``blocks.0.q_proj`` and ``blocks.0_q.proj``
    distinguishable.
    """
    return name.replace(".", "__")


@dataclass(frozen=True)
class CompiledStage:
    """A compiled pipeline stage ready to be shipped to a worker.

    Attributes:
        stage_id: Pipeline stage index.
        tp_rank: Tensor-parallel rank this artifact targets.
        blob: ``torch.save``-encoded payload from ``serialize_stage_as_fx``.
        module_names: Original (unsanitized) module names from the stage
            mapping. Carried for diagnostics and ``ShardMetadata``.
        param_count: Number of parameters in the compiled GraphModule.
    """

    stage_id: int
    tp_rank: int
    blob: bytes
    module_names: tuple[str, ...]
    param_count: int


class _StageModule(nn.Module):
    """Thin wrapper that chains stage children sequentially.

    Constraint: stage children must be call-compatible — the output of child
    ``N`` must be a valid input to child ``N+1``. This holds for the typical
    LLM layout (embed → blocks → norm → head) where every stage child consumes
    and produces ``[B, S, D]`` hidden states. Stages that need non-sequential
    composition must restructure the source model so the boundary lies on a
    sequential seam.
    """

    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        self.stage_children = nn.ModuleList(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for mod in self.stage_children:
            x = mod(x)
        return x


class StageCompiler:
    """Compiles pipeline stages into per-TP-rank FX GraphModules.

    Args:
        model: The full source model. Stage modules are looked up from this.
        stage_mapping: Pipeline stage assignments (module names per stage).
        tp_spec: Optional TP sharding spec. Step 2 wires this into a graph
            transform; until then ``tp_degree > 1`` is rejected.
        tp_degree: Tensor-parallel degree.
    """

    def __init__(
        self,
        model: nn.Module,
        stage_mapping: StageMapping,
        tp_spec: ShardingSpec | None,
        tp_degree: int,
    ) -> None:
        if tp_degree < 1:
            raise ValueError(f"tp_degree must be >= 1, got {tp_degree}")
        self._model = model
        self._stage_mapping = stage_mapping
        self._tp_spec = tp_spec
        self._tp_degree = tp_degree
        self._module_dict = dict(model.named_modules())

    def compile_stage(self, stage_id: int) -> dict[int, CompiledStage]:
        """Compile one pipeline stage for every TP rank.

        Returns:
            Mapping ``{tp_rank: CompiledStage}``.
        """
        stage_mod = self._build_stage_module(stage_id)
        traced = trace_model(stage_mod)

        # Safety guard: deepcopy of an FX GraphModule with cached tensor
        # metadata from a prior forward pass is the failure mode the rework
        # plan calls out. We trace fresh here, so this is trivially satisfied
        # — the assert is a tripwire for future changes.
        assert not _has_cached_shapes(traced), (
            "StageCompiler.compile_stage: source GraphModule has cached tensor "
            "metadata from a prior forward pass; deepcopy is unsafe. Re-trace "
            "before compiling."
        )

        module_names = tuple(self._stage_mapping.get_modules_for_stage(stage_id))
        target_to_param = make_stage_target_to_param_name(module_names)

        results: dict[int, CompiledStage] = {}
        for tp_rank in range(self._tp_degree):
            # Single-rank fast path: skip the deepcopy entirely. The traced
            # GraphModule shares submodule references with the source model,
            # but no in-place mutation happens when there is no TP sharding.
            if self._tp_degree == 1:
                rank_traced = traced
            else:
                rank_traced = copy.deepcopy(traced)
                if self._tp_spec is not None:
                    apply_tp_sharding(
                        rank_traced,
                        self._tp_spec,
                        tp_rank=tp_rank,
                        tp_degree=self._tp_degree,
                        target_to_param_name=target_to_param,
                    )

            rank_gm = _flatten_graph_module(rank_traced)
            payload = serialize_stage_as_fx(rank_gm)
            buf = io.BytesIO()
            torch.save(payload, buf)
            results[tp_rank] = CompiledStage(
                stage_id=stage_id,
                tp_rank=tp_rank,
                blob=buf.getvalue(),
                module_names=module_names,
                param_count=sum(p.numel() for p in rank_gm.parameters()),
            )
        return results

    def _build_stage_module(self, stage_id: int) -> _StageModule:
        """Extract the stage's children with their block hierarchy intact.

        Unlike the legacy ``_extract_stage_module``, this does **not** flatten
        each child to its leaves. A ``TransformerBlock`` is added to the
        wrapper as a single child; FX tracing later inlines its ``forward()``.
        """
        names = self._stage_mapping.get_modules_for_stage(stage_id)
        modules: list[nn.Module] = []
        for name in names:
            mod = self._module_dict.get(name)
            if mod is None:
                raise ValueError(
                    f"Stage {stage_id} references module {name!r} which is not "
                    f"present in model {type(self._model).__name__}"
                )
            modules.append(mod)
        return _StageModule(modules)


# ---------------------------------------------------------------------------
# Graph flattening
# ---------------------------------------------------------------------------


def _flatten_graph_module(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``gm`` so every referenced submodule sits at the flat root.

    After ``fx.symbolic_trace`` the GraphModule preserves the original module
    hierarchy: ``call_module`` targets look like ``stage_children.0.attn.q_proj``.
    ``fx_serde`` only round-trips children whose **type** is in the module
    registry, and it serializes via ``named_children()`` — i.e. it expects a
    flat root of registered leaves.

    This pass walks the graph, copies each referenced leaf submodule (and any
    ``get_attr`` parameters/buffers) onto a fresh root under a sanitized flat
    name, and rewrites node targets to match. The new GraphModule is
    semantically equivalent and ``fx_serde``-compatible.
    """
    new_root = nn.Module()
    used: dict[str, str] = {}

    def alloc(target: str) -> str:
        if target in used:
            return used[target]
        safe = _sanitize(target)
        if hasattr(new_root, safe):
            i = 1
            while hasattr(new_root, f"{safe}_{i}"):
                i += 1
            safe = f"{safe}_{i}"
        used[target] = safe
        return safe

    new_graph = fx.Graph()
    node_map: dict[fx.Node, fx.Node] = {}

    def remap(arg: Any) -> Any:
        if isinstance(arg, fx.Node):
            return node_map[arg]
        if isinstance(arg, tuple):
            return tuple(remap(a) for a in arg)
        if isinstance(arg, list):
            return [remap(a) for a in arg]
        if isinstance(arg, dict):
            return {k: remap(v) for k, v in arg.items()}
        return arg

    def fetch_attr(target: str) -> Any:
        obj: Any = gm
        for part in target.split("."):
            obj = getattr(obj, part)
        return obj

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            new_node = new_graph.placeholder(node.target)
        elif node.op == "call_module":
            submod = gm.get_submodule(node.target)
            safe = alloc(node.target)
            if safe not in dict(new_root.named_children()):
                new_root.add_module(safe, submod)
            new_node = new_graph.call_module(safe, args=remap(node.args), kwargs=remap(node.kwargs))
        elif node.op == "get_attr":
            obj = fetch_attr(node.target)
            safe = alloc(node.target)
            if not hasattr(new_root, safe):
                if isinstance(obj, nn.Parameter):
                    new_root.register_parameter(safe, obj)
                elif isinstance(obj, torch.Tensor):
                    new_root.register_buffer(safe, obj)
                else:
                    raise TypeError(
                        f"Unsupported get_attr target {node.target!r} of type "
                        f"{type(obj).__name__} during graph flattening"
                    )
            new_node = new_graph.get_attr(safe)
        elif node.op == "call_function":
            new_node = new_graph.call_function(
                node.target, args=remap(node.args), kwargs=remap(node.kwargs)
            )
        elif node.op == "call_method":
            new_node = new_graph.call_method(
                node.target, args=remap(node.args), kwargs=remap(node.kwargs)
            )
        elif node.op == "output":
            new_node = new_graph.output(remap(node.args[0]))
        else:
            raise ValueError(f"Unknown FX node op: {node.op!r}")

        new_node.name = node.name
        node_map[node] = new_node

    new_graph.lint()
    return fx.GraphModule(new_root, new_graph)


def _has_cached_shapes(gm: fx.GraphModule) -> bool:
    """Return True if any node carries ``tensor_meta`` from a prior forward."""
    return any("tensor_meta" in node.meta for node in gm.graph.nodes)
