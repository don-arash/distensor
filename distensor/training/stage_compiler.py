"""StageCompiler: trace the full model and partition the FX graph by stage.

The compiler traces the source model into a single FX GraphModule, assigns
each node to a pipeline stage based on the user's :class:`StageMapping`,
then materializes one sub-GraphModule per stage. Crucially this preserves
*parent-level* operations (e.g. ``F.relu(layer(x))``, residuals, anything
that lives in the source model's ``forward()`` between calls to its
children) — those nodes are assigned to whichever stage produced their
input and travel with it.

After partitioning, each stage's sub-GraphModule is:

1. Deep-copied per TP rank.
2. Sharded in place by :func:`apply_tp_sharding` (using identity target
   translation, since call_module targets are still in user-facing
   parameter-name space at this point).
3. Flattened so every referenced submodule sits at the GraphModule root
   under a sanitized name — the shape ``fx_serde`` knows how to round-trip.
4. Serialized to bytes for the worker.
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
from distensor.graph.tp_transform import apply_tp_sharding
from distensor.graph.tracer import trace_model

if TYPE_CHECKING:
    from distensor.nn.sharding import ShardingSpec
    from distensor.nn.sharding.stage_mapping import StageMapping

logger = logging.getLogger(__name__)


def _sanitize(name: str) -> str:
    """Replace dots with double underscores for valid Python attribute names."""
    return name.replace(".", "__")


def _identity_translator(target: str) -> str:
    """Identity target translator used by ``apply_tp_sharding``.

    After graph partitioning the call_module targets are still in
    user-facing module-path notation (``embed``, ``layers.0``, ...), so the
    user's ``ShardingSpec`` keys (``layers.0.weight``) match directly without
    needing the legacy ``stage_children``-prefix translation.
    """
    return target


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


class StageCompiler:
    """Trace the full model and compile each pipeline stage independently.

    Args:
        model: The full source model.
        stage_mapping: Pipeline stage assignments (module names per stage).
        tp_spec: Optional TP sharding spec, written in source-model parameter
            names.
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

        # Validate that listed modules exist and aren't bare containers.
        module_dict = dict(model.named_modules())
        for stage_id, names in stage_mapping.stages.items():
            for name in names:
                mod = module_dict.get(name)
                if mod is None:
                    raise ValueError(
                        f"Stage {stage_id} references module {name!r} which is "
                        f"not present in model {type(model).__name__}"
                    )
                if isinstance(mod, (nn.ModuleList, nn.ModuleDict)):
                    raise ValueError(
                        f"Stage {stage_id} references container module {name!r}"
                        f" of type {type(mod).__name__}; list its children "
                        f"explicitly (e.g. {name!r}.0, {name!r}.1, ...)."
                    )

        # Trace once. The graph is shared across compile_stage calls; per-rank
        # mutation happens on deep copies of per-stage subgraphs.
        self._traced: fx.GraphModule = trace_model(model)
        assert not _has_cached_shapes(self._traced), (
            "Source GraphModule has cached tensor metadata from a prior "
            "forward pass; deepcopy is unsafe. Re-trace before compiling."
        )
        self._node_stage: dict[fx.Node, int] = self._assign_stages()

    # ------------------------------------------------------------------
    # Stage assignment
    # ------------------------------------------------------------------

    def _assign_stages(self) -> dict[fx.Node, int]:
        """Walk the traced graph and label every node with its owning stage.

        Rules:
        - ``placeholder`` → stage 0 (model inputs).
        - ``call_module`` → the stage that owns the deepest user-listed
          ancestor of the target. ``layers.0.q_proj`` matches ``layers.0``
          if the user listed ``layers.0`` rather than the leaf.
        - ``call_function`` / ``call_method`` → the **maximum** stage among
          their input nodes (so a ReLU after a stage-1 call_module belongs to
          stage 1, not stage 0). Falls back to stage 0 if no input is yet
          assigned (rare; only for nodes that depend solely on placeholders).
        - ``get_attr`` → the **minimum** stage among its consumers (parameters
          live with whoever uses them; min ensures stage 0 wins ties so the
          attribute travels with the earliest forward pass that needs it).
        - ``output`` → the highest-numbered stage.
        """
        name_to_stage: dict[str, int] = {}
        for stage_id, names in self._stage_mapping.stages.items():
            for name in names:
                name_to_stage[name] = stage_id
        max_stage = max(self._stage_mapping.stages.keys())

        node_stage: dict[fx.Node, int] = {}
        deferred_get_attrs: list[fx.Node] = []

        for node in self._traced.graph.nodes:
            if node.op == "placeholder":
                node_stage[node] = 0
            elif node.op == "call_module":
                target = str(node.target)
                stage_id = self._owning_stage(target, name_to_stage)
                if stage_id is None:
                    raise ValueError(
                        f"call_module target {target!r} is not covered by any "
                        f"stage in the StageMapping (known stages: "
                        f"{sorted(name_to_stage.keys())})"
                    )
                node_stage[node] = stage_id
            elif node.op == "get_attr":
                deferred_get_attrs.append(node)
            elif node.op == "output":
                node_stage[node] = max_stage
            else:  # call_function, call_method
                stages = [
                    node_stage[i]
                    for i in node.all_input_nodes
                    if i in node_stage
                ]
                node_stage[node] = max(stages) if stages else 0

        # Second pass: get_attr inherits from its consumers (min so it lands
        # in the earliest stage that needs it).
        for node in deferred_get_attrs:
            user_stages = [
                node_stage[u] for u in node.users if u in node_stage
            ]
            node_stage[node] = min(user_stages) if user_stages else 0

        return node_stage

    @staticmethod
    def _owning_stage(target: str, name_to_stage: dict[str, int]) -> int | None:
        """Return the stage owning ``target``, walking up the dotted path."""
        parts = target.split(".")
        for i in range(len(parts), 0, -1):
            prefix = ".".join(parts[:i])
            if prefix in name_to_stage:
                return name_to_stage[prefix]
        return None

    # ------------------------------------------------------------------
    # Per-stage compilation
    # ------------------------------------------------------------------

    def compile_stage(self, stage_id: int) -> dict[int, CompiledStage]:
        """Compile one pipeline stage for every TP rank.

        Returns:
            Mapping ``{tp_rank: CompiledStage}``.
        """
        stage_gm = self._build_stage_graph_module(stage_id)
        module_names = tuple(self._stage_mapping.get_modules_for_stage(stage_id))

        results: dict[int, CompiledStage] = {}
        for tp_rank in range(self._tp_degree):
            if self._tp_degree == 1:
                rank_gm = stage_gm
            else:
                rank_gm = copy.deepcopy(stage_gm)
                if self._tp_spec is not None:
                    apply_tp_sharding(
                        rank_gm,
                        self._tp_spec,
                        tp_rank=tp_rank,
                        tp_degree=self._tp_degree,
                        target_to_param_name=_identity_translator,
                    )

            flat_gm = _flatten_graph_module(rank_gm)
            payload = serialize_stage_as_fx(flat_gm)
            buf = io.BytesIO()
            torch.save(payload, buf)
            results[tp_rank] = CompiledStage(
                stage_id=stage_id,
                tp_rank=tp_rank,
                blob=buf.getvalue(),
                module_names=module_names,
                param_count=sum(p.numel() for p in flat_gm.parameters()),
            )
        return results

    def _build_stage_graph_module(self, stage_id: int) -> fx.GraphModule:
        """Materialize a sub-GraphModule containing only this stage's nodes.

        The new graph:
        - Takes the model's original placeholders if ``stage_id == 0``.
        - Otherwise takes one placeholder per boundary tensor flowing in from
          earlier stages.
        - Reproduces every node assigned to this stage in topological order.
        - Outputs the original output node's args if this is the last stage,
          otherwise outputs the boundary tensors flowing to later stages.

        The new GraphModule's root is still the full traced module — the
        flatten pass run later prunes it down to just the modules / params
        this stage actually references.
        """
        if stage_id not in self._stage_mapping.stages:
            raise ValueError(f"Unknown stage_id {stage_id}")

        max_stage = max(self._stage_mapping.stages.keys())
        stage_nodes = [
            n for n in self._traced.graph.nodes if self._node_stage.get(n) == stage_id
        ]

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

        # 1. Placeholders
        if stage_id == 0:
            for n in self._traced.graph.nodes:
                if n.op == "placeholder":
                    node_map[n] = new_graph.placeholder(str(n.target))
        else:
            external_inputs: list[fx.Node] = []
            seen: set[int] = set()
            for sn in stage_nodes:
                for inp in sn.all_input_nodes:
                    inp_stage = self._node_stage.get(inp)
                    if (
                        inp_stage is not None
                        and inp_stage < stage_id
                        and id(inp) not in seen
                    ):
                        external_inputs.append(inp)
                        seen.add(id(inp))
            for inp in external_inputs:
                ph_name = f"input_{inp.name}"
                node_map[inp] = new_graph.placeholder(ph_name)

        # 2. Stage nodes (in original topological order). Placeholders and
        # outputs are handled in steps 1/3 — skip them here.
        for n in stage_nodes:
            if n.op in ("placeholder", "output"):
                continue
            if n.op == "call_module":
                new_node = new_graph.call_module(
                    n.target, args=remap(n.args), kwargs=remap(n.kwargs)
                )
            elif n.op == "call_function":
                new_node = new_graph.call_function(
                    n.target, args=remap(n.args), kwargs=remap(n.kwargs)
                )
            elif n.op == "call_method":
                new_node = new_graph.call_method(
                    n.target, args=remap(n.args), kwargs=remap(n.kwargs)
                )
            elif n.op == "get_attr":
                new_node = new_graph.get_attr(n.target)
            else:
                raise ValueError(f"Unsupported FX node op {n.op!r}")
            new_node.name = n.name
            node_map[n] = new_node

        # 3. Outputs
        if stage_id == max_stage:
            orig_output = next(
                n for n in self._traced.graph.nodes if n.op == "output"
            )
            new_graph.output(remap(orig_output.args[0]))
        else:
            external_outputs: list[fx.Node] = []
            seen_out: set[int] = set()
            for sn in stage_nodes:
                for user in sn.users:
                    user_stage = self._node_stage.get(user)
                    if (
                        user_stage is not None
                        and user_stage > stage_id
                        and id(sn) not in seen_out
                    ):
                        external_outputs.append(sn)
                        seen_out.add(id(sn))
                        break
            if not external_outputs:
                raise ValueError(
                    f"Stage {stage_id} produces no values consumed by later stages"
                )
            if len(external_outputs) == 1:
                new_graph.output(node_map[external_outputs[0]])
            else:
                new_graph.output(tuple(node_map[o] for o in external_outputs))

        new_graph.lint()
        return fx.GraphModule(self._traced, new_graph)


# ---------------------------------------------------------------------------
# Graph flattening
# ---------------------------------------------------------------------------


def _flatten_graph_module(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``gm`` so every referenced submodule sits at the flat root.

    After ``fx.symbolic_trace`` (or after partitioning a traced model), the
    GraphModule preserves the original module hierarchy: ``call_module``
    targets look like ``layers.0.q_proj``. ``fx_serde`` only round-trips
    children whose **type** is in the module registry, and it serializes via
    ``named_children()`` — i.e. it expects a flat root of registered leaves.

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
