"""Registry of serializable nn.Module types for shard distribution.

Maps PyTorch module types to their constructor parameters so that
workers can reconstruct module structures from layer specs without
pickling or arbitrary code execution.

Used by:
- ``distensor.training.shard_loader._serialize_module()`` (trainer side)
- ``distensor.node.shard._reconstruct_sequential()`` (worker side)
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------
#
# Stateful modules (Linear, Embedding, *Norm, Conv*) carry parameters whose
# dtype must survive the round trip through ``extract_layer_spec`` →
# ``torch.save`` → ``reconstruct_layer``. Previously the extractors dropped
# the dtype and the builders called the module constructor with its default
# dtype (fp32), which meant loading a bf16 checkpoint silently cast weights
# back up to fp32.
#
# Fix: every extractor for a stateful module records the first-parameter
# dtype as a short string key (e.g. ``"bfloat16"``), and every builder for
# the same module type calls ``_apply_dtype`` post-construction to cast the
# fresh module to the recorded dtype. Specs from older checkpoints that
# lack the ``"dtype"`` key fall through to the module's default dtype, so
# the change is fully backwards-compatible.


def _dtype_to_str(dt: torch.dtype) -> str:
    """Serialize a torch dtype as the short attribute name (e.g. ``bfloat16``)."""
    return str(dt).removeprefix("torch.")


def _param_dtype(module: nn.Module) -> str | None:
    """Return the dtype of the first parameter as a short string, or None.

    ``None`` means the module has no parameters, which is the case for
    activations and regularization layers — those don't need dtype
    preservation.
    """
    for p in module.parameters(recurse=False):
        return _dtype_to_str(p.dtype)
    return None


def _apply_dtype(module: nn.Module, dtype_str: str | None) -> nn.Module:
    """Cast ``module`` to the dtype recorded in ``dtype_str`` if any.

    Unknown or missing dtype strings are no-ops so old specs still work.
    """
    if dtype_str is None:
        return module
    dtype = getattr(torch, dtype_str, None)
    if not isinstance(dtype, torch.dtype):
        logger.warning(
            "module_registry: unknown dtype %r in spec; leaving module at default dtype",
            dtype_str,
        )
        return module
    return module.to(dtype=dtype)


def _extract_linear(m: nn.Linear) -> dict[str, Any]:
    return {
        "in_features": m.in_features,
        "out_features": m.out_features,
        "bias": m.bias is not None,
        "dtype": _param_dtype(m),
    }


def _build_linear(s: dict[str, Any]) -> nn.Module:
    m = nn.Linear(s["in_features"], s["out_features"], bias=s.get("bias", True))
    return _apply_dtype(m, s.get("dtype"))


def _extract_embedding(m: nn.Embedding) -> dict[str, Any]:
    return {
        "num_embeddings": m.num_embeddings,
        "embedding_dim": m.embedding_dim,
        "dtype": _param_dtype(m),
    }


def _build_embedding(s: dict[str, Any]) -> nn.Module:
    m = nn.Embedding(s["num_embeddings"], s["embedding_dim"])
    return _apply_dtype(m, s.get("dtype"))


def _extract_layernorm(m: nn.LayerNorm) -> dict[str, Any]:
    ns = list(m.normalized_shape) if isinstance(m.normalized_shape, tuple) else m.normalized_shape
    return {
        "normalized_shape": ns,
        "eps": m.eps,
        "elementwise_affine": m.elementwise_affine,
        "dtype": _param_dtype(m),
    }


def _build_layernorm(s: dict[str, Any]) -> nn.Module:
    m = nn.LayerNorm(
        s["normalized_shape"],
        eps=s.get("eps", 1e-5),
        elementwise_affine=s.get("elementwise_affine", True),
    )
    return _apply_dtype(m, s.get("dtype"))


def _extract_batchnorm1d(m: nn.BatchNorm1d) -> dict[str, Any]:
    return {
        "num_features": m.num_features,
        "eps": m.eps,
        "momentum": m.momentum,
        "affine": m.affine,
        "track_running_stats": m.track_running_stats,
        "dtype": _param_dtype(m),
    }


def _build_batchnorm1d(s: dict[str, Any]) -> nn.Module:
    m = nn.BatchNorm1d(
        s["num_features"],
        eps=s.get("eps", 1e-5),
        momentum=s.get("momentum", 0.1),
        affine=s.get("affine", True),
        track_running_stats=s.get("track_running_stats", True),
    )
    return _apply_dtype(m, s.get("dtype"))


def _extract_batchnorm2d(m: nn.BatchNorm2d) -> dict[str, Any]:
    return {
        "num_features": m.num_features,
        "eps": m.eps,
        "momentum": m.momentum,
        "affine": m.affine,
        "track_running_stats": m.track_running_stats,
        "dtype": _param_dtype(m),
    }


def _build_batchnorm2d(s: dict[str, Any]) -> nn.Module:
    m = nn.BatchNorm2d(
        s["num_features"],
        eps=s.get("eps", 1e-5),
        momentum=s.get("momentum", 0.1),
        affine=s.get("affine", True),
        track_running_stats=s.get("track_running_stats", True),
    )
    return _apply_dtype(m, s.get("dtype"))


def _extract_groupnorm(m: nn.GroupNorm) -> dict[str, Any]:
    return {
        "num_groups": m.num_groups,
        "num_channels": m.num_channels,
        "eps": m.eps,
        "affine": m.affine,
        "dtype": _param_dtype(m),
    }


def _build_groupnorm(s: dict[str, Any]) -> nn.Module:
    m = nn.GroupNorm(
        s["num_groups"],
        s["num_channels"],
        eps=s.get("eps", 1e-5),
        affine=s.get("affine", True),
    )
    return _apply_dtype(m, s.get("dtype"))


def _extract_rmsnorm(m: nn.Module) -> dict[str, Any]:
    ns = list(m.normalized_shape) if isinstance(m.normalized_shape, tuple) else m.normalized_shape
    return {"normalized_shape": ns, "eps": m.eps, "dtype": _param_dtype(m)}


def _build_rmsnorm(s: dict[str, Any]) -> nn.Module:
    m = nn.RMSNorm(s["normalized_shape"], eps=s.get("eps", 1e-6))
    return _apply_dtype(m, s.get("dtype"))


def _extract_relu(m: nn.ReLU) -> dict[str, Any]:
    return {"inplace": m.inplace}


def _build_relu(s: dict[str, Any]) -> nn.Module:
    return nn.ReLU(inplace=s.get("inplace", False))


def _extract_gelu(m: nn.GELU) -> dict[str, Any]:
    return {"approximate": m.approximate}


def _build_gelu(s: dict[str, Any]) -> nn.Module:
    return nn.GELU(approximate=s.get("approximate", "none"))


def _build_silu(_: dict[str, Any]) -> nn.Module:
    return nn.SiLU()


def _build_tanh(_: dict[str, Any]) -> nn.Module:
    return nn.Tanh()


def _build_sigmoid(_: dict[str, Any]) -> nn.Module:
    return nn.Sigmoid()


def _extract_leakyrelu(m: nn.LeakyReLU) -> dict[str, Any]:
    return {"negative_slope": m.negative_slope, "inplace": m.inplace}


def _build_leakyrelu(s: dict[str, Any]) -> nn.Module:
    return nn.LeakyReLU(
        negative_slope=s.get("negative_slope", 0.01), inplace=s.get("inplace", False)
    )


def _extract_elu(m: nn.ELU) -> dict[str, Any]:
    return {"alpha": m.alpha, "inplace": m.inplace}


def _build_elu(s: dict[str, Any]) -> nn.Module:
    return nn.ELU(alpha=s.get("alpha", 1.0), inplace=s.get("inplace", False))


def _extract_dropout(m: nn.Dropout) -> dict[str, Any]:
    return {"p": m.p, "inplace": m.inplace}


def _build_dropout(s: dict[str, Any]) -> nn.Module:
    return nn.Dropout(p=s.get("p", 0.5), inplace=s.get("inplace", False))


def _extract_softmax(m: nn.Softmax) -> dict[str, Any]:
    return {"dim": m.dim}


def _build_softmax(s: dict[str, Any]) -> nn.Module:
    return nn.Softmax(dim=s.get("dim"))


def _extract_conv1d(m: nn.Conv1d) -> dict[str, Any]:
    return {
        "in_channels": m.in_channels,
        "out_channels": m.out_channels,
        "kernel_size": list(m.kernel_size),
        "stride": list(m.stride),
        "padding": list(m.padding) if isinstance(m.padding, tuple) else m.padding,
        "dilation": list(m.dilation),
        "groups": m.groups,
        "bias": m.bias is not None,
        "padding_mode": m.padding_mode,
    }


def _build_conv1d(s: dict[str, Any]) -> nn.Module:
    return nn.Conv1d(
        s["in_channels"],
        s["out_channels"],
        s["kernel_size"],
        stride=s.get("stride", 1),
        padding=s.get("padding", 0),
        dilation=s.get("dilation", 1),
        groups=s.get("groups", 1),
        bias=s.get("bias", True),
        padding_mode=s.get("padding_mode", "zeros"),
    )


def _extract_conv2d(m: nn.Conv2d) -> dict[str, Any]:
    return {
        "in_channels": m.in_channels,
        "out_channels": m.out_channels,
        "kernel_size": list(m.kernel_size),
        "stride": list(m.stride),
        "padding": list(m.padding) if isinstance(m.padding, tuple) else m.padding,
        "dilation": list(m.dilation),
        "groups": m.groups,
        "bias": m.bias is not None,
        "padding_mode": m.padding_mode,
    }


def _build_conv2d(s: dict[str, Any]) -> nn.Module:
    return nn.Conv2d(
        s["in_channels"],
        s["out_channels"],
        s["kernel_size"],
        stride=s.get("stride", 1),
        padding=s.get("padding", 0),
        dilation=s.get("dilation", 1),
        groups=s.get("groups", 1),
        bias=s.get("bias", True),
        padding_mode=s.get("padding_mode", "zeros"),
    )


def _extract_flatten(m: nn.Flatten) -> dict[str, Any]:
    return {"start_dim": m.start_dim, "end_dim": m.end_dim}


def _build_flatten(s: dict[str, Any]) -> nn.Module:
    return nn.Flatten(start_dim=s.get("start_dim", 1), end_dim=s.get("end_dim", -1))


def _build_identity(_: dict[str, Any]) -> nn.Module:
    return nn.Identity()


_no_params: dict[str, Any] = {}


def _extract_none(_: nn.Module) -> dict[str, Any]:
    return _no_params


# ---------------------------------------------------------------------------
# Registry: type_name -> (extractor, builder)
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, tuple] = {
    "Linear": (_extract_linear, _build_linear),
    "Embedding": (_extract_embedding, _build_embedding),
    # Normalization
    "LayerNorm": (_extract_layernorm, _build_layernorm),
    "BatchNorm1d": (_extract_batchnorm1d, _build_batchnorm1d),
    "BatchNorm2d": (_extract_batchnorm2d, _build_batchnorm2d),
    "GroupNorm": (_extract_groupnorm, _build_groupnorm),
    # Activations (RMSNorm added below if torch >= 2.4)
    "ReLU": (_extract_relu, _build_relu),
    "GELU": (_extract_gelu, _build_gelu),
    "SiLU": (_extract_none, _build_silu),
    "Tanh": (_extract_none, _build_tanh),
    "Sigmoid": (_extract_none, _build_sigmoid),
    "LeakyReLU": (_extract_leakyrelu, _build_leakyrelu),
    "ELU": (_extract_elu, _build_elu),
    # Regularization
    "Dropout": (_extract_dropout, _build_dropout),
    # Misc
    "Softmax": (_extract_softmax, _build_softmax),
    "Flatten": (_extract_flatten, _build_flatten),
    "Identity": (_extract_none, _build_identity),
    # Convolutions
    "Conv1d": (_extract_conv1d, _build_conv1d),
    "Conv2d": (_extract_conv2d, _build_conv2d),
}

# nn.RMSNorm was added in torch 2.4.
if hasattr(nn, "RMSNorm"):
    _REGISTRY["RMSNorm"] = (_extract_rmsnorm, _build_rmsnorm)


def extract_layer_spec(name: str, module: nn.Module) -> dict[str, Any]:
    """Extract a serializable spec dict from a module.

    Args:
        name: Child name used in the parent module.
        module: The module to extract specs from.

    Returns:
        Spec dict with at least ``name`` and ``type`` keys.
        Known types include constructor parameters; unknown types
        only have ``name`` and ``type`` (reconstruction will fail
        with a clear error on the worker side).
    """
    type_name = type(module).__name__
    spec: dict[str, Any] = {"name": name, "type": type_name}
    entry = _REGISTRY.get(type_name)
    if entry is not None:
        extractor, _ = entry
        spec.update(extractor(module))
    else:
        logger.warning(
            "Module type %s is not in the registry — worker reconstruction will fail for layer %r",
            type_name,
            name,
        )
    return spec


def reconstruct_layer(spec: dict[str, Any]) -> nn.Module:
    """Reconstruct a module from a spec dict.

    Args:
        spec: Dict with ``type`` key and constructor parameters.

    Returns:
        Reconstructed nn.Module.

    Raises:
        ValueError: If the type is not in the registry.
    """
    type_name = spec.get("type", "")
    entry = _REGISTRY.get(type_name)
    if entry is None:
        raise ValueError(
            f"Cannot reconstruct module of type {type_name!r}. Supported types: {sorted(_REGISTRY)}"
        )
    _, builder = entry
    return builder(spec)


def is_registered(type_name: str) -> bool:
    """Check whether a type name is in the registry."""
    return type_name in _REGISTRY


def registered_types() -> list[str]:
    """Return sorted list of registered type names."""
    return sorted(_REGISTRY)
