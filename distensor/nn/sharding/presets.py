"""Model sharding presets for TensorParallelSpec.

Provides ready-made TP sharding patterns for common architectures and a helper
to build a TensorParallelSpec from a model_type.
"""

from __future__ import annotations

from distensor.nn.sharding.tensor_spec import Replicate, Shard, TensorParallelSpec

# Patterns use the glob semantics from TensorParallelSpec (_glob_to_regex):
# - "." separates path components
# - "*" matches a single component (no dots)

MODEL_PATTERNS: dict[str, dict[str, Shard | Replicate]] = {
    "llama": {
        # Attention projections
        "layers.*.self_attn.q_proj.weight": Shard(dim=0),  # row-parallel
        "layers.*.self_attn.k_proj.weight": Shard(dim=0),
        "layers.*.self_attn.v_proj.weight": Shard(dim=0),
        "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # column-parallel
        # MLP projections
        "layers.*.mlp.gate_proj.weight": Shard(dim=0),
        "layers.*.mlp.up_proj.weight": Shard(dim=0),
        "layers.*.mlp.down_proj.weight": Shard(dim=1),
        # Norms / embeddings
        "layers.*.input_layernorm.weight": Replicate(),
        "layers.*.post_attention_layernorm.weight": Replicate(),
        "embed_tokens.weight": Replicate(),
        "lm_head.weight": Shard(dim=0),
        "*.norm.weight": Replicate(),
    },
    "mistral": {
        # Same as LLaMA
        "layers.*.self_attn.q_proj.weight": Shard(dim=0),
        "layers.*.self_attn.k_proj.weight": Shard(dim=0),
        "layers.*.self_attn.v_proj.weight": Shard(dim=0),
        "layers.*.self_attn.o_proj.weight": Shard(dim=1),
        "layers.*.mlp.gate_proj.weight": Shard(dim=0),
        "layers.*.mlp.up_proj.weight": Shard(dim=0),
        "layers.*.mlp.down_proj.weight": Shard(dim=1),
        "layers.*.input_layernorm.weight": Replicate(),
        "layers.*.post_attention_layernorm.weight": Replicate(),
        "embed_tokens.weight": Replicate(),
        "lm_head.weight": Shard(dim=0),
        "*.norm.weight": Replicate(),
    },
    "gpt2": {
        # Attention (combined QKV is typically a single Linear)
        "layers.*.attn.c_attn.weight": Shard(dim=0),
        "layers.*.attn.c_proj.weight": Shard(dim=1),
        # MLP
        "layers.*.mlp.c_fc.weight": Shard(dim=0),
        "layers.*.mlp.c_proj.weight": Shard(dim=1),
        # Norms / embeddings
        "layers.*.ln_*.weight": Replicate(),
        "layers.*.ln_f.weight": Replicate(),
        "wte.weight": Replicate(),
        "wpe.weight": Replicate(),
        "*.bias": Replicate(),
    },
    "falcon": {
        "layers.*.self_attention.query_key_value.weight": Shard(dim=0),
        "layers.*.self_attention.dense.weight": Shard(dim=1),
        "layers.*.mlp.dense_h_to_4h.weight": Shard(dim=0),
        "layers.*.mlp.dense_4h_to_h.weight": Shard(dim=1),
        "layers.*.input_layernorm.weight": Replicate(),
        "layers.*.ln_attn.weight": Replicate(),
        "layers.*.ln_mlp.weight": Replicate(),
        "word_embeddings.weight": Replicate(),
        "lm_head.weight": Shard(dim=0),
    },
    "phi": {
        "layers.*.self_attn.q_proj.weight": Shard(dim=0),
        "layers.*.self_attn.k_proj.weight": Shard(dim=0),
        "layers.*.self_attn.v_proj.weight": Shard(dim=0),
        "layers.*.self_attn.dense.weight": Shard(dim=1),
        "layers.*.mlp.fc1.weight": Shard(dim=0),
        "layers.*.mlp.fc2.weight": Shard(dim=1),
        "layers.*.input_layernorm.weight": Replicate(),
        "embed_tokens.weight": Replicate(),
        "lm_head.weight": Shard(dim=0),
    },
}


def build_tp_spec(model_type: str) -> TensorParallelSpec:
    """Build a TensorParallelSpec from a known model_type.

    Args:
        model_type: Architecture key (llama, mistral, gpt2, falcon, phi).

    Returns:
        TensorParallelSpec

    Raises:
        ValueError: If model_type is unknown.
    """
    key = model_type.lower()
    if key not in MODEL_PATTERNS:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Available: {sorted(MODEL_PATTERNS)}"
        )
    return TensorParallelSpec(specs=dict(MODEL_PATTERNS[key]))

