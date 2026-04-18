"""Gradient compression techniques for bandwidth reduction.

Provides compression strategies to reduce communication overhead in
distributed training while maintaining acceptable accuracy.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch

from distensor.primitives.base import AllReduceOp, CollectiveContext, ReduceOp


@dataclass
class CompressedTensor:
    """Container for compressed tensor data.

    Attributes:
        data: Compressed tensor data (values, indices, or quantized)
        metadata: Compression metadata needed for decompression
        original_shape: Shape of the original tensor
        original_dtype: Data type of the original tensor
        compression_ratio: Achieved compression ratio
    """

    data: torch.Tensor
    metadata: dict[str, Any]
    original_shape: torch.Size
    original_dtype: torch.dtype
    compression_ratio: float = 1.0


class Compressor(ABC):
    """Abstract base class for gradient compressors.

    Compressors reduce tensor size for transmission, then decompress
    on the receiving end. They may maintain error feedback state.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this compressor."""

    @abstractmethod
    def compress(self, tensor: torch.Tensor) -> CompressedTensor:
        """Compress a tensor.

        Args:
            tensor: Input tensor to compress

        Returns:
            Compressed tensor container
        """

    @abstractmethod
    def decompress(self, compressed: CompressedTensor) -> torch.Tensor:
        """Decompress a compressed tensor.

        Args:
            compressed: Compressed tensor container

        Returns:
            Decompressed tensor (may not exactly match original)
        """

    def reset_state(self) -> None:  # noqa: B027
        """Reset any internal state (e.g., error feedback buffers)."""


class TopKCompressor(Compressor):
    """Top-K sparsification compressor.

    Keeps only the top K% of gradients by magnitude, with error feedback
    to accumulate unselected gradients for future iterations.

    Attributes:
        ratio: Fraction of values to keep (0.0 to 1.0)
        error_feedback: Whether to use error feedback
    """

    def __init__(self, ratio: float = 0.01, error_feedback: bool = True) -> None:
        """Initialize TopK compressor.

        Args:
            ratio: Fraction of values to keep (e.g., 0.01 for top 1%)
            error_feedback: Whether to accumulate compression error
        """
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"ratio must be in (0, 1], got {ratio}")
        self.ratio = ratio
        self.error_feedback = error_feedback
        self._error_buffer: torch.Tensor | None = None

    @property
    def name(self) -> str:
        return f"topk_{self.ratio}"

    def compress(self, tensor: torch.Tensor) -> CompressedTensor:
        flat = tensor.flatten()

        # Apply error feedback
        if self.error_feedback and self._error_buffer is not None:  # noqa: SIM102
            if self._error_buffer.shape == flat.shape:
                flat = flat + self._error_buffer

        # Select top-k by magnitude
        k = max(1, int(flat.numel() * self.ratio))
        _, indices = torch.topk(flat.abs(), k)
        values = flat[indices]

        # Update error buffer with unselected values
        if self.error_feedback:
            mask = torch.zeros_like(flat)
            mask[indices] = 1.0
            self._error_buffer = flat * (1 - mask)

        compression_ratio = flat.numel() / (2 * k)  # values + indices

        return CompressedTensor(
            data=torch.stack([values, indices.float()]),
            metadata={"k": k},
            original_shape=tensor.shape,
            original_dtype=tensor.dtype,
            compression_ratio=compression_ratio,
        )

    def decompress(self, compressed: CompressedTensor) -> torch.Tensor:
        values = compressed.data[0]
        indices = compressed.data[1].long()

        flat = torch.zeros(
            compressed.original_shape.numel(),
            dtype=compressed.original_dtype,
            device=values.device,
        )
        flat[indices] = values

        return flat.reshape(compressed.original_shape)

    def reset_state(self) -> None:
        self._error_buffer = None


class RandomKCompressor(Compressor):
    """Random-K sparsification compressor.

    Randomly samples K% of gradients, providing an unbiased estimator
    with error feedback.
    """

    def __init__(self, ratio: float = 0.01, error_feedback: bool = True) -> None:
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"ratio must be in (0, 1], got {ratio}")
        self.ratio = ratio
        self.error_feedback = error_feedback
        self._error_buffer: torch.Tensor | None = None

    @property
    def name(self) -> str:
        return f"randomk_{self.ratio}"

    def compress(self, tensor: torch.Tensor) -> CompressedTensor:
        flat = tensor.flatten()

        if self.error_feedback and self._error_buffer is not None:  # noqa: SIM102
            if self._error_buffer.shape == flat.shape:
                flat = flat + self._error_buffer

        k = max(1, int(flat.numel() * self.ratio))
        indices = torch.randperm(flat.numel(), device=flat.device)[:k]
        values = flat[indices]

        # Scale values to maintain expected sum
        values = values / self.ratio

        if self.error_feedback:
            mask = torch.zeros_like(flat)
            mask[indices] = 1.0
            self._error_buffer = flat * (1 - mask)

        compression_ratio = flat.numel() / (2 * k)

        return CompressedTensor(
            data=torch.stack([values, indices.float()]),
            metadata={"k": k, "scale": self.ratio},
            original_shape=tensor.shape,
            original_dtype=tensor.dtype,
            compression_ratio=compression_ratio,
        )

    def decompress(self, compressed: CompressedTensor) -> torch.Tensor:
        values = compressed.data[0]
        indices = compressed.data[1].long()

        flat = torch.zeros(
            compressed.original_shape.numel(),
            dtype=compressed.original_dtype,
            device=values.device,
        )
        flat[indices] = values

        return flat.reshape(compressed.original_shape)

    def reset_state(self) -> None:
        self._error_buffer = None


class QuantizationCompressor(Compressor):
    """Quantization-based compressor.

    Reduces precision from fp32 to lower bit representations. **Stateless**
    — each ``compress()`` call derives scale and zero-point from the input
    tensor alone and carries no error-feedback buffer across calls. The
    base class ``reset_state()`` no-op is therefore correct as inherited;
    if state is ever added here (e.g. a running quantization-error
    accumulator), override ``reset_state()`` and add a regression test.
    """

    def __init__(self, bits: int = 8) -> None:
        """Initialize quantization compressor.

        Args:
            bits: Number of bits for quantization (8, 4, 2, or 1)
        """
        if bits not in (1, 2, 4, 8, 16):
            raise ValueError(f"bits must be 1, 2, 4, 8, or 16, got {bits}")
        self.bits = bits

    @property
    def name(self) -> str:
        return f"quantize_{self.bits}bit"

    def compress(self, tensor: torch.Tensor) -> CompressedTensor:
        # Store scale and zero point for reconstruction
        min_val = tensor.min()
        max_val = tensor.max()
        scale = (max_val - min_val) / (2**self.bits - 1)

        if scale == 0:
            scale = torch.tensor(1.0, device=tensor.device)

        # Quantize
        quantized = ((tensor - min_val) / scale).round()

        # Use appropriate dtype for storage
        quantized = quantized.to(torch.uint8) if self.bits <= 8 else quantized.to(torch.int16)

        compression_ratio = 32 / self.bits

        return CompressedTensor(
            data=quantized,
            metadata={"min_val": min_val.item(), "scale": scale.item()},
            original_shape=tensor.shape,
            original_dtype=tensor.dtype,
            compression_ratio=compression_ratio,
        )

    def decompress(self, compressed: CompressedTensor) -> torch.Tensor:
        min_val = compressed.metadata["min_val"]
        scale = compressed.metadata["scale"]

        dequantized = compressed.data.float() * scale + min_val
        return dequantized.to(compressed.original_dtype)


class OneBitCompressor(Compressor):
    """1-bit compression (sign-based).

    Extreme compression that only keeps the sign of each value.
    Requires scaling by mean magnitude for reconstruction.
    """

    def __init__(self, error_feedback: bool = True) -> None:
        self.error_feedback = error_feedback
        self._error_buffer: torch.Tensor | None = None

    @property
    def name(self) -> str:
        return "1bit"

    def compress(self, tensor: torch.Tensor) -> CompressedTensor:
        flat = tensor.flatten()

        if self.error_feedback and self._error_buffer is not None:  # noqa: SIM102
            if self._error_buffer.shape == flat.shape:
                flat = flat + self._error_buffer

        # Keep only sign
        signs = (flat >= 0).to(torch.uint8)
        mean_magnitude = flat.abs().mean()

        if self.error_feedback:
            reconstructed = torch.where(signs.bool(), mean_magnitude, -mean_magnitude)
            self._error_buffer = flat - reconstructed

        # Pack bits (8 values per byte)
        packed = self._pack_bits(signs)

        return CompressedTensor(
            data=packed,
            metadata={"mean_magnitude": mean_magnitude.item(), "numel": flat.numel()},
            original_shape=tensor.shape,
            original_dtype=tensor.dtype,
            compression_ratio=32.0,  # 32-bit float -> 1 bit
        )

    def decompress(self, compressed: CompressedTensor) -> torch.Tensor:
        mean_magnitude = compressed.metadata["mean_magnitude"]
        numel = compressed.metadata["numel"]

        signs = self._unpack_bits(compressed.data, numel)
        values = torch.where(signs.bool(), mean_magnitude, -mean_magnitude)

        return values.reshape(compressed.original_shape).to(compressed.original_dtype)

    def _pack_bits(self, signs: torch.Tensor) -> torch.Tensor:
        """Pack boolean tensor into bytes."""
        n = signs.numel()
        padded_n = (n + 7) // 8 * 8
        padded = torch.zeros(padded_n, dtype=torch.uint8, device=signs.device)
        padded[:n] = signs

        packed = padded.reshape(-1, 8)
        shifts = torch.arange(8, device=signs.device)
        result = (packed << shifts).sum(dim=1, dtype=torch.uint8)
        return result

    def _unpack_bits(self, packed: torch.Tensor, numel: int) -> torch.Tensor:
        """Unpack bytes into boolean tensor."""
        shifts = torch.arange(8, device=packed.device)
        unpacked = ((packed.unsqueeze(1) >> shifts) & 1).flatten()
        return unpacked[:numel]

    def reset_state(self) -> None:
        self._error_buffer = None


# Registry of available compressors
COMPRESSORS: dict[str, type[Compressor]] = {
    "topk": TopKCompressor,
    "randomk": RandomKCompressor,
    "quantize": QuantizationCompressor,
    "1bit": OneBitCompressor,
}


def create_compressor(name: str, **kwargs: Any) -> Compressor:
    """Create a compressor by name.

    Args:
        name: Compressor name (topk, randomk, quantize, 1bit)
        **kwargs: Compressor-specific parameters

    Returns:
        Configured compressor instance
    """
    if name not in COMPRESSORS:
        available = ", ".join(COMPRESSORS.keys())
        raise ValueError(f"Unknown compressor '{name}'. Available: {available}")

    return COMPRESSORS[name](**kwargs)


@dataclass
class CompressedAllReduceState:
    """State for compressed allreduce across iterations."""

    compressor: Compressor
    iteration: int = 0


class CompressedAllReduce(AllReduceOp):
    """AllReduce with gradient compression.

    Wraps an underlying allreduce algorithm and applies compression
    before transmission, decompression after receipt.
    """

    def __init__(
        self,
        base_allreduce: AllReduceOp,
        compressor: Compressor,
    ) -> None:
        """Initialize compressed allreduce.

        Args:
            base_allreduce: Underlying allreduce algorithm
            compressor: Compression strategy to use
        """
        super().__init__(base_allreduce.reduce_op)
        self.base_allreduce = base_allreduce
        self.compressor = compressor

    @property
    def name(self) -> str:
        return f"compressed_{self.base_allreduce.name}_{self.compressor.name}"

    @property
    def supports_compression(self) -> bool:
        return True

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute compressed allreduce.

        Args:
            tensor: Input tensor to reduce
            context: Collective context
            **kwargs: Additional parameters

        Returns:
            Reduced tensor
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        # In simulation mode with all_tensors, compress each and reduce
        all_tensors = kwargs.get("all_tensors")
        if all_tensors is not None:
            # Compress all tensors
            compressed_list = [self.compressor.compress(t) for t in all_tensors]
            # Decompress and reduce
            decompressed = [self.compressor.decompress(c) for c in compressed_list]
            return self._apply_reduce(decompressed)

        raise NotImplementedError(
            f"{self.name} distributed execution is not implemented in distensor.primitives. "
            "Provide `all_tensors` for single-process simulation, or use distensor.sync runtime collectives."
        )

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate time with compression overhead.

        Args:
            tensor_size_bytes: Original tensor size
            context: Collective context

        Returns:
            Estimated time in seconds
        """
        # Estimate compression ratio (use average for the compressor type)
        compression_ratio = self._estimated_compression_ratio()
        compressed_size = tensor_size_bytes / compression_ratio

        # Base allreduce time with compressed size
        base_time = self.base_allreduce.estimate_time(int(compressed_size), context)

        # Add compression/decompression overhead (rough estimate)
        overhead_per_mb = 0.001  # 1ms per MB
        overhead = (
            (tensor_size_bytes / (1024 * 1024)) * overhead_per_mb * 2
        )  # compress + decompress

        return base_time + overhead

    def _estimated_compression_ratio(self) -> float:
        """Get estimated compression ratio for the compressor."""
        name = self.compressor.name
        if "topk" in name or "randomk" in name:
            # Extract ratio from name if possible
            try:
                ratio = float(name.split("_")[1])
                return 1.0 / ratio / 2  # values + indices overhead
            except (IndexError, ValueError):
                return 10.0  # Default 10x compression
        if "1bit" in name:
            return 32.0
        if "quantize" in name:
            try:
                bits = int(name.split("_")[1].replace("bit", ""))
                return 32.0 / bits
            except (IndexError, ValueError):
                return 4.0
        return 2.0  # Conservative default


def create_compressed_allreduce(
    algorithm: str = "ring",
    compressor: str = "topk",
    reduce_op: ReduceOp = ReduceOp.SUM,
    **kwargs: Any,
) -> CompressedAllReduce:
    """Create a compressed allreduce operation.

    Args:
        algorithm: Base allreduce algorithm name
        compressor: Compression strategy name
        reduce_op: Reduction operation
        **kwargs: Parameters for both algorithm and compressor

    Returns:
        Configured compressed allreduce
    """
    from distensor.primitives.allreduce import create_allreduce

    # Extract compressor-specific kwargs
    compressor_kwargs = {}
    if compressor == "topk" or compressor == "randomk":
        compressor_kwargs["ratio"] = kwargs.pop("compression_ratio", 0.01)
        compressor_kwargs["error_feedback"] = kwargs.pop("error_feedback", True)
    elif compressor == "quantize":
        compressor_kwargs["bits"] = kwargs.pop("bits", 8)
    elif compressor == "1bit":
        compressor_kwargs["error_feedback"] = kwargs.pop("error_feedback", True)

    base_ar = create_allreduce(algorithm, reduce_op, **kwargs)
    comp = create_compressor(compressor, **compressor_kwargs)

    return CompressedAllReduce(base_ar, comp)
