"""Analytical VRAM estimator for open-weight transformer inference.

The model is a standard decoder-only transformer: resident weights, a KV cache
that grows linearly with context and batch, and an activation working set that
also grows linearly with context and batch. Every number is derived from
declared parameter counts and architecture fields; nothing is looked up at run
time and no wall clock is read.

GiB throughout means 1024**3 bytes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import VramError
from .models import OpenWeightProfile, VramEstimate

GIB = float(1024**3)

_BYTES_PER_PARAMETER = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}
_BYTES_PER_KV_ELEMENT = {"fp16": 2.0, "int8": 1.0}
_ACTIVATION_BYTES = 2.0
_ROUND_DIGITS = 6


@dataclass(frozen=True)
class ModelArchitecture:
    """Decoder-only architecture fields needed for a KV-cache estimate."""

    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int | None = None
    head_dim: int | None = None
    activation_multiplier: float = 1.0

    def resolved_kv_heads(self) -> int:
        return self.num_kv_heads if self.num_kv_heads is not None else self.num_attention_heads

    def resolved_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise VramError(f"{name} must be an integer, got {value!r}")
    if value <= 0:
        raise VramError(f"{name} must be positive, got {value}")
    return value


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VramError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise VramError(f"{name} must be a positive finite number, got {number}")
    return number


def _validate_architecture(architecture: ModelArchitecture) -> None:
    _positive_int(architecture.num_layers, "num_layers")
    _positive_int(architecture.hidden_size, "hidden_size")
    _positive_int(architecture.num_attention_heads, "num_attention_heads")
    if architecture.num_kv_heads is not None:
        _positive_int(architecture.num_kv_heads, "num_kv_heads")
    if architecture.head_dim is not None:
        _positive_int(architecture.head_dim, "head_dim")
    _positive_float(architecture.activation_multiplier, "activation_multiplier")
    if architecture.resolved_head_dim() < 1:
        raise VramError(
            "head_dim resolves below 1; set head_dim explicitly for this architecture"
        )


def _validate_quantization(quantization: str) -> float:
    try:
        return _BYTES_PER_PARAMETER[quantization]
    except KeyError:
        allowed = ", ".join(sorted(_BYTES_PER_PARAMETER))
        raise VramError(
            f"quantization must be one of {allowed}, got {quantization!r}"
        ) from None


def _kv_element_bytes(kv_quantization: str) -> float:
    try:
        return _BYTES_PER_KV_ELEMENT[kv_quantization]
    except KeyError:
        allowed = ", ".join(sorted(_BYTES_PER_KV_ELEMENT))
        raise VramError(
            f"kv_cache_quantization must be one of {allowed}, got {kv_quantization!r}"
        ) from None


def _weight_bytes(profile: OpenWeightProfile, bytes_per_parameter: float) -> float:
    if not profile.open_weights:
        raise VramError(
            f"model {profile.canonical_slug!r} has no open weights; self-hosting "
            "is not possible"
        )
    return _positive_float(
        profile.parameter_count_billions, "parameter_count_billions"
    ) * 1_000_000_000.0 * bytes_per_parameter


def kv_cache_bytes(
    architecture: ModelArchitecture,
    *,
    context_tokens: int,
    batch_size: int = 1,
    kv_cache_quantization: str = "fp16",
) -> float:
    """Bytes held by the key and value caches for one forward pass."""
    _validate_architecture(architecture)
    context = _positive_int(context_tokens, "context_tokens")
    batch = _positive_int(batch_size, "batch_size")
    element_bytes = _kv_element_bytes(kv_cache_quantization)
    return (
        2.0
        * architecture.num_layers
        * architecture.resolved_kv_heads()
        * architecture.resolved_head_dim()
        * context
        * batch
        * element_bytes
    )


def activation_bytes(
    architecture: ModelArchitecture,
    *,
    context_tokens: int,
    batch_size: int = 1,
) -> float:
    """Bytes held by the activation working set for one forward pass."""
    _validate_architecture(architecture)
    context = _positive_int(context_tokens, "context_tokens")
    batch = _positive_int(batch_size, "batch_size")
    return (
        batch
        * context
        * architecture.hidden_size
        * _ACTIVATION_BYTES
        * architecture.activation_multiplier
    )


def estimate_vram(
    profile: OpenWeightProfile,
    architecture: ModelArchitecture,
    *,
    quantization: str = "fp16",
    kv_cache_quantization: str = "fp16",
    context_tokens: int = 8192,
    batch_size: int = 1,
) -> VramEstimate:
    """Estimate weights, KV cache, activation and total VRAM in GiB."""
    bytes_per_parameter = _validate_quantization(quantization)
    weights = _weight_bytes(profile, bytes_per_parameter)
    kv = kv_cache_bytes(
        architecture,
        context_tokens=context_tokens,
        batch_size=batch_size,
        kv_cache_quantization=kv_cache_quantization,
    )
    activations = activation_bytes(
        architecture, context_tokens=context_tokens, batch_size=batch_size
    )
    return VramEstimate(
        canonical_slug=profile.canonical_slug,
        quantization=quantization,
        weight_gib=round(weights / GIB, _ROUND_DIGITS),
        kv_cache_gib=round(kv / GIB, _ROUND_DIGITS),
        activation_gib=round(activations / GIB, _ROUND_DIGITS),
        total_gib=round((weights + kv + activations) / GIB, _ROUND_DIGITS),
    )


def max_context_tokens_for_budget(
    profile: OpenWeightProfile,
    architecture: ModelArchitecture,
    *,
    budget_gib: float,
    quantization: str = "fp16",
    kv_cache_quantization: str = "fp16",
    batch_size: int = 1,
) -> int:
    """Largest whole context that fits the budget, or 0 when weights alone do not.

    Solved in bytes so the result does not drift with float rounding.
    """
    _validate_architecture(architecture)
    bytes_per_parameter = _validate_quantization(quantization)
    budget_bytes = _positive_float(budget_gib, "budget_gib") * GIB
    batch = _positive_int(batch_size, "batch_size")
    weights = _weight_bytes(profile, bytes_per_parameter)
    if weights >= budget_bytes:
        return 0
    kv_per_token = (
        2.0
        * architecture.num_layers
        * architecture.resolved_kv_heads()
        * architecture.resolved_head_dim()
        * batch
        * _kv_element_bytes(kv_cache_quantization)
    )
    activation_per_token = (
        batch * architecture.hidden_size * _ACTIVATION_BYTES * architecture.activation_multiplier
    )
    per_token = kv_per_token + activation_per_token
    if per_token <= 0.0:
        raise VramError("per-token VRAM cost resolved to zero")
    return int((budget_bytes - weights) // per_token)


def fits_on_gpu(estimate: VramEstimate, gpu_vram_gib: float) -> bool:
    """Whether the estimate fits inside a GPU's usable memory."""
    return estimate.total_gib <= _positive_float(gpu_vram_gib, "gpu_vram_gib")
