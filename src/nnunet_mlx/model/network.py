"""Lazy MLX facade for nnU-Net v2 2-D/3-D network classes and caches.

Host-only imports of ``nnunet_mlx.model.network`` avoid loading MLX until a
network layer or runtime symbol is resolved.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from medmlx_core.nax_conv import PackedWeightCache
from medmlx_core.nax_dual_conv import nax_skip_and_downsample as nax_skip_and_downsample

if TYPE_CHECKING:
    from nnunet_mlx.model._network_impl import (
        ArrayTransform as ArrayTransform,
    )
    from nnunet_mlx.model._network_impl import (
        ConvNorm as ConvNorm,
    )
    from nnunet_mlx.model._network_impl import (
        ConvNormAct as ConvNormAct,
    )
    from nnunet_mlx.model._network_impl import (
        MlxModule as MlxModule,
    )
    from nnunet_mlx.model._network_impl import (
        Network as Network,
    )
    from nnunet_mlx.model._network_impl import (
        NetworkSpec as NetworkSpec,
    )
    from nnunet_mlx.model._network_impl import (
        NonOverlappingConvTranspose3d as NonOverlappingConvTranspose3d,
    )
    from nnunet_mlx.model._network_impl import (
        PlainConvUNet as PlainConvUNet,
    )
    from nnunet_mlx.model._network_impl import (
        ResidualBlock as ResidualBlock,
    )
    from nnunet_mlx.model._network_impl import (
        ResidualEncoderUNet as ResidualEncoderUNet,
    )
    from nnunet_mlx.model._network_impl import (
        ResidualStack as ResidualStack,
    )
    from nnunet_mlx.model._network_impl import (
        SpatialInstanceNorm as SpatialInstanceNorm,
    )
    from nnunet_mlx.model._network_impl import (
        StackedConvs as StackedConvs,
    )
    from nnunet_mlx.model._network_impl import (
        compile_plain_inference_model as compile_plain_inference_model,
    )
    from nnunet_mlx.model._network_impl import (
        compile_residual_inference_model as compile_residual_inference_model,
    )
    from nnunet_mlx.model._network_impl import (
        configure_fast_fp16 as configure_fast_fp16,
    )
    from nnunet_mlx.model._network_impl import (
        configure_training_forward as configure_training_forward,
    )
    from nnunet_mlx.model._network_impl import (
        nonoverlapping_conv_transpose as nonoverlapping_conv_transpose,
    )

_SETTLE_BYTES = 512 << 20
_RESIDUAL_BLOCK_BYTES = 192 << 20
_PLAIN_SETTLE_BYTES = 128 << 20
_PACKED_WEIGHT_CACHE = PackedWeightCache()


def packed_weight_cache() -> PackedWeightCache:
    """Return the shared packed weight cache (respecting test monkeypatches)."""
    return _PACKED_WEIGHT_CACHE


def settle_bytes_threshold() -> int:
    """Return the byte threshold at which residual decoder stages materialize."""
    return _SETTLE_BYTES


def residual_block_bytes_threshold() -> int:
    """Return the byte threshold for native residual block settling."""
    return _RESIDUAL_BLOCK_BYTES


def plain_settle_bytes_threshold() -> int:
    """Return the byte threshold for plain U-Net encoder/decoder settling."""
    return _PLAIN_SETTLE_BYTES


_FACADE_GLOBALS = frozenset(
    {
        "_SETTLE_BYTES",
        "_RESIDUAL_BLOCK_BYTES",
        "_PLAIN_SETTLE_BYTES",
        "_PACKED_WEIGHT_CACHE",
        "nax_skip_and_downsample",
    }
)


def __getattr__(name: str) -> object:
    """Resolve MLX network definitions lazily on first runtime access."""
    impl = import_module("nnunet_mlx.model._network_impl")
    if not hasattr(impl, name):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value: object = getattr(impl, name)
    if name not in _FACADE_GLOBALS:
        globals()[name] = value
    return value
