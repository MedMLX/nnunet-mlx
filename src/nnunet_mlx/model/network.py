"""Lazy MLX facade for nnU-Net v2 2-D/3-D network classes.

Host-only imports of ``nnunet_mlx.model.network`` avoid loading MLX until a
network layer or runtime symbol is resolved.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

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

def __getattr__(name: str) -> object:
    """Resolve MLX network definitions lazily on first runtime access."""
    impl = import_module("nnunet_mlx.model._network_impl")
    if not hasattr(impl, name):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value: object = getattr(impl, name)
    globals()[name] = value
    return value
