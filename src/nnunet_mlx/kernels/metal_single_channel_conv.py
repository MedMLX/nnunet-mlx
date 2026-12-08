"""Metal 3-D convolution of one input channel with a 3x3x3 kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from medmlx_core.small_channel_conv import small_channel_conv3d

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array


def single_channel_conv3d(values: array, weight: array) -> array:
    """Convolve ``(B, D, H, W, 1)`` float32 ``values`` with ``(O, 3, 3, 3, 1)`` ``weight``."""
    mx, _ = import_mlx()
    if (
        values.ndim != 5
        or values.shape[-1] != 1
        or tuple(weight.shape[1:]) != (3, 3, 3, 1)
        or values.dtype != mx.float32
        or weight.dtype != mx.float32
    ):
        raise ContractError(
            "single-channel convolution requires float32 (B, D, H, W, 1) values "
            "and (O, 3, 3, 3, 1) weight"
        )
    return small_channel_conv3d(values, weight, layout="ndhwc", mx=mx)
