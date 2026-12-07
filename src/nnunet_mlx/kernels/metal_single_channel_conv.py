"""Metal 3-D convolution of one input channel with a 3x3x3 kernel.

MLX 0.32.5 sends a 3-D convolution whose input channel count is not a multiple
of 16 through ``pad_and_slice_conv_3D_gpu``: it zero-pads the input and the
weight up to a multiple of 16 channels and runs the implicit GEMM, so a
one-channel input costs a padded copy sixteen times its size and sixteen
products per kernel tap, of which fifteen are zero. This kernel computes only
the 27 real products of each output value.

One thread per voxel reads the 27 input taps once, with zeros for taps in the
padding, and reuses them for every output channel. Each output starts from
zero and accumulates its taps with ``fma`` in weight memory order (depth,
height, width). MLX compiles custom kernels in ``safe`` math mode, so that
chain is not reassociated. With 16 or 32 output channels the result has the
same bits as ``mx.conv3d``. That equality is measured against
MLX 0.32.5, not guaranteed by its API, so the dispatch in
``nnunet_mlx.model.network`` is limited to the compared configuration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from medmlx_core.small_channel_conv import small_channel_conv3d

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array


def single_channel_conv3d(values: array, weight: array) -> array:
    """Convolve ``(B, D, H, W, 1)`` float32 ``values`` with ``(O, 3, 3, 3, 1)`` ``weight``.

    Stride and dilation are 1 and each spatial axis is zero-padded by 1, so the
    lazy float32 output is ``(B, D, H, W, O)``. There is no bias.
    """
    mx, _ = import_mlx()
    if values.ndim != 5 or values.shape[-1] != 1 or tuple(weight.shape[1:]) != (3, 3, 3, 1):
        raise ContractError(
            "single-channel convolution requires (B, D, H, W, 1) values and (O, 3, 3, 3, 1) weight"
        )
    if values.dtype != mx.float32 or weight.dtype != mx.float32:
        raise ContractError("single-channel convolution requires float32 values and weight")
    return small_channel_conv3d(values, weight, layout="ndhwc", mx=mx)
