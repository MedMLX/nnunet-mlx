"""Ordered affine and LeakyReLU with channels-first output on Metal."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, cast

from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_instance_norm import spatial_statistics
from nnunet_mlx.kernels.metal_numeric import ORDERED_AFFINE_HEADER

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array


_AFFINE_ACTIVATION_SOURCE = r"""
uint tid = thread_position_in_threadgroup.x;
uint p0 = threadgroup_position_in_grid.y * 32;
uint c0 = (threadgroup_position_in_grid.z % ((C + 31) / 32)) * 32;
uint b = threadgroup_position_in_grid.z / ((C + 31) / 32);
threadgroup float tile[32 * 33];
for (uint i = tid; i < 1024; i += 256) {
    uint p = p0 + i / 32;
    uint c = c0 + i % 32;
    float value = 0.0f;
    if (p < P && c < C) {
        uint s = p;
        bool interior = true;
        if constexpr (PADDED) {
            int z = int(p / (HP * WP)) - PD;
            int y = int((p / WP) % HP) - PH;
            int x = int(p % WP) - PW;
            interior = z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W;
            s = (uint(z) * H + uint(y)) * W + uint(x);
        }
        if (interior) {
            uint j = b * C + c;
            value = ordered_affine(values[(b * S + s) * C + c],
                                   mean[j], invstd[j], weight[c], bias[c], OUTPUT_FMA);
            // Match MLX Maximum<float>: preserve the first NaN and take y on ties.
            volatile float product = slope[0] * value;
            value = metal::isnan(product) ? product : (product > value ? product : value);
        }
    }
    // The halo receives positive zero without applying affine or activation.
    tile[(i / 32) * 33 + i % 32] = value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < 1024; i += 256) {
    uint c = c0 + i / 32;
    uint p = p0 + i % 32;
    if (c < C && p < P) result[(b * C + c) * P + p] = tile[(i % 32) * 33 + i / 32];
}
"""


@lru_cache(maxsize=1)
def _affine_activation_kernel() -> MetalKernel:
    """Build the tiled affine and activation kernel."""
    import mlx.core as mx

    return cast(
        "MetalKernel",
        mx.fast.metal_kernel(
            name="nnunet_ordered_affine_activation",
            input_names=["values", "mean", "invstd", "weight", "bias", "slope"],
            output_names=["result"],
            header=ORDERED_AFFINE_HEADER,
            source=_AFFINE_ACTIVATION_SOURCE,
            compile_options={"math_mode": "safe"},
        ),
    )


@lru_cache(maxsize=16)
def _slope_parameter(slope: float) -> array:
    """Materialize the activation slope as a float32 MLX array."""
    import mlx.core as mx

    return mx.array([slope], dtype=mx.float32)


def affine_activation_from_statistics(
    values: array, average: array, inverse: array, weight: array, bias: array,
    negative_slope: float, *, output_fma: bool = False,
) -> array:
    """Apply ordered affine and LeakyReLU to NHWC or NDHWC with channels-first storage."""
    import mlx.core as mx

    result = _affine_activation(
        values, average, inverse, weight, bias, negative_slope, padding=None, output_fma=output_fma,
    )
    return mx.transpose(result, (0, *range(2, result.ndim), 1))


def instance_norm_activation(
    values: array, weight: array, bias: array, eps: float, negative_slope: float,
    *, output_fma: bool = False,
) -> array:
    """Apply ordered normalization and activation in one logical channels-last result."""
    average, _, inverse = spatial_statistics(values, eps)
    return affine_activation_from_statistics(
        values, average, inverse, weight, bias, negative_slope, output_fma=output_fma,
    )


def affine_activation_padded_from_statistics(
    values: array, average: array, inverse: array, weight: array, bias: array,
    negative_slope: float, padding: tuple[int, ...], *, output_fma: bool = False,
) -> array:
    """Apply affine and LeakyReLU to NDHWC values and write a positive-zero NCDHW halo."""
    if min(padding) < 0:
        raise ContractError("affine padding requires nonnegative padding")
    return _affine_activation(
        values, average, inverse, weight, bias, negative_slope,
        padding=padding, output_fma=output_fma,
    )


def _affine_activation(
    values: array, average: array, inverse: array, weight: array, bias: array,
    negative_slope: float, *, padding: tuple[int, ...] | None, output_fma: bool,
) -> array:
    """Transpose into dense channel planes, optionally applying symmetric spatial padding.

    Statistics contain one float32 value per batch and channel. Weight and bias
    contain one float32 value per channel. These shapes are caller preconditions.
    """
    import mlx.core as mx

    batch, channels = values.shape[0], values.shape[-1]
    spatial = values.size // (batch * channels)
    if padding is None:
        depth, height, width = 1, 1, spatial
        pd = ph = pw = 0
        target = values.shape[1:-1]
        positions = spatial
    else:
        depth, height, width = values.shape[1:-1]
        pd, ph, pw = padding
        target = depth + 2 * pd, height + 2 * ph, width + 2 * pw
        positions = target[0] * target[1] * target[2]
    return _affine_activation_kernel()(
        inputs=[values, average, inverse, weight, bias, _slope_parameter(negative_slope)],
        template=[
            ("B", batch), ("C", channels), ("S", spatial), ("P", positions),
            ("PADDED", padding is not None), ("OUTPUT_FMA", output_fma),
            ("D", depth), ("H", height), ("W", width),
            ("HP", height + 2 * ph), ("WP", width + 2 * pw),
            ("PD", pd), ("PH", ph), ("PW", pw),
        ],
        grid=(256, (positions + 31) // 32, batch * ((channels + 31) // 32)),
        threadgroup=(256, 1, 1), output_shapes=[(batch, channels, *target)],
        output_dtypes=[mx.float32],
    )[0]
