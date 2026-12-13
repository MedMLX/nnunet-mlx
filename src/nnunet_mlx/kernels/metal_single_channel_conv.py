"""Metal 3-D convolution of one input channel with a 3x3x3 kernel."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.nax_conv import nax_available
from medmlx_core.small_channel_conv import small_channel_conv3d

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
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


_STEM = r"""
// Each group produces 256 consecutive voxels with one or two lanes per voxel.
const uint g = threadgroup_position_in_grid.x, lane = thread_index_in_threadgroup;
const uint b = threadgroup_position_in_grid.z;
const uint v = g * 256 + lane / LANES;
const uint c = (lane % LANES) * (32 / LANES);
const uint x = v % W, y = (v / W) % H, z = v / (W * H);
float taps[27];
#pragma clang loop unroll(full)
for (int t = 0; t < 27; ++t) {
    uint i = x + t%3 - 1, j = y + (t/3)%3 - 1, k = z + t/9 - 1;
    taps[t] = i < W && j < H && k < D ? src[((b * D + k) * H + j) * W + i] : 0.0f;
}
#pragma clang loop unroll(full)
for (int i = 0; i < 32 / LANES; i += 4) {
    float4 acc(0.0f);
    #pragma clang loop unroll(full)
    for (int t = 0; t < 27; ++t) {
        float4 w = *reinterpret_cast<const device float4*>(weight + t * 32 + c + i);
        acc = metal::fma(float4(taps[t]), w, acc);
    }
    *reinterpret_cast<device float4*>(out + (b * D * H * W + v) * 32 + c + i) = acc;
}
// Match the native instance norm partition order, including bias rounding.
threadgroup_barrier(mem_flags::mem_device);
if (lane < 32) {
    float sum = 0.0f, offset = bias[lane];
    #pragma clang loop unroll_count(8)
    for (int i = 0; i < 256; ++i)
        sum += out[(b * D * H * W + g * 256 + i) * 32 + lane] + offset;
    raw[(b * (D * H * W / 256) + g) * 32 + lane] = sum;
}
"""


@lru_cache(maxsize=1)
def _stem_kernel() -> MetalKernel:
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_stem_sums", input_names=["src", "weight", "bias"],
        output_names=["out", "raw"], source=_STEM, compile_options={"math_mode": "safe"},
    )


def stem_with_sums(values: array, weight: array, bias: array) -> tuple[array, array]:
    """Convolve one channel and collect 256-voxel sums independently for each sample."""
    mx, _ = import_mlx()
    if (
        values.ndim != 5 or values.shape[0] not in (1, 2, 4) or values.shape[-1] != 1
        or not 0 < values.size < 2**27 or values.size % (256 * values.shape[0])
        or weight.shape != (32, 3, 3, 3, 1)
        or bias.shape != (32,) or not values.dtype == weight.dtype == bias.dtype == mx.float32
    ):
        raise ContractError("expected one FP32 channel in 256-voxel groups, 32 filters and offsets")
    batch, depth, height, width, _ = values.shape
    partitions = depth * height * width // 256
    packed = mx.contiguous(mx.reshape(weight, (32, 27)).T)
    # This shader admits only 384 threads per group on M1 Max. Preserve the
    # 256-voxel sum partition by computing a whole voxel per lane there.
    lanes = 2 if nax_available(mx) else 1
    threads = 256 * lanes
    result, sums = _stem_kernel()(
        inputs=[values, packed, bias],
        template=[("LANES", lanes), ("D", depth), ("H", height), ("W", width)],
        grid=(partitions * threads, 1, batch), threadgroup=(threads, 1, 1),
        output_shapes=[(batch, depth, height, width, 32), (batch, partitions, 32, 1)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return result, sums
