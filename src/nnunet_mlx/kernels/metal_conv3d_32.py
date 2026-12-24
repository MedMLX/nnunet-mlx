"""Float32 matrix-tile convolutions for full-resolution and bottleneck U-Net layers."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array


_SOURCE = r"""
    // Each SIMD group owns ROWS fragments of eight neighboring X positions.
    uint strip_start = (thread_position_in_grid.x / 32) * (8 * ROWS);
    if (strip_start >= B * D * H * W) return;
    uint x0 = strip_start % W;
    uint channel = threadgroup_position_in_grid.z * COLS;
    uint yz = strip_start / W;
    uint y0 = yz % H, z0 = (yz / H) % D, batch = yz / (H * D);
    uint lane = thread_index_in_simdgroup;
    // Coordinates of this lane's two adjacent elements in an Apple 8x8 MMA fragment.
    uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    metal::simdgroup_float8x8 acc[ROWS][COLS / 8];
    for (int m = 0; m < ROWS; ++m)
        for (int n = 0; n < COLS / 8; ++n)
            acc[m][n] = metal::simdgroup_float8x8(0.0f);

    // MLX 0.32.5 processes all spatial taps for each block of 16 input channels.
    for (int block = 0; block < CIN; block += 16) {
        // A decoder pair crosses buffers at a block boundary. Keep the same
        // accumulator across both halves, just as for a concatenated input.
        device const float* source = block < PART ? values : skip;
        int offset = block < PART ? 0 : PART;
        for (int kz = 0; kz < KD; ++kz) {
            int z = int(z0) + kz - KD / 2;
            for (int ky = 0; ky < 3; ++ky) {
                int y = int(y0) + ky - 1;
                for (int kx = 0; kx < 3; ++kx) {
                    int tap = (kz * 3 + ky) * 3 + kx;
                    #pragma clang loop unroll(full)
                    for (int k = block; k < block + 16; k += 8) {
                        metal::simdgroup_float8x8 a[ROWS], b[COLS / 8];
                        #pragma clang loop unroll(full)
                        for (int m = 0; m < ROWS; ++m) {
                            int x = int(x0 + 8 * m + row) + kx - 1;
                            float2 v(0.0f);
                            if (uint(z) < D && uint(y) < H && uint(x) < W) {
                                uint voxel = ((batch * D + uint(z)) * H + uint(y)) * W + uint(x);
                                uint index = voxel * PART + (k - offset) + col;
                                v = *(device const float2*)(source + index);
                            }
                            a[m].thread_elements()[0] = v.x;
                            a[m].thread_elements()[1] = v.y;
                        }
                        #pragma clang loop unroll(full)
                        for (int n = 0; n < COLS / 8; ++n) {
                            float2 w = *(device const float2*)(
                                packed + (tap * CIN + k + row) * COUT + channel + 8 * n + col);
                            b[n].thread_elements()[0] = w.x;
                            b[n].thread_elements()[1] = w.y;
                        }
                        #pragma clang loop unroll(full)
                        for (int m = 0; m < ROWS; ++m) {
                            #pragma clang loop unroll(full)
                            for (int n = 0; n < COLS / 8; ++n)
                                simdgroup_multiply_accumulate(acc[m][n], a[m], b[n], acc[m][n]);
                        }
                    }
                }
            }
        }
    }
    for (int m = 0; m < ROWS; ++m) {
        for (int n = 0; n < COLS / 8; ++n) {
            uint base = (strip_start + 8 * m) * COUT + channel + 8 * n;
            simdgroup_store(acc[m][n], result + base, COUT);
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel() -> MetalKernel:
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_conv3d_full_resolution",
        input_names=["values", "skip", "packed"],
        output_names=["result"],
        source=_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def conv3d_32(values: array, weight: array) -> array:
    """Convolve 32 NDHWC channels to 32 without bias.

    The caller supplies float32 tensors, a width divisible by 16, and 3³ weights.
    The kernel uses unit stride, dilation and padding. Packing weights with output
    channels last lets each lane fetch two adjacent columns of its matrix fragment.
    """
    return _conv3d(values, weight)


def wide_conv3d(values: array | tuple[array, array], weight: array) -> array:
    """Convolve one or two FP32 feature maps in tiles of 32 output channels.

    The qualified stages have 32, 64, 128 or 256 channels per map. Strips cover
    32 or 24 positions along X without crossing into the next row.
    """
    if isinstance(values, tuple):
        if len(values) != 2:
            raise ContractError("paired tiled conv3d requires exactly two input tensors")
        first = values[0]
    else:
        first = values
    if first.ndim != 5:
        raise ContractError("tiled conv3d requires 5-D NDHWC inputs")
    return _conv3d(values, weight, rows=4 if first.shape[3] % 32 == 0 else 3)


def conv3d_to_16(values: array | tuple[array, array], weight: array) -> array:
    """Convolve 16 or 32 NDHWC float32 channels to 16 without bias.

    Inputs have width divisible by 16, unit stride and dilation, and same
    padding for 3x3x3 or 1x3x3 weights. Two 16-channel inputs stand for their
    channel concatenation in decoder order.
    """
    return _conv3d(values, weight)


def _conv3d(values: array | tuple[array, array], weight: array, *, rows: int = 2) -> array:
    """Run the full-resolution SIMD-group kernel for a qualified layout."""
    mx, _ = import_mlx()
    if isinstance(values, tuple):
        if len(values) != 2:
            raise ContractError("paired tiled conv3d requires exactly two input tensors")
        first, second = values
        if (
            first.ndim != 5
            or second.ndim != 5
            or min(first.shape) < 1
            or second.shape != first.shape
            or first.dtype != mx.float32
            or second.dtype != mx.float32
        ):
            raise ContractError(
                "paired tiled conv3d requires matching non-empty 5-D float32 inputs"
            )
        expected_cin = int(first.shape[-1]) * 2
    else:
        if values.ndim != 5 or min(values.shape) < 1 or values.dtype != mx.float32:
            raise ContractError("tiled conv3d requires a non-empty 5-D float32 input")
        # Bind one contiguous buffer twice. Only the first is read when PART == CIN.
        first = second = mx.contiguous(values)
        expected_cin = int(first.shape[-1])
    if weight.ndim != 5 or min(weight.shape) < 1 or weight.dtype != mx.float32:
        raise ContractError("tiled conv3d requires a non-empty 5-D float32 weight")
    batch, depth, height, width, part = (int(value) for value in first.shape)
    outputs, kd, kh, kw, cin = (int(value) for value in weight.shape)
    if part % 16:
        raise ContractError("tiled conv3d input channel block must be divisible by 16")
    if cin != expected_cin:
        raise ContractError("tiled conv3d weight input channels do not match input tensors")
    if kd not in (1, 3) or (kh, kw) != (3, 3):
        raise ContractError("tiled conv3d supports only 1x3x3 and 3x3x3 kernels")
    if rows < 1 or width % (8 * rows):
        raise ContractError("tiled conv3d input width must be divisible by 8 * rows")
    cols = min(outputs, 32)
    if outputs < 8 or cols % 8 or outputs % cols:
        raise ContractError("tiled conv3d output channels must align to 8-channel tiles")
    voxels = batch * depth * height * width
    if voxels * max(part, outputs) >= 2**32 or weight.size >= 2**32:
        raise ContractError("tiled conv3d buffer indexing exceeds uint32 range")
    packed = mx.transpose(weight, (1, 2, 3, 4, 0))
    return _kernel()(
        inputs=[first, second, packed],
        template=[("B", batch), ("D", depth), ("H", height), ("W", width),
                  ("CIN", cin), ("PART", part), ("KD", kd),
                  ("COUT", outputs), ("ROWS", rows), ("COLS", cols)],
        grid=(voxels // (8 * rows) * 32, 1, outputs // cols),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, depth, height, width, outputs)],
        output_dtypes=[mx.float32],
    )[0]


# One SIMD group computes eight output voxels and eight features. This
# supplies more independent groups than MLX's large tiles at the bottleneck.
_BOTTLENECK = r"""
    uint first = threadgroup_position_in_grid.x * 8;
    uint feature = threadgroup_position_in_grid.y * 8;
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    uint p = first + row;
    uint batch = threadgroup_position_in_grid.z;
    int z = 2 * int(p / 16) - 1, y = 2 * int(p / 4 % 4) - 1, x = 2 * int(p % 4) - 1;
    metal::simdgroup_float8x8 acc(0.0f);
    // Match MLX's 16-channel blocks, including the order of the two 8-wide products.
    for (int block = 0; block < 320; block += 16) {
        for (int tap = 0; tap < 27; ++tap) {
            int dz = z + tap / 9, dy = y + (tap / 3) % 3, dx = x + tap % 3;
            // The last center is at 6, so only the lower edge needs padding.
            bool valid = dx >= 0 && dy >= 0 && dz >= 0;
            int base = (((int(batch) * 8 + dz) * 8 + dy) * 8 + dx) * 320;
            #pragma clang loop unroll(full)
            for (int k = block; k < block + 16; k += 8) {
                metal::simdgroup_float8x8 a, b;
                float2 v = valid ? *reinterpret_cast<const device float2*>(
                    values + base + k + col) : float2(0);
                a.thread_elements()[0] = v.x;
                a.thread_elements()[1] = v.y;
                simdgroup_load(b, weight + (feature * 27 + tap) * 320 + k,
                               27 * 320, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
    }
    simdgroup_store(acc, result + (batch * 64 + first) * 320 + feature, 320);
"""


@lru_cache(maxsize=1)
def _bottleneck_kernel() -> MetalKernel:
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_conv3d_bottleneck", input_names=["values", "weight"],
        output_names=["result"], source=_BOTTLENECK, compile_options={"math_mode": "safe"},
    )


def bottleneck_conv3d(values: array, weight: array) -> array | None:
    """Handle 8³ FP32 bottlenecks with stride two and unit padding and dilation."""
    mx, _ = import_mlx()
    if (
        values.shape[1:] != (8, 8, 8, 320) or values.shape[0] not in (1, 2, 4)
        or weight.shape != (320, 3, 3, 3, 320)
        or values.dtype != mx.float32 or weight.dtype != mx.float32
    ):
        return None
    return _bottleneck_kernel()(
        inputs=[values, weight], grid=(8 * 32, 40, values.shape[0]), threadgroup=(32, 1, 1),
        output_shapes=[(values.shape[0], 4, 4, 4, 320)], output_dtypes=[mx.float32],
    )[0]
