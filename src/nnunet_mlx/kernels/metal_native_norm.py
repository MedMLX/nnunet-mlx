"""Metal instance normalization for native float32 inference.

Three bandwidth-bound passes replace the eager graph's materialized centered and
squared tensors: a spatial sum, a fused centered sum and sum of squares, and the
affine output. Each thread accumulates one channel over a 256-row spatial
partition, so float32 chains stay as short as the reduction they replace; the
partitions are then summed with MLX. ``source-fp32`` keeps its own
reduction-order kernels in ``metal_instance_norm``.

A preceding convolution's bias and a following LeakyReLU can run inside these
kernels. Each kernel reads ``value + input_bias`` and the affine kernel applies
``max(slope * r, r)``, the same float32 operations as the separate bias
addition and ``mlx.nn.leaky_relu``. MLX compiles custom kernels in its default
``safe`` math mode, so nothing is reassociated and the output is bitwise equal
to the unfused sequence while skipping two full-tensor reads and writes.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array

_ROWS = 256


def projects_outputs(outputs: int) -> bool:
    """Report whether the fused head matches the compiled matmul head bit for bit.

    One output takes a different matmul kernel. Above 32 outputs the logits
    outgrow the 32-channel feature volume that the fusion avoids.
    """
    return 2 <= outputs <= 32


_SUMS_SOURCE = r"""
    uint index = thread_position_in_grid.x;
    if (ulong(index) >= ulong(B) * P * C) return;
    uint c = index % C;
    uint p = (index / C) % P;
    uint b = index / (P * C);
    uint end = min((p + 1) * ROWS, uint(S));
    float offset = INPUT_BIAS ? input_bias[c] : 0.0f;
    if (CENTERED) {
        float shift = mean[ulong(b) * C + c];
        float sum = 0.0f;
        float squares = 0.0f;
        for (uint i = p * ROWS; i < end; ++i) {
            float value = values[(ulong(b) * S + i) * C + c];
            float centered = (INPUT_BIAS ? value + offset : value) - shift;
            sum += centered;
            squares = metal::fma(centered, centered, squares);
        }
        sums[ulong(index) * 2] = sum;
        sums[ulong(index) * 2 + 1] = squares;
    } else {
        float sum = 0.0f;
        for (uint i = p * ROWS; i < end; ++i) {
            float value = values[(ulong(b) * S + i) * C + c];
            sum += INPUT_BIAS ? value + offset : value;
        }
        sums[index] = sum;
    }
"""

_AFFINE_SOURCE = r"""
    uint i = thread_position_in_grid.x;
    if (ulong(i) >= ulong(B) * S * C) return;
    uint c = i % C;
    ulong j = (B == 1) ? ulong(c) : ((ulong(i) / (ulong(S) * C)) * C + c);
    float value = INPUT_BIAS ? values[i] + input_bias[c] : values[i];
    float normalized = metal::fma(value - mean[j], scale[j], bias[c]);
    if (HAS_RESIDUAL) normalized += residual[i];
    result[i] = LEAKY ? metal::max(slope[0] * normalized, normalized) : normalized;
"""

_AFFINE4_SOURCE = r"""
    uint i = thread_position_in_grid.x;
    uint c4 = C / 4;
    if (ulong(i) >= ulong(B) * S * c4) return;
    uint cg = i % c4;
    uint c = cg * 4;
    ulong j = (B == 1) ? ulong(c) : ((ulong(i) / (ulong(S) * c4)) * C + c);
    ulong base = ulong(i) * 4;
    float4 value = float4(values[base], values[base + 1], values[base + 2], values[base + 3]);
    if (INPUT_BIAS) {
        value += float4(input_bias[c], input_bias[c + 1], input_bias[c + 2], input_bias[c + 3]);
    }
    float4 m = float4(mean[j], mean[j + 1], mean[j + 2], mean[j + 3]);
    float4 s = float4(scale[j], scale[j + 1], scale[j + 2], scale[j + 3]);
    float4 b = float4(bias[c], bias[c + 1], bias[c + 2], bias[c + 3]);
    float4 normalized = metal::fma(value - m, s, b);
    if (HAS_RESIDUAL) {
        normalized += float4(
            residual[base], residual[base + 1], residual[base + 2], residual[base + 3]
        );
    }
    if (LEAKY) {
        normalized = metal::max(slope[0] * normalized, normalized);
    }
    ((device float4*)result)[i] = normalized;
"""


_HEAD_SOURCE = r"""
    // Reuse eight activated voxels for every 8-column fragment of the head.
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const uint sample = threadgroup_position_in_grid.z;
    ulong voxel = ulong(sample) * S + (thread_position_in_grid.x / 32) * 8 + row;
    constexpr uint blocks = (N + 7) / 8;
    metal::simdgroup_float8x8 acc[blocks];
    for (uint j = 0; j < blocks; ++j) acc[j] = metal::simdgroup_float8x8(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 32; k += 8) {
        metal::simdgroup_float8x8 a;
        uint c = k + col;
        float2 value = *reinterpret_cast<const device float2*>(values + voxel * 32 + c);
        float2 offset = *reinterpret_cast<const device float2*>(input_bias + c);
        float2 m = *reinterpret_cast<const device float2*>(mean + sample * 32 + c);
        float2 s = *reinterpret_cast<const device float2*>(scale + sample * 32 + c);
        float2 shift = *reinterpret_cast<const device float2*>(bias + c);
        float2 v = metal::fma((value + offset) - m, s, shift);
        v = metal::max(slope[0] * v, v);
        a.thread_elements()[0] = v.x;
        a.thread_elements()[1] = v.y;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < blocks; ++j) {
            metal::simdgroup_float8x8 b;
            simdgroup_load(b, weight + j * 8 * 32 + k, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < blocks; ++j) {
        uint c = j * 8 + col;
        if (c < N) result[voxel * N + c] = acc[j].thread_elements()[0] + head_bias[c];
        if (c + 1 < N) result[voxel * N + c + 1] = acc[j].thread_elements()[1] + head_bias[c + 1];
    }
"""


@lru_cache(maxsize=1)
def _head_kernel() -> MetalKernel:
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_norm_head",
        input_names=["values", "mean", "scale", "bias", "input_bias", "slope",
                     "weight", "head_bias"],
        output_names=["result"], source=_HEAD_SOURCE, compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _kernels() -> tuple[MetalKernel, MetalKernel, MetalKernel]:
    """Build the native instance-normalization reduction and output kernels."""
    mx, _ = import_mlx()
    sums = mx.fast.metal_kernel(
        name="nnunet_native_norm_sums",
        input_names=["values", "mean", "input_bias"],
        output_names=["sums"],
        source=_SUMS_SOURCE,
    )
    affine = mx.fast.metal_kernel(
        name="nnunet_native_norm_affine",
        input_names=["values", "mean", "scale", "bias", "input_bias", "residual", "slope"],
        output_names=["result"],
        source=_AFFINE_SOURCE,
    )
    affine4 = mx.fast.metal_kernel(
        name="nnunet_native_norm_affine4",
        input_names=["values", "mean", "scale", "bias", "input_bias", "residual", "slope"],
        output_names=["result"],
        source=_AFFINE4_SOURCE,
    )
    return sums, affine, affine4


@lru_cache(maxsize=1)
def _dummy_f32() -> array:
    mx, _ = import_mlx()
    return mx.zeros((1,), dtype=mx.float32)


@lru_cache(maxsize=8)
def _zero_matrix(batch: int, channels: int) -> array:
    mx, _ = import_mlx()
    return mx.zeros((batch, channels), dtype=mx.float32)


@lru_cache(maxsize=16)
def _scalar_f32(value: float) -> array:
    mx, _ = import_mlx()
    return mx.array([value], dtype=mx.float32)


def instance_norm_parameters(
    values: array, weight: array | None, bias: array | None, eps: float, *,
    input_bias: array | None, raw_sums: array | None,
) -> tuple[array, array, array]:
    """Compute the corrected mean, affine scale and shift without writing a feature volume."""
    mx, _ = import_mlx()
    if (values.ndim < 3 or min(values.shape) < 1):
        raise ContractError("native instance normalization requires non-empty spatial input")
    if values.dtype != mx.float32:
        raise ContractError("native instance normalization requires float32 input")
    sums_kernel = _kernels()[0]
    batch, channels = values.shape[0], values.shape[-1]
    spatial = values.size // (batch * channels)
    partitions = (spatial + _ROWS - 1) // _ROWS
    grid = (batch * partitions * channels, 1, 1)
    # Unused inputs still need a buffer; the template flags skip their reads.
    offsets = _dummy_f32() if input_bias is None else input_bias

    def partial_sums(mean: array, *, centered: bool) -> array:
        """Launch partial sums for raw values or values centered on the mean."""
        return sums_kernel(
            inputs=[values, mean, offsets],
            template=[
                ("B", batch),
                ("S", spatial),
                ("C", channels),
                ("P", partitions),
                ("ROWS", _ROWS),
                ("CENTERED", centered),
                ("INPUT_BIAS", input_bias is not None),
            ],
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, partitions, channels, 2 if centered else 1)],
            output_dtypes=[mx.float32],
        )[0]

    if raw_sums is None:
        unused = _zero_matrix(batch, channels)
        raw_sums = partial_sums(unused, centered=False)
    elif raw_sums.shape != (batch, partitions, channels, 1) or raw_sums.dtype != mx.float32:
        raise ContractError("instance normalization requires FP32 sums for each spatial partition")
    provisional = mx.sum(raw_sums, axis=(1, 3)) / spatial
    totals = mx.sum(partial_sums(provisional, centered=True), axis=1) / spatial
    correction = totals[..., 0]
    mean = provisional + correction
    variance = mx.maximum(totals[..., 1] - correction * correction, 0.0)
    scale = mx.rsqrt(variance + eps)
    if weight is not None:
        scale = weight * scale
    shift = _zero_matrix(1, channels)[0] if bias is None else bias
    return mean, scale, shift


def instance_norm(
    values: array,
    weight: array | None,
    bias: array | None,
    eps: float,
    *,
    input_bias: array | None = None,
    raw_sums: array | None = None,
    projection: tuple[array, array] | None = None,
    residual: array | None = None,
    negative_slope: float | None = None,
) -> array:
    """Normalize float32 channels-last ``values`` per sample and channel.

    ``input_bias`` (per channel) is added to ``values`` first, as a convolution
    bias would be; optional ``residual`` is added after normalization and
    ``negative_slope`` applies LeakyReLU to the result.

    With ``projection``, apply the pointwise head immediately after activation.
    A convolution may supply the first pass in ``raw_sums``, including
    ``input_bias`` and preserving the 256-row partition order.

    The first pass gives a provisional mean ``m``. The second sums ``d = x - m``
    and ``d * d`` in one read; with ``D = mean(d)``, the corrected mean is
    ``m + D`` and the biased variance ``mean(d * d) - D * D``. This is the
    centered two-pass result without a third full read, and keeps the eager
    implementation's correction of the first float32 mean. Rounding can make the
    variance slightly negative for constant channels, so it is clamped at zero.
    Missing ``weight``/``bias`` mean a non-affine layer.
    """
    mx, _ = import_mlx()
    if residual is not None and (residual.shape != values.shape or residual.dtype != mx.float32):
        raise ContractError("instance normalization residual must match values shape and float32")
    mean, scale, shift = instance_norm_parameters(
        values, weight, bias, eps, input_bias=input_bias, raw_sums=raw_sums,
    )
    _, affine_kernel, affine4_kernel = _kernels()
    batch, channels = values.shape[0], values.shape[-1]
    spatial = values.size // (batch * channels)
    offsets = _dummy_f32() if input_bias is None else input_bias
    skip = _dummy_f32() if residual is None else residual
    slope = _scalar_f32(0.0 if negative_slope is None else float(negative_slope))
    if projection is not None:
        head_weight, head_bias = projection
        outputs = head_bias.size
        if (
            values.ndim != 5 or batch not in (1, 2, 4) or channels != 32 or spatial % 8
            or not 0 < batch * spatial < 2**27 or negative_slope is None or residual is not None
            or input_bias is None or input_bias.shape != (32,) or input_bias.dtype != mx.float32
            or not projects_outputs(outputs) or head_bias.shape != (outputs,)
            or head_weight.shape != (outputs, 1, 1, 1, 32)
            or head_weight.dtype != mx.float32 or head_bias.dtype != mx.float32
        ):
            raise ContractError("expected a supported FP32 projection on 32 activated channels")
        padded = mx.pad(mx.reshape(head_weight, (outputs, 32)), [(0, -outputs % 8), (0, 0)])
        return _head_kernel()(
            inputs=[values, mean, scale, shift, offsets, slope, padded, head_bias],
            template=[("N", outputs), ("S", spatial)],
            grid=(spatial * 4, 1, batch), threadgroup=(128, 1, 1),
            output_shapes=[(*values.shape[:-1], outputs)], output_dtypes=[mx.float32],
        )[0]
    vectorized = channels % 4 == 0
    if (values.size // 4 if vectorized else values.size) >= 2**32:
        raise ContractError("native instance normalization exceeds uint32 grid indexing")
    kernel = affine4_kernel if vectorized else affine_kernel
    out_grid = (values.size // 4 if vectorized else values.size, 1, 1)
    return kernel(
        inputs=[values, mean, scale, shift, offsets, skip, slope],
        template=[
            ("B", batch),
            ("S", spatial),
            ("C", channels),
            ("INPUT_BIAS", input_bias is not None),
            ("HAS_RESIDUAL", residual is not None),
            ("LEAKY", negative_slope is not None),
        ],
        grid=out_grid,
        threadgroup=(256, 1, 1),
        output_shapes=[values.shape],
        output_dtypes=[mx.float32],
    )[0]
