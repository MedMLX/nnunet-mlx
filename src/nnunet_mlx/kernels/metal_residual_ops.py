"""Bit-exact Metal inference kernels for residual 3-D U-Net pooling and upsampling."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array

# A SIMD group projects 16 adjacent inputs onto 32 channels for one of the
# eight disjoint offsets. Write directly to the interleaved output volume.
_PROJECT_SOURCE = r"""
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    uint first = threadgroup_position_in_grid.x * 16;
    uint tap = threadgroup_position_in_grid.y / (O / 32);
    uint oc = threadgroup_position_in_grid.y % (O / 32) * 32;
    metal::simdgroup_float8x8 acc[2][4];
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            acc[m][n] = metal::simdgroup_float8x8(0.0f);
    #pragma clang loop unroll_count(2)
    for (int k = 0; k < C; k += 8) {
        metal::simdgroup_float8x8 a[2], b[4];
        for (short m = 0; m < 2; ++m)
            simdgroup_load(a[m], values + (first + 8 * m) * C + k, C);
        for (short n = 0; n < 4; ++n)
            simdgroup_load(b[n], weight + ((oc + n * 8) * 8 + tap) * C + k,
                           8 * C, ulong2(0), true);
        for (short m = 0; m < 2; ++m)
            for (short n = 0; n < 4; ++n)
                simdgroup_multiply_accumulate(acc[m][n], a[m], b[n], acc[m][n]);
    }
    for (short m = 0; m < 2; ++m) {
        uint i = first + m * 8 + row;
        uint z = i / (H * W) * 2 + tap / 4;
        uint y = i / W % H * 2 + (tap / 2) % 2;
        uint x = i % W * 2 + tap % 2;
        uint pos = ((z * 2 * H + y) * 2 * W + x) * O + oc + col;
        for (short n = 0; n < 4; ++n) {
            float2 v(acc[m][n].thread_elements()[0], acc[m][n].thread_elements()[1]);
            float2 offset = *reinterpret_cast<const device float2*>(bias + oc + n * 8 + col);
            *reinterpret_cast<device float2*>(out + pos + n * 8) = v + offset;
        }
    }
"""

_UNPACK_TRANSPOSE_SOURCE = r"""
    uint idx = thread_position_in_grid.x;
    uint c4 = C / 4;
    uint total4 = B * D * H * W * KD * KH * KW * c4;
    if (idx >= total4) return;
    uint cg = idx % c4;
    uint rem = idx / c4;
    uint ow = rem % (W * KW); rem /= (W * KW);
    uint oh = rem % (H * KH); rem /= (H * KH);
    uint od = rem % (D * KD);
    uint b  = rem / (D * KD);
    uint id = od / KD, kd = od % KD;
    uint ih = oh / KH, kh = oh % KH;
    uint iw = ow / KW, kw = ow % KW;
    ulong vox = ((ulong(b) * D + id) * H + ih) * W + iw;
    uint kidx = (kd * KH + kh) * KW + kw;
    uint kvol = KD * KH * KW;
    ulong src = (vox * kvol + kidx) * C + cg * 4;
    float4 val = float4(
        float(projected[src]),
        float(projected[src + 1]),
        float(projected[src + 2]),
        float(projected[src + 3])
    );
    if (HAS_BIAS) {
        uint c = cg * 4;
        val += float4(bias[c], bias[c + 1], bias[c + 2], bias[c + 3]);
    }
    ((device float4*)out)[idx] = val;
"""

_AVG_POOL3D_2X2X2_SOURCE = r"""
    uint idx = thread_position_in_grid.x;
    uint c4 = C / 4;
    uint total4 = B * OD * OH * OW * c4;
    if (idx >= total4) return;
    uint cg = idx % c4;
    uint rem = idx / c4;
    uint ow = rem % OW; rem /= OW;
    uint oh = rem % OH; rem /= OH;
    uint od = rem % OD;
    uint b  = rem / OD;
    ulong sW = C;
    ulong sH = ulong(W) * sW;
    ulong sD = ulong(H) * sH;
    ulong sB = ulong(D) * sD;
    ulong base = ulong(b) * sB + ulong(od * 2) * sD + ulong(oh * 2) * sH
                 + ulong(ow * 2) * sW + cg * 4;
    auto load4 = [&](ulong p) {
        return float4(values[p], values[p + 1], values[p + 2], values[p + 3]);
    };
    // Sequential tap order matches MLX's AvgPool3d(2, 2, 2) bit for bit.
    float4 acc = load4(base);
    acc += load4(base + sW);
    acc += load4(base + sH);
    acc += load4(base + sH + sW);
    acc += load4(base + sD);
    acc += load4(base + sD + sW);
    acc += load4(base + sD + sH);
    acc += load4(base + sD + sH + sW);
    ((device float4*)out)[idx] = acc / 8.0f;
"""


@lru_cache(maxsize=1)
def _project_kernel() -> MetalKernel:
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_project_2x2x2", input_names=["values", "weight", "bias"],
        output_names=["out"], source=_PROJECT_SOURCE, compile_options={"math_mode": "safe"},
    )


def project_2x2x2(values: array, weight: array, bias: array) -> array | None:
    """Write disjoint FP32 decoder blocks directly, without a projected volume."""
    mx, _ = import_mlx()
    if values.ndim != 5 or values.shape[0] not in (1, 2, 4) or values.shape[-1] not in (64, 128):
        return None
    batch, depth, height, width, channels = values.shape
    spatial = depth * height * width
    outputs = channels // 2
    if (
        spatial < 32**3 or spatial % 16 or batch * spatial * 8 * outputs >= 2**32
        or weight.shape != (outputs, 2, 2, 2, channels) or bias.shape != (outputs,)
        or not values.dtype == weight.dtype == bias.dtype == mx.float32
    ):
        return None
    # The disjoint 2x2x2 writes double depth without reading neighbors, so
    # consecutive samples can share the flattened depth index.
    return _project_kernel()(
        inputs=[values, weight, bias],
        template=[("H", height), ("W", width), ("C", channels), ("O", outputs)],
        grid=(batch * spatial * 2, 8 * outputs // 32, 1), threadgroup=(32, 1, 1),
        output_shapes=[(batch, 2 * depth, 2 * height, 2 * width, outputs)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=1)
def _kernels() -> tuple[MetalKernel, MetalKernel]:
    """Build the 3-D transpose-conv unpack and 2x2x2 average-pool kernels."""
    mx, _ = import_mlx()
    unpack = mx.fast.metal_kernel(
        name="nnunet_unpack_conv_transpose_3d",
        input_names=["projected", "bias"],
        output_names=["out"],
        source=_UNPACK_TRANSPOSE_SOURCE,
        compile_options={"math_mode": "safe"},
    )
    pool2 = mx.fast.metal_kernel(
        name="nnunet_avg_pool3d_2x2x2",
        input_names=["values"],
        output_names=["out"],
        source=_AVG_POOL3D_2X2X2_SOURCE,
        compile_options={"math_mode": "safe"},
    )
    return unpack, pool2


def unpack_conv_transpose_3d(
    projected: array,
    bias: array | None,
    *,
    batch: int,
    spatial: tuple[int, int, int],
    kernel: tuple[int, int, int],
    out_channels: int,
) -> array:
    """Interleave ``(B*D*H*W, kD*kH*kW*C)`` blocks into ``(B, D*kD, H*kH, W*kW, C)`` float32.

    Reads float16 or float32 projections with channels innermost, casts to float32,
    and optionally adds per-channel bias in one pass. Requires ``out_channels % 4 == 0``.
    """
    mx, _ = import_mlx()
    if batch < 1 or min(spatial) < 1 or min(kernel) < 1 or out_channels < 4 or out_channels % 4:
        raise ContractError(
            "unpack conv transpose requires positive shapes and out_channels divisible by 4"
        )
    depth, height, width = spatial
    kd, kh, kw = kernel
    expected_shape = (batch * depth * height * width, kd * kh * kw * out_channels)
    if projected.ndim != 2 or projected.shape != expected_shape:
        raise ContractError("unpack conv transpose projected shape does not match geometry")
    if projected.dtype not in (mx.float16, mx.float32):
        raise ContractError("unpack conv transpose requires float16 or float32 projections")
    if bias is not None and (
        bias.shape != (out_channels,) or bias.dtype not in (mx.float16, mx.float32)
    ):
        raise ContractError("unpack conv transpose bias must match out_channels and float dtype")
    total = batch * depth * height * width * kd * kh * kw * out_channels
    if total >= 2**32:
        raise ContractError("unpack conv transpose exceeds uint32 buffer bound")
    unpack, _ = _kernels()
    bias_buf = mx.zeros((1,), dtype=mx.float32) if bias is None else bias
    total4 = total // 4
    return unpack(
        inputs=[projected, bias_buf],
        template=[
            ("B", batch),
            ("D", depth),
            ("H", height),
            ("W", width),
            ("C", out_channels),
            ("KD", kd),
            ("KH", kh),
            ("KW", kw),
            ("HAS_BIAS", bias is not None),
        ],
        grid=(total4, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, depth * kd, height * kh, width * kw, out_channels)],
        output_dtypes=[mx.float32],
    )[0]


def avg_pool3d_2x2x2(values: array) -> array:
    """Apply nonoverlapping 2x2x2 float32 average pooling on Metal in MLX tap order."""
    mx, _ = import_mlx()
    if values.ndim != 5 or min(values.shape) < 1:
        raise ContractError("2x2x2 average pool requires a non-empty 5-D tensor")
    if values.dtype != mx.float32:
        raise ContractError("2x2x2 average pool requires float32 input")
    batch, depth, height, width, channels = values.shape
    if channels % 4:
        raise ContractError("2x2x2 average pool requires channels divisible by 4")
    if depth < 2 or height < 2 or width < 2 or depth % 2 or height % 2 or width % 2:
        raise ContractError("2x2x2 average pool requires even spatial dimensions >= 2")
    if values.size >= 2**32:
        raise ContractError("2x2x2 average pool exceeds uint32 buffer bound")
    _, pool2 = _kernels()
    od, oh, ow = depth // 2, height // 2, width // 2
    total4 = batch * od * oh * ow * (channels // 4)
    return pool2(
        inputs=[values],
        template=[
            ("B", batch),
            ("D", depth),
            ("H", height),
            ("W", width),
            ("OD", od),
            ("OH", oh),
            ("OW", ow),
            ("C", channels),
        ],
        grid=(total4, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, od, oh, ow, channels)],
        output_dtypes=[mx.float32],
    )[0]
