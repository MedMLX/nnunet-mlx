"""Bit-exact Metal inference kernels for residual 3-D U-Net pooling and upsampling."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array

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
    unpack, _ = _kernels()
    depth, height, width = spatial
    kd, kh, kw = kernel
    bias_buf = mx.zeros((1,), dtype=mx.float32) if bias is None else bias
    total4 = batch * depth * height * width * kd * kh * kw * (out_channels // 4)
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
    _, pool2 = _kernels()
    batch, depth, height, width, channels = values.shape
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
