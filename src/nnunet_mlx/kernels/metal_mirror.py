"""Accumulate three-class FP32 predictions directly in the original tile coordinates."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array


_SOURCE = r"""
const uint v = thread_position_in_grid.x;
if (v >= D * H * W) return;
const uint flags = bits[0], x = v % W, y = (v / W) % H, z = v / (W * H);
const uint ix = flags & 4 ? W - 1 - x : x;
const uint iy = flags & 2 ? H - 1 - y : y;
const uint iz = flags & 1 ? D - 1 - z : z;
const uint src = ((iz * H + iy) * W + ix) * 3;
for (ushort c = 0; c < 3; ++c) {
    float total = previous[v * 3 + c] + scores[src + c];
    result[v * 3 + c] = LAST ? total * 0.125f : total;
}
"""


@cache
def _kernel() -> MetalKernel:
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_inverse_add", input_names=["scores", "previous", "bits"],
        output_names=["result"], source=_SOURCE, compile_options={"math_mode": "safe"},
    )


def add_mirrored_view(previous: array, scores: array, axes: tuple[int, ...]) -> array:
    """Add one view. Only the last, three-axis flip divides the sum by eight."""
    mx, _ = import_mlx()
    if (
        scores.ndim != 5 or scores.shape[0] != 1 or scores.shape[-1] != 3
        or not 0 < scores.size <= 2**32 or scores.shape != previous.shape
        or not scores.dtype == previous.dtype == mx.float32
    ):
        raise ContractError("expected matching single-tile FP32 logits with three classes")
    if (
        any(isinstance(axis, bool) or axis not in (0, 1, 2) for axis in axes)
        or len(axes) != len(set(axes))
    ):
        raise ContractError("mirrored view axes must be unique values in {0, 1, 2}")
    _, depth, height, width, _ = scores.shape
    mask = sum(1 << axis for axis in axes)
    return _kernel()(
        inputs=[scores, previous, mx.array([mask], dtype=mx.uint32)],
        template=[("D", depth), ("H", height), ("W", width), ("LAST", mask == 7)],
        grid=(depth * height * width, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[scores.shape], output_dtypes=[mx.float32],
    )[0]
