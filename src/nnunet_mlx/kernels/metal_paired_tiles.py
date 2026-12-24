"""Ordered FP32 Gaussian accumulation for 3-D grids with two tiles across."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array


_SOURCE = r"""
#pragma clang fp contract(off)
uint xc = thread_position_in_grid.x, x = xc / C, c = xc % C;
uint y = thread_position_in_grid.y, z = thread_position_in_grid.z + geometry[3];
uint height = geometry[0], width = geometry[1], dy = y - geometry[2];
ulong plane = ulong(height) * width, yx = ulong(y) * width + x;
float score = 0.0f, count = 0.0f;
if (z < geometry[4]) {
    ulong voxel = z * plane + yx;
    score = previous[voxel * C + c];
    count = previous_count[voxel];
}
if (dy < PH) {
    ulong row = (ulong(z) * PH + dy) * PW;
    if (x < PW) {
        ulong i = row + x;
        score += left[i * C + c] * gaussian[i];
        count += gaussian[i];
    }
    uint dx = x - (width - PW);
    if (dx < PW) {
        ulong i = row + dx;
        score += right[i * C + c] * gaussian[i];
        count += gaussian[i];
    }
}
ulong out_voxel = thread_position_in_grid.z * plane + yx;
scores[out_voxel * C + c] = score;
if (c == 0) counts[out_voxel] = count;
"""


@cache
def _kernel() -> MetalKernel:
    """Compile separate FP32 multiplication and addition, matching ordered scatter-add."""
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_mlx_paired_tiles",
        input_names=["left", "right", "gaussian", "previous", "previous_count", "geometry"],
        output_names=["scores", "counts"], source=_SOURCE, compile_options={"math_mode": "safe"},
    )


def accumulate_paired_tiles(
    steps: tuple[tuple[int, ...], ...], spatial: tuple[int, ...], patch: tuple[int, ...],
    classes: int, gaussian: array, chunk: int, forward: Callable[[tuple[slice, ...]], array],
    finalize: Callable[[int, int, array, array], None],
) -> None:
    """Blend two width tiles per row, retaining only unfinished depth planes between bands.

    The two width starts are zero and width minus patch width. Rows and depth
    starts run in prediction order, including repeated starts. Each output voxel
    receives the previous FP32 sum followed by the left and right contributions.
    """
    mx, _ = import_mlx()
    depth, height, width = spatial
    pd, ph, pw = patch
    empty = mx.array([0], dtype=mx.float32)
    previous = previous_count = empty
    retained = 0
    kernel = _kernel()

    def blend(left: array, right: array, y: int, first: int, stop: int) -> tuple[array, array]:
        """Read retained planes and produce just the requested depth interval."""
        geometry = mx.array([height, width, y, first, retained], dtype=mx.uint32)
        shape = (stop - first, height, width)
        scores, counts = kernel(
            inputs=[left, right, gaussian, previous, previous_count, geometry],
            template=[("C", classes), ("PH", ph), ("PW", pw)],
            grid=(width * classes, height, stop - first),
            threadgroup=(min(256, width * classes), 1, 1),
            output_shapes=[(*shape, classes), (*shape, 1)],
            output_dtypes=[mx.float32, mx.float32], stream=mx.gpu,
        )
        return scores, counts

    for band, origin in enumerate(steps[0]):
        following = steps[0][band + 1] if band + 1 < len(steps[0]) else depth
        for row, y in enumerate(steps[1]):
            region = (slice(origin, origin + pd), slice(y, y + ph))
            # squeeze is a view; an integer index would copy each tile's scores.
            left = forward((*region, slice(0, pw))).squeeze(0)
            mx.eval(left)
            right = forward((*region, slice(width - pw, width))).squeeze(0)
            mx.eval(right)

            # Later rows still touch the whole band. Only the last row can emit planes.
            completed = following - origin if row + 1 == len(steps[1]) else 0
            for first in range(0, completed, chunk):
                stop = min(completed, first + chunk)
                scores, counts = blend(left, right, y, first, stop)
                finalize(origin + first, origin + stop, scores, counts)
                del scores, counts
            if completed < pd:
                previous, previous_count = blend(left, right, y, completed, pd)
                mx.eval(previous, previous_count)
            else:
                previous = previous_count = empty
            retained = pd - completed
            del left, right
