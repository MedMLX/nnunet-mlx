"""Ordered Gaussian weight sums for the completed planes of a 3-D label slab."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array

_ROW_VOXELS = 32_768

_SOURCE = r"""
uint first = dims[0];
uint N = dims[1];
uint X = dims[2];
uint Y = dims[3];
uint i = thread_position_in_grid.x + thread_position_in_grid.y * ROW;
if (i >= N) return;
uint x = i % X;
uint y = (i / X) % Y;
uint z = (i / (Y * X)) + first;
float sum = 0.0f;
for (uint zi = zcover[2 * z]; zi < zcover[2 * z + 1]; ++zi) {
    uint oz = z - zsteps[zi];
    for (uint yi = ycover[2 * y]; yi < ycover[2 * y + 1]; ++yi) {
        uint oy = y - ysteps[yi];
        uint offset = (oz * PY + oy) * PX;
        for (uint xi = xcover[2 * x]; xi < xcover[2 * x + 1]; ++xi) {
            uint ox = x - xsteps[xi];
            sum += weights[offset + ox];
        }
    }
}
totals[i] = sum;
"""


@cache
def _kernel() -> MetalKernel:
    """Build the native Metal path for summing weights over covering windows."""
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_mlx_gaussian_slab",
        input_names=["weights", "zsteps", "ysteps", "xsteps",
                     "zcover", "ycover", "xcover", "dims"],
        output_names=["totals"], source=_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def gaussian_slab_weights(
    steps: tuple[tuple[int, ...], ...],
    spatial: tuple[int, ...],
    patch: tuple[int, ...],
    weights: array,
) -> Callable[[int, int], array]:
    """Return a float32 denominator for each completed [first, stop) depth range.

    Inputs are the padded 3-D shape, sorted tile starts per axis, patch shape,
    and DHW1 Gaussian weights. The caller bounds the device indexes. Iteration
    follows depth, height, width order and counts repeated rounded starts, so
    each voxel observes the same additions as the ordered tile updates.
    """
    mx, _ = import_mlx()
    if len(spatial) != 3 or len(patch) != 3 or min(*spatial, *patch) < 1:
        raise ContractError("Gaussian slab weights require positive 3-D spatial and patch shapes")
    depth, height, width = spatial
    starts = [np.asarray(axis, dtype=np.int32) for axis in steps]
    limits: list[npt.NDArray[np.uint32]] = []
    for axis_steps, size, span in zip(starts, spatial, patch, strict=True):
        voxels = np.arange(size, dtype=np.int32)
        first = np.searchsorted(axis_steps, voxels - span + 1, side="left")
        stop = np.searchsorted(axis_steps, voxels, side="right")
        limits.append(np.stack((first, stop), axis=1).astype(np.uint32))
    geometry = [mx.array(values) for values in (*starts, *limits)]

    def slab(first: int, stop: int) -> array:
        """Gather just the denominator planes consumed by this finalization."""
        if first < 0 or stop <= first or stop > depth:
            raise ContractError("Gaussian slab depth bounds exceed the padded volume")
        shape = (stop - first, height, width, 1)
        count = (stop - first) * height * width
        if count >= 2**32:
            raise ContractError("Gaussian slab exceeds uint32 voxel indexing")
        columns = (min(count, _ROW_VOXELS) + 127) // 128 * 128
        dims = mx.array([first, count, width, height], dtype=mx.uint32)
        return _kernel()(
            inputs=[weights, *geometry, dims],
            template=[("ROW", _ROW_VOXELS), ("PX", patch[2]), ("PY", patch[1])],
            grid=(columns, (count + _ROW_VOXELS - 1) // _ROW_VOXELS, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[shape], output_dtypes=[mx.float32], stream=mx.gpu,
        )[0]

    return slab
