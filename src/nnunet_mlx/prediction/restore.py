"""Memory-bounded restoration helpers for class-based nnU-Net outputs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from math import prod

import numpy as np
import numpy.typing as npt

from nnunet_mlx.data.resampling import (
    nearest_axis_runs,
    plan_separate_axis,
    resample_probabilities_or_data,
    resize_plane,
    resize_worker_count,
)
from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import ResamplingContract

type HostArray = npt.NDArray[np.generic]

# Thread count for per-plane and per-channel restoration (scipy/skimage release the GIL).
PARALLEL_SEPARATE_Z_WORKERS = 4
_MINIMUM_PARALLEL_CLASSES = 8
_MINIMUM_PARALLEL_WORK = 4_000_000


def resample_class_logits_argmax_parallel(
    logits: HostArray,
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    contract: ResamplingContract,
    *,
    automatic: bool = False,
) -> npt.NDArray[np.uint16]:
    """Restore finite CXYZ logits to the first-maximum uint16 labels on the target grid.

    Nearest separate-axis spline plans restore each selected source plane once.
    With ``automatic``, this path also requires enough classes and in-plane work.
    Other plans resample one full class at a time into an ordered maximum.
    """

    values = np.asarray(logits)
    if values.ndim != 4 or any(dim < 1 for dim in values.shape):
        raise ContractError("class-logit restoration requires non-empty CXYZ logits")
    if (
        values.dtype.kind == "c"
        or not np.issubdtype(values.dtype, np.floating)
        or not np.isfinite(values).all()
    ):
        raise ContractError("class-logit restoration requires finite floating-point values")
    if values.shape[0] > np.iinfo(np.uint16).max + 1:
        raise ContractError("class-logit restoration exceeds the uint16 label range")
    target_shape = tuple(int(value) for value in new_shape)
    if len(target_shape) != 3 or any(value < 1 for value in target_shape):
        raise ContractError("class-logit restoration requires three positive target dimensions")

    # Plane streaming uses the spline resampler's grid, not Torch's FP32 grid.
    if (
        contract.function_name == "resample_data_or_seg_to_shape"
        and contract.order_z == 0 and values.shape[1:] != target_shape
        and (not automatic or values.shape[0] >= _MINIMUM_PARALLEL_CLASSES)
    ):
        axis = plan_separate_axis(current_spacing, new_spacing, contract)
        if axis is not None:
            in_plane_voxels = prod(target_shape[:axis] + target_shape[axis + 1 :])
            work = values.shape[0] * values.shape[axis + 1] * in_plane_voxels
            if not automatic or work >= _MINIMUM_PARALLEL_WORK:
                return separate_plane_argmax(values, target_shape, axis, order=contract.order)
    return _ordered_argmax(
        resample_probabilities_or_data(
            values[index : index + 1], target_shape, current_spacing, new_spacing, contract,
        )[0]
        for index in range(values.shape[0])
    )


def separate_plane_argmax(
    values: HostArray,
    target_shape: tuple[int, ...],
    axis: int,
    *,
    order: int,
) -> npt.NDArray[np.uint16]:
    """Resize and reduce one target plane at a time for a separate axis.

    ``values`` is ``(C, X, Y, Z)``; ``axis`` is the spatial axis resampled separately
    with nearest-neighbor indices (``order_z == 0``) while the other two axes are
    resized with spline ``order``. Returns uint16 argmax labels of shape ``target_shape``.
    """

    raw = np.asarray(values)
    if raw.ndim != 4 or any(dim < 1 for dim in raw.shape):
        raise ContractError("class-logit restoration requires non-empty CXYZ logits")
    if raw.dtype.kind == "c" or not np.issubdtype(raw.dtype, np.floating):
        raise ContractError("class-logit restoration requires finite floating-point values")
    if len(target_shape) != 3 or any(dim < 1 for dim in target_shape):
        raise ContractError("class-logit restoration requires three positive target dimensions")
    if not 0 <= axis < 3:
        raise ContractError(f"invalid separate restoration axis {axis}")
    in_plane_shape = target_shape[:axis] + target_shape[axis + 1 :]
    source_planes = np.moveaxis(raw, axis + 1, 0)
    runs = nearest_axis_runs(len(source_planes), target_shape[axis])
    output = np.empty(target_shape, dtype=np.uint16)
    output_planes = np.moveaxis(output, axis, 0)

    def restore_plane(run: tuple[int, slice]) -> None:
        """Resize one source plane and select the winning class per pixel."""
        source, target = run
        output_planes[target] = _ordered_argmax(
            resize_plane(plane, in_plane_shape, order=order) for plane in source_planes[source]
        )

    working_set = (24 * (raw[0].size // raw.shape[axis + 1])
                   + 64 * int(np.prod(in_plane_shape)))
    worker_count = min(PARALLEL_SEPARATE_Z_WORKERS,
                       resize_worker_count(len(runs), working_set,
                                           retained_bytes=output.nbytes))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for _ in executor.map(restore_plane, runs):
            pass
    return output


def _ordered_argmax(
    channels: Iterable[npt.NDArray[np.float32]],
) -> npt.NDArray[np.uint16]:
    """Select the first maximum at each voxel from a nonempty stream of scores."""
    remaining = iter(channels)
    first = next(remaining)
    best_values = first.copy()
    segmentation = np.zeros(first.shape, dtype=np.uint16)
    for channel_index, current in enumerate(remaining, start=1):
        better = current > best_values
        np.copyto(best_values, current, where=better)
        np.copyto(segmentation, np.uint16(channel_index), where=better)
    return segmentation
