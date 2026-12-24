"""Torch-free nnU-Net v2 spline and Metal Torch-grid resampling."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import import_module
from itertools import pairwise, product
from math import prod
from typing import TYPE_CHECKING, Literal, cast, overload

import numpy as np
import numpy.typing as npt

from nnunet_mlx.contracts import parse_number
from nnunet_mlx.errors import ContractError
from nnunet_mlx.host import resize_memory_bytes, resize_thread_limit
from nnunet_mlx.plans import ResamplingContract, SegmentationTieBreak

if TYPE_CHECKING:
    from mlx.core import array
    from scipy.sparse import csr_matrix


type FloatArray = npt.NDArray[np.float32]
type HostArray = npt.NDArray[np.generic]

ANISOTROPY_THRESHOLD = 3.0
# SciPy's spline zoom releases the GIL, so independent channels and slices resize
# in parallel threads with unchanged results. Whole-volume channels run
# concurrently only while their float64 working sets fit the host-derived
# resize budget (a quarter of RAM); thread counts follow the CPU count or
# NNUNET_MLX_RESIZE_THREADS (all CPUs: 18 threads resampled 512x512x800 1.5x faster
# than 8 on an 18-core M5 Max, bit-identical, perfkit);
# larger volumes stay sequential so peak memory matches one channel at a time.
# Three float64 coordinate arrays take 6 MiB per worker at this slab size.
_SPLINE_SLAB_VOXELS = 1 << 18
_SPLINE_PREFILTER_PAD = 12
_CUBIC_HALO = 2


def resize_worker_count(count: int, working_set_bytes: int, *, retained_bytes: int = 0) -> int:
    """Bound concurrent resize jobs by CPU count and estimated float64 working sets.

    The caller retains shared result/intermediate arrays once and reserves the
    remaining resize budget per job. One job still runs when a single resize is
    larger than the budget; the budget limits concurrency rather than case size.
    """
    available = max(0, resize_memory_bytes() - retained_bytes)
    return max(1, min(count, resize_thread_limit(), available // max(1, working_set_bytes)))


def compute_new_shape(
    old_shape: Sequence[int],
    old_spacing: Sequence[float],
    new_spacing: Sequence[float],
) -> tuple[int, ...]:
    """Round ``old_size * old_spacing / new_spacing`` for each 2-D or 3-D axis.

    Spacings must be finite and positive, and input sizes positive. Python's
    rounding is used; an extreme spacing ratio can produce a zero output size,
    which the resampling functions subsequently reject.
    """
    if not (len(old_shape) == len(old_spacing) == len(new_spacing) and len(old_shape) in (2, 3)):
        raise ContractError("shape and spacing ranks must match in 2-D or 3-D")
    for spacing in (*old_spacing, *new_spacing):
        parse_number(spacing, name="spacing")
    if any(size < 1 for size in old_shape) or any(
        spacing <= 0 for spacing in (*old_spacing, *new_spacing)
    ):
        raise ContractError("resampling shape and spacing values must be positive")
    return tuple(
        round(old / new * size)
        for old, new, size in zip(old_spacing, new_spacing, old_shape, strict=True)
    )


@overload
def resample_probabilities_or_data(
    data: npt.NDArray[np.generic], new_shape: Sequence[int],
    current_spacing: Sequence[float], new_spacing: Sequence[float],
    contract: ResamplingContract, *, prefer_mlx: Literal[False] = False,
) -> FloatArray: ...


@overload
def resample_probabilities_or_data(
    data: npt.NDArray[np.generic], new_shape: Sequence[int],
    current_spacing: Sequence[float], new_spacing: Sequence[float],
    contract: ResamplingContract, *, prefer_mlx: bool,
) -> FloatArray | array: ...


def resample_probabilities_or_data(
    data: npt.NDArray[np.generic],
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    contract: ResamplingContract,
    *, prefer_mlx: bool = False,
) -> FloatArray | array:
    """Resample finite floating ``(C, X, Y, Z)`` data to a contiguous float32 array.

    Spacing and the plan's separate-axis policy choose whole-volume or separate-axis
    interpolation. No anti-aliasing is applied; an unchanged shape still casts to FP32.
    The function name selects spline interpolation or the Torch sampling grid.
    With ``prefer_mlx``, changed-shape Torch plans retain their result on Metal;
    other paths return host arrays.
    A cast or interpolation producing non-finite values raises ``ContractError``.

    Spline interpolation is computed in float64 and rounded once to the input's
    precision, as upstream stores it into a buffer of the input dtype: float16
    logits from nnU-Net's half-precision accumulation come back rounded to
    float16 (returned as float32), which decides near-tie labels. The Torch
    resampler interpolates in float32 for any input, so it does not round to half.
    """

    values = np.asarray(data)
    target_shape = tuple(int(value) for value in new_shape)
    if values.ndim != 4 or len(target_shape) != 3:
        raise ContractError("default nnU-Net resampling requires CXYZ arrays")
    if not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
        raise ContractError("resampling requires finite floating-point values")
    if any(size < 1 for size in (*values.shape, *target_shape)):
        raise ContractError("resampling input and target dimensions must be positive")
    source_spacing = validate_spacing(current_spacing, name="current spacing")
    target_spacing = validate_spacing(new_spacing, name="new spacing")
    if values.shape[1:] == target_shape:
        with np.errstate(over="ignore"):
            result = np.ascontiguousarray(values, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ContractError("resampling produced non-finite values")
        return result
    _, axis = separate_z_axis(
        source_spacing,
        target_spacing,
        force=contract.force_separate_z,
        threshold=contract.separate_z_anisotropy_threshold,
    )
    output_dtype = np.float16 if values.dtype == np.float16 else np.float32
    slab_depth = max(1, _SPLINE_SLAB_VOXELS // (target_shape[1] * target_shape[2]))
    if contract.function_name == "resample_torch_fornnunet":
        device_result = _resample_torch(
            values, target_shape, axis=axis, contract=contract, is_seg=False,
        )
        if prefer_mlx:
            from nnunet_mlx.runtime import import_mlx

            mx, _ = import_mlx()
            if not bool(mx.all(mx.isfinite(device_result)).item()):
                raise ContractError("resampling produced non-finite values")
            return device_result
        result = np.asarray(device_result, dtype=np.float32)
    elif axis is not None:
        result = _resample_separate_z(values, target_shape, axis=axis, contract=contract,
                                      dtype=output_dtype, label_data=False)
    elif (contract.order in (1, 3) and values.dtype == np.dtype(output_dtype)
          and target_shape[0] > slab_depth and resize_thread_limit() > 1):
        result = np.empty((len(values), *target_shape), dtype=np.float32)
        channels = values.astype(output_dtype, copy=False)
        for channel, destination in zip(channels, result, strict=True):
            _resize_volume_slabs(channel, destination, contract.order, slab_depth)
    else:
        result = np.empty((len(values), *target_shape), dtype=output_dtype)
        # Float64 input copy, spline coefficients and output per channel.
        working_set = 16 * values[0].size + 8 * int(np.prod(target_shape))
        workers = resize_worker_count(len(values), working_set, retained_bytes=result.nbytes)

        def resize(index: int) -> None:
            """Resize one channel into its slot of the preallocated result."""
            result[index] = _resize_channel(
                values[index], target_shape, order=contract.order, dtype=output_dtype
            )

        _run_indexed(resize, len(values), workers)
    if not np.isfinite(result).all():
        raise ContractError("resampling produced non-finite values")
    return np.ascontiguousarray(result, dtype=np.float32)


def _resize_volume_slabs(
    channel: npt.NDArray[np.float16 | np.float32], output: FloatArray, order: int, slab_depth: int,
) -> None:
    """Sample skimage's half-pixel grid into disjoint slabs with SciPy.

    Cubic splines need the whole channel to establish their coefficients.
    Linear interpolation needs only the source planes bracketing each slab.
    Half logits round from float64 to half before storage in the float32 result.
    """
    sample = _map_coordinates()
    source: HostArray = channel
    lower, upper = channel.min(), channel.max()
    half = channel.dtype == np.float16
    axes = tuple(_axis_coordinates(old, new)
                 for old, new in zip(channel.shape, output.shape, strict=True))
    if order == 3:
        # Round on SciPy's padded grid before shifting to the retained coefficients.
        axes = tuple(axis + _SPLINE_PREFILTER_PAD - (_SPLINE_PREFILTER_PAD - _CUBIC_HALO)
                     for axis in axes)
        coefficients = _cubic_coefficients(channel)
        # Bound the source depth covered by each block of output planes.
        if not half and output.shape[0] >= 16 and 2 * output.shape[0] >= channel.shape[0]:
            _sample_cubic_strips(coefficients, output, axes, np.float32(lower), np.float32(upper))
            return
        source = coefficients

    def resize_slab(index: int) -> None:
        """Write one output slab, retaining upstream's clipping and cast order."""
        start = index * slab_depth
        stop = min(start + slab_depth, output.shape[0])
        planes = axes[0][start:stop]
        data = source
        if order == 1:
            first = max(0, int(np.floor(planes[0])))
            last = min(source.shape[0], int(np.floor(planes[-1])) + 2)
            data = source[first:last].astype(np.float32, copy=False)
            planes = planes - first
        coords = np.empty((3, stop - start, *output.shape[1:]), dtype=np.float64)
        coords[0] = planes[:, None, None]
        coords[1] = axes[1][None, :, None]
        coords[2] = axes[2][None, None, :]
        dest = output[start:stop]
        sampled = np.empty(dest.shape, dtype=np.float64) if half else dest
        sample(data, coords, output=sampled, order=order, mode="nearest", prefilter=False)
        np.clip(sampled, lower, upper, out=sampled)
        if half:
            dest[:] = sampled.astype(np.float16)

    count = (output.shape[0] + slab_depth - 1) // slab_depth
    workers = resize_thread_limit()
    if order == 3 and count >= 16:
        # Cubic sampling scales beyond the filter pool on large scans. Bound
        # the extra coordinate grids and optional float64 output per worker.
        slab_bytes = slab_depth * prod(output.shape[1:]) * (32 if half else 24)
        available = resize_memory_bytes() - source.nbytes - output.nbytes
        workers = max(1, min(resize_thread_limit(), available // slab_bytes))
    _run_indexed(resize_slab, count, workers)


def _cubic_projection(
    size: int, axis: npt.NDArray[np.float64],
) -> tuple[csr_matrix[np.float64], npt.NDArray[np.intp]]:
    """Build four weights per output coordinate in increasing input index order."""
    from scipy.sparse import csr_matrix

    sample = _map_coordinates()
    first = np.floor(axis).astype(np.intp) - 1
    indices = first[:, None] + np.arange(4, dtype=np.intp)
    # Each support spans four consecutive positions in the padded coefficients.
    # Periodic indicators recover SciPy's weights without reimplementing its basis.
    residue = np.arange(size) % 4
    weights = np.stack([
        sample((residue == i).astype(np.float64), axis[None], order=3,
               mode="nearest", prefilter=False)
        for i in range(4)
    ], axis=1)
    ordered = np.asarray(np.take_along_axis(weights, indices % 4, axis=1), dtype=np.float64)
    offsets = np.arange(len(axis) + 1, dtype=np.intp) * 4
    matrix = csr_matrix((ordered.ravel(), indices.ravel(), offsets), shape=(len(axis), size))
    return matrix, first


def _sample_cubic_strips(
    source: npt.NDArray[np.float64], output: FloatArray,
    axes: tuple[npt.NDArray[np.float64], ...], lower: np.float32, upper: np.float32,
) -> None:
    """Sample bounded blocks along each axis, resolving uncertain FP32 rounding in 3D."""
    sample = _map_coordinates()
    z, y, x = axes
    z_map, z_first = _cubic_projection(source.shape[0], z)
    y_map, y_first = _cubic_projection(source.shape[1], y)
    x_map, _ = _cubic_projection(source.shape[2], x)
    # The direct sum has 3 products and at most 64 additions along each path.
    # Three separate four-tap sums have 3 products and at most 12 additions.
    # The weights have unit total mass. Include both errors and endpoint rounding.
    magnitude = max(abs(float(source.min())), abs(float(source.max())))
    radius = 128 * np.finfo(np.float64).eps * magnitude

    threads = resize_thread_limit()
    rows = (len(y) + threads - 1) // threads
    depth = min(len(z), 32)

    def span(count: int, old: int, new: int) -> int:
        """Bound the input support of a consecutive run on the half-pixel grid."""
        return min(old, 4 + ((count - 1) * (old - 4) + new - 1) // new)

    def block_size() -> int:
        """Cover source, intermediate and destination extents for one worker."""
        d = max(depth, span(depth, source.shape[0], len(z)))
        h = max(rows, span(rows, source.shape[1], len(y)))
        return d * h * max(source.shape[2], len(x))

    while block_size() > 1 << 21 and (rows > 1 or depth > 1):
        if rows > 1:
            rows //= 2
        else:
            depth //= 2
    # Reserve copies for transposes and for a direct check of every output voxel.
    available = resize_memory_bytes() - source.nbytes - output.nbytes
    workers = max(1, min(threads, available // (128 * block_size())))

    def project(
        matrix: csr_matrix[np.float64], lines: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply a sparse four-tap filter to a dense batch of scan lines."""
        return np.asarray(matrix @ lines, dtype=np.float64)

    def strip(index: int) -> None:
        row = index * rows
        end = min(row + rows, len(y))
        top, bottom = int(y_first[row]), int(y_first[end - 1]) + 4
        height_map = y_map[row:end, top:bottom]
        for start in range(0, len(z), depth):
            stop = min(start + depth, len(z))
            front, back = int(z_first[start]), int(z_first[stop - 1]) + 4
            block = source[front:back, top:bottom]
            # Put the current axis first so each sparse row combines four dense strips.
            lines = block.swapaxes(0, 1).reshape(bottom - top, -1)
            vertical = project(height_map, lines)
            horizontal = project(x_map, vertical.reshape(-1, source.shape[2]).T)
            planes = horizontal.reshape(len(x), end - row, back - front).T
            sampled = project(z_map[start:stop, front:back], planes.reshape(back - front, -1))
            dest = output[start:stop, row:end]
            value = sampled.reshape(dest.shape)
            with np.errstate(over="ignore"):
                dest[:] = value - radius
                high = (value + radius).astype(np.float32)
            # Agreeing endpoint bits certify the direct result, including signed zero.
            uncertain = dest.view(np.uint32) != high.view(np.uint32)
            if uncertain.any():
                iz, iy, ix = np.unravel_index(np.flatnonzero(uncertain), uncertain.shape)
                coords = np.stack((z[iz + start], y[iy + row], x[ix]))
                dest[iz, iy, ix] = sample(
                    source, coords, output=np.float32, order=3, mode="nearest", prefilter=False,
                )
            np.clip(dest, lower, upper, out=dest)

    _run_indexed(strip, (len(y) + rows - 1) // rows, workers)


def _cubic_coefficients(channel: HostArray) -> npt.NDArray[np.float64]:
    """Run SciPy's padded filter in axis order, keeping the reachable taps."""
    if not channel.size:
        raise ContractError("cubic filtering requires nonempty source axes")
    halo, pad = _CUBIC_HALO, _SPLINE_PREFILTER_PAD
    inside, retained = slice(halo, -halo), slice(pad - halo, halo - pad)
    coefficients = np.empty(tuple(size + 2 * halo for size in channel.shape), dtype=np.float64)
    spline_filter = cast(
        Callable[..., npt.NDArray[np.float64]], import_module("scipy.ndimage").spline_filter1d
    )

    def filter_axis(source: HostArray, destination: npt.NDArray[np.float64], axis: int) -> None:
        """Filter disjoint strips of complete, contiguous lines along one axis."""
        lines, result = np.moveaxis(source, axis, -1), np.moveaxis(destination, axis, -1)
        plane_voxels = lines.shape[1] * (lines.shape[2] + 2 * pad)
        width = max(1, _SPLINE_SLAB_VOXELS // plane_voxels)

        def filter_strip(index: int) -> None:
            strip = slice(index * width, (index + 1) * width)
            padded = np.pad(lines[strip], ((0, 0), (0, 0), (pad, pad)), mode="edge")
            padded = np.ascontiguousarray(padded, dtype=np.float64)
            spline_filter(padded, order=3, axis=-1, output=padded, mode="nearest")
            result[strip] = padded[..., retained]

        count = (len(lines) + width - 1) // width
        workers = resize_worker_count(count, 16 * width * plane_voxels,
                                      retained_bytes=coefficients.nbytes)
        _run_indexed(filter_strip, count, workers)

    source = channel
    for axis in range(3):
        # Filtering a line is independent of padding and trimming on other axes.
        destination = coefficients[(slice(None),) * (axis + 1) + (inside,) * (2 - axis)]
        filter_axis(source, destination, axis)
        source = destination
    return coefficients


def resample_segmentation(
    segmentation: HostArray,
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    contract: ResamplingContract,
) -> HostArray:
    """Resample integer ``(C, X, Y, Z)`` labels, retaining their dtype.

    The plan selects interpolation and separate-axis behavior; the returned array is
    contiguous. Equal shapes bypass interpolation but not spacing validation.
    For the spline resampler, explicit ``seg_tiebreak`` modes select label-indicator
    maxima in every pass. Without that field, in-plane ties use ``nearest`` and
    separate-axis interpolation with ``order_z > 0`` retains the pinned ``> 0.5``
    threshold; unassigned positions remain 0, even when 0 was absent from the input.
    Torch-style plans instead compare scale-1000, float16-quantized indicators and
    default to ``nearest`` in both passes; labels must be in [-1, 32767].
    """

    values = np.asarray(segmentation)
    target_shape = tuple(int(value) for value in new_shape)
    if values.ndim != 4 or len(target_shape) != 3:
        raise ContractError("default segmentation resampling requires CXYZ arrays")
    if not np.issubdtype(values.dtype, np.integer):
        raise ContractError("segmentation resampling requires integer labels")
    integer_values = cast(npt.NDArray[np.int8 | np.int16 | np.int32 | np.int64 |
                                     np.uint8 | np.uint16 | np.uint32 | np.uint64], values)
    if any(size < 1 for size in (*values.shape, *target_shape)):
        raise ContractError("resampling input and target dimensions must be positive")
    source_spacing = validate_spacing(current_spacing, name="current spacing")
    target_spacing = validate_spacing(new_spacing, name="new spacing")
    if contract.function_name == "resample_torch_fornnunet" and (
        integer_values.min() < -1 or integer_values.max() > 32767
    ):
        raise ContractError("resample_torch_fornnunet labels must be in [-1, 32767]")
    if values.shape[1:] == target_shape:
        return np.ascontiguousarray(values)
    _, axis = separate_z_axis(
        source_spacing,
        target_spacing,
        force=contract.force_separate_z,
        threshold=contract.separate_z_anisotropy_threshold,
    )
    if contract.function_name == "resample_torch_fornnunet":
        result = np.asarray(
            _resample_torch(values, target_shape, axis=axis, contract=contract, is_seg=True),
            dtype=values.dtype,
        )
    elif axis is not None:
        result = _resample_separate_z(values, target_shape, axis=axis, contract=contract,
                                      dtype=values.dtype, label_data=True)
    else:
        result = np.stack(
            [
                _resize_segmentation(
                    channel, target_shape, order=contract.order,
                    seg_tiebreak=contract.seg_tiebreak or "nearest",
                )
                for channel in values
            ]
        )
    return np.ascontiguousarray(result, dtype=values.dtype)


def _resample_torch(
    data: HostArray, shape: tuple[int, int, int], *, axis: int | None,
    contract: ResamplingContract, is_seg: bool,
) -> array:
    """Apply the 17cb295 Torch resampler and retain its samples on Metal.

    In the separate-axis path each source plane becomes a channel, exactly as
    upstream's rearrange does. Label decisions are made between the two passes.
    """
    if not is_seg:
        with np.errstate(over="ignore"):
            data = np.asarray(data, dtype=np.float32)
        if not np.isfinite(data).all():
            raise ContractError("resampling requires values representable as finite float32")
    from nnunet_mlx.kernels.metal_torch_resample import resample_torch
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    return resample_torch(mx.array(data), shape, axis=axis, contract=contract, is_seg=is_seg)


def _resample_separate_z(
    data: HostArray,
    new_shape: tuple[int, int, int],
    *,
    axis: int,
    contract: ResamplingContract,
    dtype: type[np.float16] | type[np.float32] | np.dtype[np.generic],
    label_data: bool,
) -> HostArray:
    """Resize each source plane and place it along the anisotropic axis.

    Nearest out-of-plane sampling writes each plane directly to its target run.
    Interpolating out-of-plane passes retain float64 intensities or exact integer
    labels in the in-plane buffer until the final output cast.
    """
    order_z = contract.order_z
    source_count = data.shape[axis + 1]
    in_plane_shape = new_shape[:axis] + new_shape[axis + 1 :]
    runs = (
        tuple((index, slice(index, index + 1)) for index in range(source_count))
        if order_z else nearest_axis_runs(source_count, new_shape[axis])
    )
    result = np.empty((len(data), *new_shape), dtype=dtype)
    intermediate_dtype = dtype if label_data else np.float64
    interpolate_plane = (
        partial(_resize_segmentation, order=contract.order,
                seg_tiebreak=contract.seg_tiebreak or "nearest")
        if label_data else partial(_resize_channel, order=contract.order, dtype=np.float64)
    )

    def resize_channel(channel: HostArray, destination: HostArray) -> None:
        """Resample a channel into its assigned slot in the result."""
        planes = np.moveaxis(channel, axis, 0)
        resized = (np.empty((source_count, *in_plane_shape), dtype=intermediate_dtype)
                   if order_z else np.moveaxis(destination, axis, 0))

        def resize(index: int) -> None:
            """Interpolate the source plane once for all of its target planes."""
            source, target = runs[index]
            resized[target] = interpolate_plane(planes[source], in_plane_shape)

        workers = 1
        if not label_data:
            working_set = 16 * (planes[0].size + prod(in_plane_shape))
            retained = result.nbytes + (resized.nbytes if order_z else 0)
            workers = resize_worker_count(len(runs), working_set, retained_bytes=retained)
        _run_indexed(resize, len(runs), workers)
        if order_z:
            intermediate: HostArray = np.moveaxis(resized, 0, axis)
            if label_data:
                intermediate = _resize_segmentation_out_of_plane(
                    intermediate, new_shape, order=order_z, seg_tiebreak=contract.seg_tiebreak,
                )
            elif intermediate.shape != new_shape:
                intermediate = _map_coordinates()(
                    intermediate, coordinate_map(intermediate.shape, new_shape),
                    order=order_z, mode="nearest",
                )
            destination[...] = intermediate

    for channel, destination in zip(data, result, strict=True):
        resize_channel(channel, destination)
    return result


def _resize_segmentation_out_of_plane(
    array: HostArray,
    new_shape: tuple[int, int, int],
    *,
    order: int,
    seg_tiebreak: SegmentationTieBreak | None,
) -> HostArray:
    """Resize labels along the single changed axis of an intermediate volume.

    The plans' ``seg_tiebreak`` selects the exact-tie rules. The per-label 0.5
    threshold applies when v2.8.1 plans omit the field.
    """
    if array.shape == new_shape:
        return array
    if order == 1:
        return _resize_linear_labels(array, new_shape, seg_tiebreak)
    if seg_tiebreak is not None:
        return _resize_segmentation(array, new_shape, order=order, seg_tiebreak=seg_tiebreak)
    # Plans without the new field retain v2.8.1's separate-axis threshold rule.
    coordinates = coordinate_map(array.shape, new_shape)
    result = np.zeros(new_shape, dtype=array.dtype)
    for label in np.sort(np.unique(array)):
        interpolated = _map_coordinates()(
            (array == label).astype(float), coordinates, order=order, mode="nearest"
        )
        result[np.asarray(interpolated, dtype=np.float64) > 0.5] = label
    return result


def nearest_axis_indices(old: int, new: int) -> npt.NDArray[np.intp]:
    """Return the pinned half-pixel nearest indices for one resized axis."""
    if old < 1 or new < 1:
        raise ContractError("resampling axis dimensions must be positive")
    indices = np.floor(_axis_coordinates(old, new) + 0.5).astype(np.intp)
    np.clip(indices, 0, old - 1, out=indices)
    return indices


def nearest_axis_runs(old: int, new: int) -> tuple[tuple[int, slice], ...]:
    """Group consecutive target planes that use the same source plane."""
    indices = nearest_axis_indices(old, new)
    boundaries = (0, *(int(index) + 1 for index in np.flatnonzero(np.diff(indices))), new)
    return tuple((int(indices[start]), slice(start, stop)) for start, stop in pairwise(boundaries))


def coordinate_map(
    old_shape: Sequence[int], new_shape: tuple[int, int, int]
) -> npt.NDArray[np.float64]:
    """Return a float64 ``(3, *new_shape)`` half-pixel map into the old 3-D grid.

    Axis ``i`` uses ``old[i] / new[i] * (output_index + 0.5) - 0.5``; boundary
    handling is left to the sampling operation.
    """
    if len(old_shape) != 3 or len(new_shape) != 3 or any(
        size < 1 for size in (*old_shape, *new_shape)
    ):
        raise ContractError("resampling coordinate shapes must be positive 3-D dimensions")
    coordinates = np.empty((3, *new_shape), dtype=np.float64)
    for axis, (old, new) in enumerate(zip(old_shape, new_shape, strict=True)):
        axis_shape = [1, 1, 1]
        axis_shape[axis] = new
        coordinates[axis] = _axis_coordinates(old, new).reshape(axis_shape)
    return coordinates


def _axis_coordinates(old: int, new: int) -> npt.NDArray[np.float64]:
    """Retain upstream's float64 operation order at halfway boundaries."""
    return float(old) / new * (np.arange(new, dtype=np.float64) + 0.5) - 0.5


def _run_indexed(task: Callable[[int], None], count: int, workers: int) -> None:
    """Run ``task(index)`` for every index, on up to ``workers`` threads.

    Each task writes a disjoint output slot, so the result does not depend on
    scheduling; the first raised exception propagates.
    """
    if workers <= 1 or count <= 1:
        for index in range(count):
            task(index)
        return
    with ThreadPoolExecutor(max_workers=min(workers, count)) as executor:
        for _ in executor.map(task, range(count)):
            pass


def _resize_channel(
    channel: npt.NDArray[np.generic],
    shape: Sequence[int],
    *,
    order: int,
    dtype: type[np.float16] | type[np.float32] | type[np.float64] = np.float32,
) -> npt.NDArray[np.float16 | np.float32 | np.float64]:
    """Resize one 2-D or 3-D channel to ``dtype`` with edge padding, no anti-aliasing.

    SciPy interpolates in float64 and returns the input's float type (float32 for
    half input), so anything but float32 to float32 runs on a float64 copy; the
    cast to ``dtype`` is then the only rounding, as in upstream's float64 path.
    """
    values = np.asarray(channel)
    if not (values.dtype == np.float32 and dtype is np.float32):
        values = np.asarray(values, dtype=np.float64)
    return np.asarray(
        _resize()(
            values,
            tuple(shape),
            order=order,
            mode="edge",
            anti_aliasing=False,
        ),
        dtype=dtype,
    )


def resize_plane(
    plane: npt.NDArray[np.generic],
    shape: Sequence[int],
    *,
    order: int,
) -> FloatArray:
    """Resize one in-plane slice with the pinned order-N interpolation, as float32.

    Half-precision planes are rounded to float16 first, as upstream does.
    Interpolation overflow is rejected before the plane participates in argmax.
    """

    plane_array = np.asarray(plane)
    target_shape = tuple(int(size) for size in shape)
    if plane_array.ndim != 2 or len(target_shape) != 2 or any(
        size < 1 for size in (*plane_array.shape, *target_shape)
    ):
        raise ContractError("resampling plane and target shape must be positive 2-D dimensions")
    dtype = np.float16 if plane_array.dtype == np.float16 else np.float32
    resized = _resize_channel(plane_array, target_shape, order=order, dtype=dtype)
    if not np.isfinite(resized).all():
        raise ContractError("resampling produced non-finite values")
    return np.asarray(resized, dtype=np.float32)


def _resize_linear_labels(
    source: HostArray, shape: tuple[int, ...], mode: SegmentationTieBreak | None,
) -> HostArray:
    """Score only the labels touched by a linear stencil, in SciPy tap order."""
    if source.shape == shape:
        return source
    if source.size == 0:
        return np.zeros(shape, dtype=source.dtype)
    axes = tuple(zip(source.shape, shape, strict=True))
    mixed = np.zeros(source.shape, dtype=bool)
    for axis, (old, new) in enumerate(axes):
        if old != new:
            values = np.moveaxis(source, axis, 0)
            flags = np.moveaxis(mixed, axis, 0)
            # The combined neighborhood is mixed when either face is mixed
            # or their anchor labels differ.
            flags[:-1] |= flags[1:] | (values[:-1] != values[1:])
    stencil_taps = tuple(product(*((0, 1) if old != new else (0,) for old, new in axes)))
    coordinates = tuple(_axis_coordinates(old, new) for old, new in axes)
    floors = tuple(np.floor(axis) for axis in coordinates)
    weights = tuple(1.0 - (axis - floor) for axis, floor in zip(coordinates, floors, strict=True))
    factors = (weights, tuple(1.0 - weight for weight in weights))
    bounds = tuple(
        tuple(np.clip(floor.astype(np.intp) + tap, 0, old - 1)
              for floor, (old, _) in zip(floors, axes, strict=True))
        for tap in (0, 1)
    )
    nearest = (
        tuple(nearest_axis_indices(old, new) for old, new in axes) if mode == "nearest" else ()
    )
    output = np.empty(shape, dtype=source.dtype)
    slab_width = max(1, _SPLINE_SLAB_VOXELS // prod(shape[1:]))
    for start in range(0, shape[0], slab_width):
        slab = slice(start, start + slab_width)
        anchors = np.ix_(bounds[0][0][slab], *bounds[0][1:])
        destination = output[slab]
        destination[...] = source[anchors]
        locations = np.flatnonzero(mixed[anchors])
        for offset in range(0, len(locations), _SPLINE_SLAB_VOXELS):
            part = locations[offset : offset + _SPLINE_SLAB_VOXELS]
            first, *rest = np.unravel_index(part, destination.shape)
            points = (first + start, *rest)
            labels = np.empty((len(stencil_taps), len(part)), dtype=source.dtype)
            products = np.empty(labels.shape, dtype=np.float64)
            for row, taps in enumerate(stencil_taps):
                axis_taps = tuple(zip(taps, points, strict=True))
                neighbors = tuple(
                    bounds[tap][axis][point] for axis, (tap, point) in enumerate(axis_taps)
                )
                labels[row] = source[neighbors]
                products[row].fill(1.0)
                for axis, (tap, point) in enumerate(axis_taps):
                    products[row] *= factors[tap][axis][point]
            nearest_labels = (
                source[tuple(axis[point] for axis, point in zip(nearest, points, strict=True))]
                if nearest else None
            )
            destination.flat[part] = _linear_label_winners(labels, products, mode, nearest_labels)
    return output


def _linear_label_winners(
    labels: HostArray, weights: npt.NDArray[np.float64],
    mode: SegmentationTieBreak | None, nearest: HostArray | None,
) -> HostArray:
    """Resolve exact ties or apply the legacy separate-axis strict threshold."""
    best = np.zeros(labels.shape[1], dtype=np.float64)
    chosen = labels[0].copy()
    for label in labels:
        # accumulate preserves the source rounding order even across duplicate taps.
        score = np.add.accumulate(np.where(labels == label, weights, 0.0), axis=0)[-1]
        preferred = label > chosen if mode == "highest" else label < chosen
        better = (score > best) | ((score == best) & preferred)
        np.copyto(chosen, label, where=better)
        np.maximum(best, score, out=best)
    if nearest is not None:
        score = np.add.accumulate(np.where(labels == nearest, weights, 0.0), axis=0)[-1]
        np.copyto(chosen, nearest, where=(score == best) & (score > 0))
    if mode is None:
        chosen[best <= 0.5] = 0
    return chosen


def _resize_segmentation(
    segmentation: HostArray,
    shape: Sequence[int],
    *,
    order: int,
    seg_tiebreak: SegmentationTieBreak,
) -> HostArray:
    """Select label-indicator maxima with batchgenerators 0.25.5's exact-tie rules."""
    shape = tuple(shape)
    if segmentation.shape == shape:
        return segmentation
    if segmentation.size == 0:
        return np.zeros(shape, dtype=segmentation.dtype)
    if order == 0:
        return _nearest_labels(segmentation, shape)
    labels = np.unique(segmentation)
    resized_axes = sum(old != new for old, new in zip(segmentation.shape, shape, strict=True))
    # With few labels, the compiled whole-grid scorer beats per-site grouping.
    if order == 1 and len(labels) > 1 << resized_axes:
        return _resize_linear_labels(segmentation, shape, seg_tiebreak)
    nearest = _nearest_labels(segmentation, shape) if seg_tiebreak == "nearest" else None
    result = np.zeros(shape, dtype=segmentation.dtype)
    best: npt.NDArray[np.float64] | None = None
    nearest_top = np.zeros(shape, dtype=bool)
    for label in labels:
        interpolated = np.asarray(
            _resize()(
                (segmentation == label).astype(float),
                shape,
                order=order,
                mode="edge",
                anti_aliasing=False,
            ),
            dtype=np.float64,
        )
        is_nearest = None if nearest is None else nearest == label
        if best is None:
            best = interpolated
            result.fill(label)
            if is_nearest is not None:
                nearest_top = is_nearest & (interpolated > 0)
            continue
        # Labels are ascending: >= gives exact ties to the largest, > to the smallest.
        better = interpolated >= best if seg_tiebreak == "highest" else interpolated > best
        if is_nearest is not None:
            # Nearest labels resolve exact ties only when they share the top score.
            nearest_top |= (interpolated == best) & (interpolated > 0) & is_nearest
            np.copyto(nearest_top, is_nearest, where=better)
        np.copyto(result, label, where=better)
        np.maximum(best, interpolated, out=best)
    if nearest is not None:
        np.copyto(result, nearest, where=nearest_top)
    return result


def _nearest_labels(segmentation: HostArray, shape: tuple[int, ...]) -> HostArray:
    """Gather the half-pixel nearest grid without converting integer IDs to float."""
    indices = tuple(nearest_axis_indices(old, new)
                    for old, new in zip(segmentation.shape, shape, strict=True))
    return segmentation[np.ix_(*indices)]


def separate_z_axis(
    current_spacing: tuple[float, float, float],
    new_spacing: tuple[float, float, float],
    *,
    force: bool | None,
    threshold: float = ANISOTROPY_THRESHOLD,
) -> tuple[bool, int | None]:
    """Choose a unique coarsest axis for separate resampling, if the policy permits it.

    With ``force=None``, a max/min spacing ratio above ``threshold`` enables separation, using
    current spacing when it is anisotropic and otherwise target spacing. A forced
    true value uses current spacing; false disables separation. A tie for the
    coarsest axis disables it. Inputs must already be valid positive spacings.
    """
    if force is None:
        current_anisotropic = max(current_spacing) / min(current_spacing) > threshold
        separate = current_anisotropic or max(new_spacing) / min(new_spacing) > threshold
        basis = current_spacing if current_anisotropic else new_spacing
    else:
        separate = force
        basis = current_spacing
    if not separate:
        return False, None
    maximum = max(basis)
    if basis.count(maximum) != 1:
        return False, None
    return True, basis.index(maximum)


def plan_separate_axis(
    current_spacing: Sequence[float], new_spacing: Sequence[float], contract: ResamplingContract,
) -> int | None:
    """Validate spacings and select the plan's single separate axis, if any."""
    return separate_z_axis(
        validate_spacing(current_spacing, name="current spacing"),
        validate_spacing(new_spacing, name="new spacing"),
        force=contract.force_separate_z, threshold=contract.separate_z_anisotropy_threshold,
    )[1]


def validate_spacing(value: Sequence[float], *, name: str) -> tuple[float, float, float]:
    """Require three finite, positive numeric spacings, rejecting booleans."""
    result = tuple(parse_number(item, name=name) for item in value)
    if len(result) != 3 or any(item <= 0 for item in result):
        raise ContractError(f"{name} must contain three positive values")
    return result


def _map_coordinates() -> Callable[..., npt.NDArray[np.generic]]:
    """Resolve SciPy coordinate interpolation for host preprocessing."""
    function = import_module("scipy.ndimage").map_coordinates
    return cast(Callable[..., npt.NDArray[np.generic]], function)


def _resize() -> Callable[..., npt.NDArray[np.generic]]:
    """Resolve scikit-image resize for host preprocessing."""
    function = import_module("skimage.transform").resize
    return cast(Callable[..., npt.NDArray[np.generic]], function)
