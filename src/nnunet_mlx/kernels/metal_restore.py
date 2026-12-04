"""Metal-fused class-logit restoration with explicit reference dispatch."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from medmlx_core.typing import MetalKernel

from nnunet_mlx.data.resampling import plan_separate_axis, validate_spacing
from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_numeric import DOUBLE_SINGLE_HEADER
from nnunet_mlx.plans import ResamplingContract
from nnunet_mlx.prediction.restore import resample_class_logits_argmax_parallel
from nnunet_mlx.runtime import import_mlx

type HostArray = npt.NDArray[np.generic]

_THREADGROUP_SIZE = 256
if TYPE_CHECKING:
    from mlx.core import array

_KERNEL_NAME = "nnunet_mlx_fused_restore_half_pixel_ds_v3"
_MAXIMUM_FUSED_MAGNITUDE = float(np.finfo(np.float32).max) / 16
_HALF_CHECK_BLOCK = 1 << 18
_HALF_INFINITY_BITS = 0x7c00
_CERTIFICATE_MAX_BITS = 0x7400  # 2**14 leaves room for rounding before the half store.
_CERTIFICATE_MIN_CLASSES = 16
_CERTIFICATE_MIN_EXPANSION = 4
# This threshold includes cold compile and the small-workload crossover.
MINIMUM_FUSED_CLASS_VOXELS = 500_000

# SciPy uses float64 interpolation products.
# Match that on Metal with double-single math.
_DOUBLE_SINGLE_HEADER = (
    DOUBLE_SINGLE_HEADER
    + r"""
inline DoubleSingle weighted_value(
    float value,
    DoubleSingle weight_z,
    DoubleSingle weight_y,
    DoubleSingle weight_x) {
    DoubleSingle result = {value, 0.0f};
    result = ds_multiply(result, weight_z);
    result = ds_multiply(result, weight_y);
    return ds_multiply(result, weight_x);
}

// Round to the nearest half, ties to even, as upstream's float64-to-float16
// store does. Halfway points between halves are float32 values, so the low
// part can change the result only when the high part lies exactly on one.
inline float ds_round_to_half(DoubleSingle value) {
    float high = value.high + value.low;
    float low = value.low - (high - value.high);
    float rounded = float(half(high));
    float other = rounded + 2.0f * (high - rounded);
    if (high != rounded && low != 0.0f && float(half(other)) == other
            && (low > 0.0f) == (high > rounded)) {
        return other;
    }
    return rounded;
}
"""
)

_FUSED_ARGMAX_SOURCE = r"""
    uint element = thread_position_in_grid.x;
    uint output_size = uint(parameters[7]);
    if (element >= output_size) return;

    int classes = parameters[0];
    int source_z = parameters[1];
    int source_y = parameters[2];
    int source_x = parameters[3];
    int target_y = parameters[5];
    int target_x = parameters[6];
    int z_offset = parameters[8];
    int y_offset = parameters[9];
    int x_offset = parameters[10];

    int x = int(element % uint(target_x));
    int y = int((element / uint(target_x)) % uint(target_y));
    int z = int(element / uint(target_x * target_y));

    int z_index = z_offset + z;
    int y_index = y_offset + y;
    int x_index = x_offset + x;
    int z0 = lower_indices[z_index];
    int y0 = lower_indices[y_index];
    int x0 = lower_indices[x_index];
    int z1 = upper_indices[z_index];
    int y1 = upper_indices[y_index];
    int x1 = upper_indices[x_index];
    long plane = long(source_y) * long(source_x);
    long i000 = long(z0) * plane + long(y0) * source_x + x0;
    long i001 = long(z0) * plane + long(y0) * source_x + x1;
    long i010 = long(z0) * plane + long(y1) * source_x + x0;
    long i011 = long(z0) * plane + long(y1) * source_x + x1;
    long i100 = long(z1) * plane + long(y0) * source_x + x0;
    long i101 = long(z1) * plane + long(y0) * source_x + x1;
    long i110 = long(z1) * plane + long(y1) * source_x + x0;
    long i111 = long(z1) * plane + long(y1) * source_x + x1;

    if (CHECK_CERTIFICATES) {
        ushort known = certificates[i000];
        if (known != 65535 && certificates[i001] == known && certificates[i010] == known
                && certificates[i011] == known && certificates[i100] == known
                && certificates[i101] == known && certificates[i110] == known
                && certificates[i111] == known) {
            output[element] = known;
            return;
        }
    }

    DoubleSingle wz0 = {lower_weights_high[z_index], lower_weights_low[z_index]};
    DoubleSingle wy0 = {lower_weights_high[y_index], lower_weights_low[y_index]};
    DoubleSingle wx0 = {lower_weights_high[x_index], lower_weights_low[x_index]};
    DoubleSingle wz1 = {upper_weights_high[z_index], upper_weights_low[z_index]};
    DoubleSingle wy1 = {upper_weights_high[y_index], upper_weights_low[y_index]};
    DoubleSingle wx1 = {upper_weights_high[x_index], upper_weights_low[x_index]};
    // Channel-first CXYZ logits, or channels-last XYZC logits kept on Metal.
    long channel_stride = CHANNELS_LAST ? 1 : long(source_z) * plane;
    long voxel_stride = CHANNELS_LAST ? long(classes) : 1;

    float best = -INFINITY;
    ushort label = 0;
    for (int channel = 0; channel < classes; ++channel) {
        long offset = long(channel) * channel_stride;
        DoubleSingle sum = {0.0f, 0.0f};
        sum = ds_add(sum, weighted_value(logits[offset + i000 * voxel_stride], wz0, wy0, wx0));
        sum = ds_add(sum, weighted_value(logits[offset + i001 * voxel_stride], wz0, wy0, wx1));
        sum = ds_add(sum, weighted_value(logits[offset + i010 * voxel_stride], wz0, wy1, wx0));
        sum = ds_add(sum, weighted_value(logits[offset + i011 * voxel_stride], wz0, wy1, wx1));
        sum = ds_add(sum, weighted_value(logits[offset + i100 * voxel_stride], wz1, wy0, wx0));
        sum = ds_add(sum, weighted_value(logits[offset + i101 * voxel_stride], wz1, wy0, wx1));
        sum = ds_add(sum, weighted_value(logits[offset + i110 * voxel_stride], wz1, wy1, wx0));
        sum = ds_add(sum, weighted_value(logits[offset + i111 * voxel_stride], wz1, wy1, wx1));
        float value = ROUND_TO_HALF ? ds_round_to_half(sum) : sum.high + sum.low;
        if (value > best) {
            best = value;
            label = ushort(channel);
        }
    }
    output[element] = label;
"""

_VOXEL_ARGMAX_SOURCE = r"""
    uint voxel = thread_position_in_grid.x;
    uint classes = uint(parameters[0]);
    uint count = uint(parameters[1]);
    if (voxel >= count) return;
    ulong first = CHANNELS_LAST ? ulong(voxel) * classes : voxel;
    ulong stride = CHANNELS_LAST ? 1 : count;
    constexpr uint sign = ROUND_TO_HALF ? 0x8000u : 0x80000000u;
    uint best = 0;
    uint second = 0;
    ushort winner = 0;
    for (uint channel = 0; channel < classes; ++channel) {
        ulong offset = first + channel * stride;
        uint bits = uint(logits[offset]);
        // Order finite IEEE scores by bits so float32 subnormals survive Metal comparison.
        uint magnitude = bits & (sign - 1);
        uint ordered = bits & sign ? sign - magnitude : sign + magnitude;
        if (ordered > best) {
            if (CERTIFY) second = best;
            best = ordered;
            winner = ushort(channel);
        } else if (CERTIFY) {
            second = max(second, ordered);
        }
    }
    if (CERTIFY && half_score(best) - half_score(second) <= margin[0]) winner = 65535;
    output[voxel] = winner;
"""

_HALF_SCORE_HEADER = r"""
inline float half_score(uint ordered) {
    constexpr uint sign = 0x8000;
    ushort bits = ushort(ordered < sign ? sign | (sign - ordered) : ordered - sign);
    return float(as_type<half>(bits));
}
"""


@dataclass(frozen=True, slots=True)
class FusedRestoreSupport:
    """Whether the fused path is admitted and, if not, the reason it was declined."""

    eligible: bool
    reason: str | None = None


def assess_fused_class_restore(
    logits: HostArray,
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    contract: ResamplingContract,
) -> FusedRestoreSupport:
    """Return the strict support decision without attempting the Metal kernel.

    The supported case is finite float32 or float16 CXYZ class logits, order-1
    interpolation, and no separate-axis resampling when the shape changes. This checks numerical
    eligibility, not the workload-size threshold used for automatic dispatch.
    Invalid target shape, spacing, index range or non-finite logits raise
    ``ContractError`` rather than returning an ineligible result.
    """

    values = np.asarray(logits)
    target_shape = _target_shape(new_shape)
    if (
        values.ndim != 4
        or int(values.shape[0]) < 1
        or any(int(value) < 1 for value in values.shape[1:])
    ):
        return FusedRestoreSupport(False, "fused restoration requires non-empty CXYZ logits")
    if values.dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
        return FusedRestoreSupport(False, "fused restoration requires float32 or float16 logits")
    if int(values.shape[0]) > np.iinfo(np.uint16).max + 1:
        return FusedRestoreSupport(False, "fused restoration exceeds the uint16 label range")
    if contract.function_name != "resample_data_or_seg_to_shape" or contract.order != 1:
        return FusedRestoreSupport(False, "fused restoration requires pinned order-1 resampling")
    _validate_index_range(values.shape, target_shape)
    if values.shape[1:] == target_shape:
        validate_spacing(current_spacing, name="current spacing")
        validate_spacing(new_spacing, name="new spacing")
    elif plan_separate_axis(current_spacing, new_spacing, contract) is not None:
        return FusedRestoreSupport(False, "fused restoration does not support separate-Z")
    if not _within_fused_range(values):
        return FusedRestoreSupport(
            False, "fused restoration logits exceed the stable magnitude range"
        )
    return FusedRestoreSupport(True)


def resample_class_logits_argmax_optimized(
    logits: HostArray,
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    contract: ResamplingContract,
) -> npt.NDArray[np.uint16]:
    """Use the admitted fused Metal path, or a host reference restoration.

    Ineligible separate-axis cases may use the parallel host implementation when
    its class-count and work thresholds are met; other cases use the streaming path.
    """

    values = np.asarray(logits)
    target_shape = _target_shape(new_shape)
    support = assess_fused_class_restore(
        values,
        target_shape,
        current_spacing,
        new_spacing,
        contract,
    )
    if (
        support.eligible
        and int(values.shape[0]) * math.prod(target_shape) >= MINIMUM_FUSED_CLASS_VOXELS
    ):
        return _run_metal_kernel(values, target_shape)
    return resample_class_logits_argmax_parallel(
        values, target_shape, current_spacing, new_spacing, contract, automatic=True,
    )


def resample_class_logits_argmax_metal(
    logits: HostArray,
    new_shape: Sequence[int],
) -> npt.NDArray[np.uint16]:
    """Run synchronized edge-clamped trilinear interpolation and argmax on Metal.

    Input is finite float32 or float16 CXYZ with at most 65536 classes; ``new_shape``
    is a three-element target spatial shape. Returns a host uint16 target-grid
    array; ties select the first class. Interpolated float16 logits are rounded to
    float16 before the argmax, as upstream's resampling of half logits does. This
    direct entry point does not apply spacing or separate-axis policy, which
    callers must establish separately.
    """

    values = np.asarray(logits)
    target_shape = _target_shape(new_shape)
    if (
        values.ndim != 4
        or int(values.shape[0]) < 1
        or any(int(value) < 1 for value in values.shape[1:])
        or values.dtype not in (np.dtype(np.float32), np.dtype(np.float16))
    ):
        raise ContractError("fused restoration requires non-empty float32 or float16 CXYZ logits")
    if int(values.shape[0]) > np.iinfo(np.uint16).max + 1:
        raise ContractError("fused restoration exceeds the uint16 label range")
    if not _within_fused_range(values):
        raise ContractError("fused restoration logits exceed the stable magnitude range")
    _validate_index_range(values.shape, target_shape)

    return _run_metal_kernel(values, target_shape)


def _run_metal_kernel(
    values: HostArray,
    target_shape: tuple[int, int, int],
) -> npt.NDArray[np.uint16]:
    """Launch after the caller has validated the fused-path contract."""

    mx, _ = import_mlx()
    if any(stride < 0 for stride in values.strides):
        # MLX's NumPy bridge rejects negative strides, including flipped NIfTI views.
        values = np.ascontiguousarray(values)
    output = _launch(mx.array(values), int(values.shape[0]), target_shape, channels_last=False)
    mx.eval(output)
    return np.ascontiguousarray(np.asarray(output, dtype=np.uint16))


def device_class_restore_supported(
    source_shape: Sequence[int], new_shape: Sequence[int],
    current_spacing: Sequence[float], new_spacing: Sequence[float],
    contract: ResamplingContract, *, classes: int,
) -> bool:
    """Decide geometry and interpolation support before allocating device logits.

    Value-dependent dtype/magnitude checks remain at the device boundary. Equal
    spatial shapes need only argmax, regardless of the interpolation policy.
    """
    target = _target_shape(new_shape)
    if (
        len(source_shape) != 3 or any(width < 1 for width in source_shape)
        or not 1 <= classes <= np.iinfo(np.uint16).max + 1
    ):
        return False
    _validate_index_range((classes, *source_shape), target)
    if tuple(source_shape) == target:
        return True
    if contract.function_name != "resample_data_or_seg_to_shape" or contract.order != 1:
        return False
    return plan_separate_axis(current_spacing, new_spacing, contract) is None


def resample_device_logits_argmax(
    logits: array,
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    contract: ResamplingContract,
) -> npt.NDArray[np.uint16] | None:
    """Restore labels from Metal-resident channels-last ``(X,Y,Z,C)`` float32/16 logits.

    Returns ``None`` when the score type, extent, range, or resampling policy
    requires host restoration. Equal spatial shapes use first-maximum argmax.
    Changed-shape FP16 scores are rounded back to FP16 before class selection.
    """
    import mlx.core as core

    mx, _ = import_mlx()
    target_shape = _target_shape(new_shape)
    if (
        logits.ndim != 4
        or logits.dtype not in (mx.float32, mx.float16)
    ):
        return None
    classes = int(logits.shape[-1])
    source_shape = tuple(int(value) for value in logits.shape[:3])
    if not device_class_restore_supported(source_shape, target_shape, current_spacing,
                                          new_spacing, contract, classes=classes):
        return None
    certificate_margin = 0.0
    if logits.dtype == mx.float16:
        score_words = logits.view(mx.uint16)
        magnitude = cast("int", mx.max(mx.bitwise_and(score_words, 0x7fff)).item())
        if magnitude >= _HALF_INFINITY_BITS:
            return None
        source_size = math.prod(source_shape)
        if (
            magnitude <= _CERTIFICATE_MAX_BITS
            and classes >= _CERTIFICATE_MIN_CLASSES
            and math.prod(target_shape) >= _CERTIFICATE_MIN_EXPANSION * source_size
        ):
            # A shared winner with this lead survives interpolation and half rounding.
            # See docs/invariants.md for the error budget.
            certificate_margin = max(1.0, float(np.uint16(magnitude).view(np.float16))) / 128
    elif not bool(mx.all(core.abs(logits) <= _MAXIMUM_FUSED_MAGNITUDE).item()):
        return None
    output = _launch(
        logits, classes, target_shape, channels_last=True, certificate_margin=certificate_margin,
    )
    mx.eval(output)
    return np.ascontiguousarray(np.asarray(output, dtype=np.uint16))


def _launch(
    logits: array, classes: int, target_shape: tuple[int, int, int], *, channels_last: bool,
    certificate_margin: float = 0.0,
) -> array:
    """Launch fused class-logit resampling and label reduction for the target grid."""
    mx, _ = import_mlx()
    source_shape = cast(
        "tuple[int, int, int]",
        tuple(int(value) for value in (logits.shape[:3] if channels_last else logits.shape[1:])),
    )
    if source_shape == target_shape:
        return _voxel_argmax(logits, source_shape, classes, channels_last=channels_last)
    output_size = math.prod(target_shape)
    coordinate_arrays, offsets = _coordinate_metadata(source_shape, target_shape)
    parameters = mx.array(
        [classes, *source_shape, *target_shape, output_size, *offsets],
        dtype=mx.int32,
    )
    certificates = parameters
    if certificate_margin:
        certificates = _voxel_argmax(
            logits, source_shape, classes, channels_last=channels_last, margin=certificate_margin,
        )
    return _fused_kernel()(
        inputs=[logits, parameters, *(mx.array(item) for item in coordinate_arrays), certificates],
        template=[
            ("CHANNELS_LAST", channels_last), ("ROUND_TO_HALF", logits.dtype == mx.float16),
            ("CHECK_CERTIFICATES", bool(certificate_margin)),
        ],
        grid=(output_size, 1, 1),
        threadgroup=(min(_THREADGROUP_SIZE, output_size), 1, 1),
        output_shapes=[target_shape],
        output_dtypes=[mx.uint16],
    )[0]


def _voxel_argmax(
    logits: array, shape: tuple[int, int, int], classes: int,
    *, channels_last: bool, margin: float = 0.0,
) -> array:
    """Select source labels, marking insufficient leads with the maximum uint16."""
    mx, _ = import_mlx()
    half = logits.dtype == mx.float16
    count = math.prod(shape)
    return _voxel_argmax_kernel()(
        inputs=[
            logits.view(mx.uint16 if half else mx.uint32),
            mx.array([classes, count], dtype=mx.int32), mx.array([margin], dtype=mx.float32),
        ],
        template=[
            ("CHANNELS_LAST", channels_last), ("ROUND_TO_HALF", half), ("CERTIFY", bool(margin)),
        ],
        grid=(count, 1, 1), threadgroup=(min(_THREADGROUP_SIZE, count), 1, 1),
        output_shapes=[shape], output_dtypes=[mx.uint16],
    )[0]


def _within_fused_range(values: HostArray) -> bool:
    """Reject nonfinite scores and check the magnitude bound for interpolation."""
    if values.dtype == np.float16:
        # Every finite binary16 score fits the bound. Test its exponent without
        # widening the volume or materializing a volume-sized validity mask.
        with np.nditer(
            values.view(np.uint16), flags=("buffered", "external_loop"),
            op_flags=("readonly",), buffersize=_HALF_CHECK_BLOCK,
        ) as blocks:
            if any(
                np.bitwise_and(block, np.uint16(0x7fff)).max() >= _HALF_INFINITY_BITS
                for block in blocks
            ):
                raise ContractError("fused restoration requires finite float32 logits")
        return True
    float_scores = np.asarray(values, dtype=np.float32)
    minimum, maximum = float(float_scores.min()), float(float_scores.max())
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        raise ContractError("fused restoration requires finite float32 logits")
    return max(abs(minimum), abs(maximum)) <= _MAXIMUM_FUSED_MAGNITUDE


@lru_cache(maxsize=1)
def _voxel_argmax_kernel() -> MetalKernel:
    """Build the ordered score scan used for same-grid labels and certificates."""
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name="nnunet_mlx_voxel_argmax", input_names=["logits", "parameters", "margin"],
        output_names=["output"], header=_HALF_SCORE_HEADER, source=_VOXEL_ARGMAX_SOURCE,
    )


@lru_cache(maxsize=1)
def _fused_kernel() -> MetalKernel:
    """Build the fused class interpolation and argmax Metal kernel."""
    mx, _ = import_mlx()
    return mx.fast.metal_kernel(
        name=_KERNEL_NAME,
        input_names=[
            "logits",
            "parameters",
            "lower_indices",
            "upper_indices",
            "lower_weights_high",
            "lower_weights_low",
            "upper_weights_high",
            "upper_weights_low",
            "certificates",
        ],
        output_names=["output"],
        header=_DOUBLE_SINGLE_HEADER,
        source=_FUSED_ARGMAX_SOURCE,
    )


def _coordinate_metadata(
    source_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
) -> tuple[tuple[npt.NDArray[np.generic], ...], tuple[int, int, int]]:
    """Prepare per-axis interpolation metadata for source and target grids."""
    metadata = tuple(
        _axis_metadata(source, target)
        for source, target in zip(source_shape, target_shape, strict=True)
    )
    arrays = tuple(np.concatenate(tuple(axis[item] for axis in metadata)) for item in range(6))
    offsets = (0, target_shape[0], target_shape[0] + target_shape[1])
    return arrays, offsets


def _axis_metadata(
    source: int, target: int
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Construct interpolation indices and weights for one spatial axis."""
    coordinates = (np.arange(target, dtype=np.float64) + 0.5) * (source / target) - 0.5
    coordinates = np.clip(coordinates, 0, source - 1)
    lower = np.floor(coordinates).astype(np.int32)
    upper = np.minimum(lower + 1, source - 1).astype(np.int32)
    upper_weight = coordinates - lower
    lower_weight = 1.0 - upper_weight
    lower_high, lower_low = _split_float64(lower_weight)
    upper_high, upper_low = _split_float64(upper_weight)
    return lower, upper, lower_high, lower_low, upper_high, upper_low


def _split_float64(
    values: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Represent float64 coordinates as high and residual float32 components."""
    high = values.astype(np.float32)
    low = (values - high.astype(np.float64)).astype(np.float32)
    return high, low


def _target_shape(new_shape: Sequence[int]) -> tuple[int, int, int]:
    """Require a three-dimensional positive restoration target shape."""
    result = tuple(int(value) for value in new_shape)
    if len(result) != 3 or any(value < 1 for value in result):
        raise ContractError("fused restoration target shape must contain three positive values")
    return result


def _validate_index_range(source_shape: Sequence[int], target_shape: tuple[int, int, int]) -> None:
    """Reject restoration dimensions and index products outside int32 limits."""
    limit = np.iinfo(np.int32).max
    dimensions = tuple(int(value) for value in source_shape)
    if any(value > limit for value in (*dimensions, *target_shape)):
        raise ContractError("fused restoration dimensions exceed the int32 kernel range")
    if math.prod(target_shape) > limit:
        raise ContractError("fused restoration target volume exceeds the int32 kernel range")
    if dimensions[1:] != target_shape and sum(target_shape) > limit:
        raise ContractError("fused restoration coordinate table exceeds the int32 kernel range")
