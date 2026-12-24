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
    int slab_z_base = parameters[11];
    int target_z_base = parameters[12];

    int x = int(element % uint(target_x));
    int y = int((element / uint(target_x)) % uint(target_y));
    int z = target_z_base + int(element / uint(target_x * target_y));

    int z_index = z_offset + z;
    int y_index = y_offset + y;
    int x_index = x_offset + x;
    int z0 = lower_indices[z_index] - slab_z_base;
    int y0 = lower_indices[y_index];
    int x0 = lower_indices[x_index];
    int z1 = upper_indices[z_index] - slab_z_base;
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
        float value;
        if (OVERRIDE_BG && channel == 0) {
            value = ROUND_TO_HALF ? float(half(bg_override[0])) : bg_override[0];
        } else {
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
            value = ROUND_TO_HALF ? ds_round_to_half(sum) : sum.high + sum.low;
        }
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
    uint bg_bits = OVERRIDE_BG ? bg_override_bits[0] : 0u;
    for (uint channel = 0; channel < classes; ++channel) {
        uint bits = (
            (OVERRIDE_BG && channel == 0) ? bg_bits : uint(logits[first + channel * stride])
        );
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


class FusedRestoreRangeError(Exception):
    """Raised when finite logits exceed the stable fused-restoration magnitude bound."""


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
    *,
    background_override: float | None = None,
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
            background_override is None
            and magnitude <= _CERTIFICATE_MAX_BITS
            and classes >= _CERTIFICATE_MIN_CLASSES
            and math.prod(target_shape) >= _CERTIFICATE_MIN_EXPANSION * source_size
        ):
            # A shared winner with this lead survives interpolation and half rounding:
            # safe-mode double-single ops stay within 640 * 2^-18 * S (< 31 S / 4096),
            # strictly below half of the S / 128 margin.
            certificate_margin = max(1.0, float(np.uint16(magnitude).view(np.float16))) / 128
    elif not bool(mx.all(core.abs(logits) <= _MAXIMUM_FUSED_MAGNITUDE).item()):
        return None
    output = _launch(
        logits, classes, target_shape, channels_last=True, certificate_margin=certificate_margin,
        background_override=background_override,
    )
    mx.eval(output)
    return np.ascontiguousarray(np.asarray(output, dtype=np.uint16))


def _bg_override_bits(value: float | None, *, half: bool) -> int:
    """Return IEEE-754 uint16/uint32 bits for optional background channel substitution."""
    if value is None:
        return 0
    arr = np.asarray(value, dtype=np.float16 if half else np.float32)
    return int(arr.view(np.uint16 if half else np.uint32).item())


def _launch(
    logits: array, classes: int, target_shape: tuple[int, int, int], *, channels_last: bool,
    certificate_margin: float = 0.0,
    background_override: float | None = None,
) -> array:
    """Launch fused class-logit resampling and label reduction for the target grid."""
    source_shape = cast(
        "tuple[int, int, int]",
        tuple(int(value) for value in (logits.shape[:3] if channels_last else logits.shape[1:])),
    )
    if source_shape == target_shape:
        return voxel_argmax(
            logits, source_shape, classes, channels_last=channels_last,
            background_override=background_override,
        )
    coordinate_arrays, offsets = _coordinate_metadata(source_shape, target_shape)
    return _interpolate(
        logits, classes, source_shape, target_shape, coordinate_arrays, offsets,
        channels_last=channels_last, certificate_margin=certificate_margin,
        background_override=background_override,
    )


def restore_mapped_logits(
    logits: HostArray, target_shape: tuple[int, int, int], *, slab_bytes: int,
) -> npt.NDArray[np.uint16] | None:
    """Interpolate finite DHWC fold means in bounded slabs on an admitted linear grid.

    Coordinate weights come from the complete grids. Each target interval loads
    the source planes its linear taps touch, including the upper boundary tap.
    The caller handles float32 magnitudes outside the fused arithmetic range.
    """
    if (
        logits.dtype not in (np.dtype(np.float32), np.dtype(np.float16))
        or not _within_fused_range(logits)
    ):
        return None
    mx, _ = import_mlx()
    depth, height, width, classes = logits.shape
    planes = max(2, slab_bytes // (height * width * classes * logits.itemsize))
    z = _axis_metadata(depth, target_shape[0])
    y = _axis_metadata(height, target_shape[1])
    x = _axis_metadata(width, target_shape[2])
    labels = np.empty(target_shape, dtype=np.uint16)
    first = 0
    while first < target_shape[0]:
        lower = int(z[0][first])
        stop = int(np.searchsorted(z[1], lower + planes))
        upper = int(z[1][stop - 1]) + 1
        local_z = [a[first:stop] for a in z]
        local_z[0] = local_z[0] - lower
        local_z[1] = local_z[1] - lower
        coordinates = tuple(np.concatenate(items) for items in zip(local_z, y, x, strict=True))
        count = stop - first
        result = _interpolate(
            mx.array(logits[lower:upper]), classes, (upper - lower, height, width),
            (count, target_shape[1], target_shape[2]), coordinates,
            (0, count, count + target_shape[1]), channels_last=True, certificate_margin=0.0,
        )
        labels[first:stop] = np.asarray(result)
        first = stop
    return labels


def _interpolate(
    logits: array, classes: int, source_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int], coordinate_arrays: tuple[HostArray, ...],
    offsets: tuple[int, int, int], *, channels_last: bool, certificate_margin: float,
    background_override: float | None = None,
) -> array:
    """Interpolate one grid interval using precomputed global sampling weights."""
    mx, _ = import_mlx()
    output_size = math.prod(target_shape)
    parameters = mx.array(
        [classes, *source_shape, *target_shape, output_size, *offsets, 0, 0],
        dtype=mx.int32,
    )
    certificates = parameters
    if certificate_margin and background_override is None:
        certificates = voxel_argmax(
            logits, source_shape, classes, channels_last=channels_last, margin=certificate_margin,
        )
    bg_override = mx.array(
        [0.0 if background_override is None else float(background_override)],
        dtype=mx.float32,
    )
    return _fused_kernel()(
        inputs=[
            logits, parameters, *(mx.array(item) for item in coordinate_arrays),
            certificates, bg_override,
        ],
        template=[
            ("CHANNELS_LAST", channels_last), ("ROUND_TO_HALF", logits.dtype == mx.float16),
            ("CHECK_CERTIFICATES", bool(certificate_margin and background_override is None)),
            ("OVERRIDE_BG", background_override is not None),
        ],
        grid=(output_size, 1, 1),
        threadgroup=(min(_THREADGROUP_SIZE, output_size), 1, 1),
        output_shapes=[target_shape],
        output_dtypes=[mx.uint16],
    )[0]


def voxel_argmax(
    logits: array, shape: tuple[int, int, int], classes: int,
    *, channels_last: bool, margin: float = 0.0, background_override: float | None = None,
) -> array:
    """Select source labels, marking insufficient leads with the maximum uint16."""
    mx, _ = import_mlx()
    half = logits.dtype == mx.float16
    count = math.prod(shape)
    bg_bits = _bg_override_bits(background_override, half=half)
    return _voxel_argmax_kernel()(
        inputs=[
            logits.view(mx.uint16 if half else mx.uint32),
            mx.array([classes, count], dtype=mx.int32),
            mx.array([margin], dtype=mx.float32),
            mx.array([bg_bits], dtype=mx.uint32),
        ],
        template=[
            ("CHANNELS_LAST", channels_last), ("ROUND_TO_HALF", half), ("CERTIFY", bool(margin)),
            ("OVERRIDE_BG", background_override is not None),
        ],
        grid=(count, 1, 1), threadgroup=(min(_THREADGROUP_SIZE, count), 1, 1),
        output_shapes=[shape], output_dtypes=[mx.uint16],
    )[0]


class StreamingDeviceRestorer:
    """Restore ``uint16`` labels slab-by-slab from streaming channels-last logit slabs.

    Produces the exact bits of ``resample_device_logits_argmax`` for order-1 trilinear
    resampling without allocating a full-volume ``device_logits`` buffer.
    """

    def __init__(
        self,
        source_shape: tuple[int, int, int],
        target_shape: tuple[int, int, int],
        classes: int,
        *,
        round_to_half: bool,
        background_override: float | None = None,
    ) -> None:
        mx, _ = import_mlx()
        self.source_shape = source_shape
        self.target_shape = target_shape
        self.classes = classes
        self.round_to_half = round_to_half
        self.background_override = background_override
        coordinate_arrays, offsets = _coordinate_metadata(source_shape, target_shape)
        self._coord_mx = tuple(mx.array(item) for item in coordinate_arrays)
        self._offsets = offsets
        self._z0 = np.asarray(coordinate_arrays[0][: target_shape[0]], dtype=np.int32)
        self._z1 = np.asarray(coordinate_arrays[1][: target_shape[0]], dtype=np.int32)
        self._bg_override = mx.array(
            [0.0 if background_override is None else float(background_override)],
            dtype=mx.float32,
        )
        self._next_tz = 0
        self._carry_start = 0
        self._carry_plane: array | None = None
        self._output = np.empty(target_shape, dtype=np.uint16)

    def push_slab(self, s0: int, s1: int, slab: array) -> None:
        """Consume evaluated source depth slab ``[s0, s1)`` and restore ready target Z planes."""
        import mlx.core as core

        mx, _ = import_mlx()
        if s1 <= s0:
            return
        if self.round_to_half:
            score_words = slab.view(mx.uint16)
            magnitude = cast("int", mx.max(mx.bitwise_and(score_words, 0x7fff)).item())
            if magnitude >= _HALF_INFINITY_BITS:
                raise ContractError("fused restoration requires finite float16 logits")
        else:
            if not bool(mx.all(mx.isfinite(slab)).item()):
                raise ContractError("sliding-window inference produced non-finite logits")
            if not bool(mx.all(core.abs(slab) <= _MAXIMUM_FUSED_MAGNITUDE).item()):
                raise FusedRestoreRangeError(
                    "fused restoration logits exceed the stable magnitude range"
                )

        if self._carry_plane is not None and self._carry_start == s0 - 1:
            combined = mx.concatenate((self._carry_plane, slab), axis=0)
            slab_base = self._carry_start
        else:
            combined = slab
            slab_base = s0
        mx.eval(combined)

        tz_start = self._next_tz
        tz_end = tz_start
        target_z = self.target_shape[0]
        while (
            tz_end < target_z
            and int(self._z0[tz_end]) >= slab_base
            and int(self._z1[tz_end]) < s1
        ):
            tz_end += 1

        if tz_end > tz_start:
            tz_count = tz_end - tz_start
            out_shape = (tz_count, self.target_shape[1], self.target_shape[2])
            out_size = math.prod(out_shape)
            parameters = mx.array(
                [
                    self.classes, int(combined.shape[0]),
                    self.source_shape[1], self.source_shape[2],
                    tz_count, self.target_shape[1], self.target_shape[2], out_size,
                    *self._offsets, slab_base, tz_start,
                ],
                dtype=mx.int32,
            )
            labels = _fused_kernel()(
                inputs=[combined, parameters, *self._coord_mx, parameters, self._bg_override],
                template=[
                    ("CHANNELS_LAST", True),
                    ("ROUND_TO_HALF", self.round_to_half),
                    ("CHECK_CERTIFICATES", False),
                    ("OVERRIDE_BG", self.background_override is not None),
                ],
                grid=(out_size, 1, 1),
                threadgroup=(min(_THREADGROUP_SIZE, out_size), 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.uint16],
            )[0]
            mx.eval(labels)
            self._output[tz_start:tz_end] = np.asarray(labels, dtype=np.uint16)
            del labels
            self._next_tz = tz_end

        self._carry_plane = mx.contiguous(slab[-1:])
        mx.eval(self._carry_plane)
        self._carry_start = s1 - 1
        del combined

    def finish(self) -> npt.NDArray[np.uint16]:
        """Verify all target Z planes were restored and release the carried boundary plane."""
        self._carry_plane = None
        if self._next_tz != self.target_shape[0]:
            raise ContractError(
                f"streaming restoration completed {self._next_tz} of {self.target_shape[0]} planes"
            )
        return self._output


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
                raise ContractError("fused restoration requires finite float16 logits")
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
        name="nnunet_mlx_voxel_argmax",
        input_names=["logits", "parameters", "margin", "bg_override_bits"],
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
            "bg_override",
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
