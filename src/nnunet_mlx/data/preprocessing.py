"""Torch-free nnU-Net v2 default raw-case preprocessing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Literal, cast, overload

import numpy as np
import numpy.typing as npt

from nnunet_mlx.contracts import parse_number as _number
from nnunet_mlx.data.resampling import (
    compute_new_shape,
    resample_probabilities_or_data,
    resample_segmentation,
)
from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import PlansContract

if TYPE_CHECKING:
    from mlx.core import array

type FloatArray = npt.NDArray[np.float32]
type HostArray = npt.NDArray[np.generic]


@dataclass(frozen=True, slots=True)
class PreprocessingGeometry:
    """Crop bounds and voxel spacings in the plans' spatial axis order."""

    bounding_box: tuple[tuple[int, int], ...]
    source_spacing: tuple[float, ...]
    target_spacing: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PreprocessedRawCase[T = FloatArray]:
    """Preprocessed raw case: ``data`` (C, X, Y, Z) float32 in the plans' axis order and spacing.

    ``data`` stays on the host by default. With ``prefer_mlx``, changed-shape
    Torch resampling returns an MLX array for device padding and tiling.
    ``previous_stage`` is the resampled cascade label map (1, X, Y, Z), or ``None``.
    ``properties`` extends the input properties with ``shape_before_cropping``,
    ``bbox_used_for_cropping`` and ``shape_after_cropping_and_before_resampling``,
    all in the plans' axis order, which restoration needs to invert the crop.
    """

    data: T
    previous_stage: HostArray | None
    properties: dict[str, object]
    geometry: PreprocessingGeometry


@overload
def preprocess_raw_case(
    data: npt.NDArray[np.generic], properties: Mapping[str, object], plans: PlansContract,
    *, segmentation_previous_stage: HostArray | None = None,
    prefer_mlx: Literal[False] = False,
) -> PreprocessedRawCase[FloatArray]: ...


@overload
def preprocess_raw_case(
    data: npt.NDArray[np.generic], properties: Mapping[str, object], plans: PlansContract,
    *, segmentation_previous_stage: HostArray | None = None, prefer_mlx: bool,
) -> PreprocessedRawCase[FloatArray] | PreprocessedRawCase[array]: ...


def preprocess_raw_case(
    data: npt.NDArray[np.generic],
    properties: Mapping[str, object],
    plans: PlansContract,
    *,
    segmentation_previous_stage: HostArray | None = None,
    prefer_mlx: bool = False,
) -> PreprocessedRawCase[FloatArray] | PreprocessedRawCase[array]:
    """Apply transpose, nonzero crop, normalization, and plan resampling.

    Follows upstream's ``DefaultPreprocessor.run_case_npy`` step order.

    Args:
        data: Raw modalities, (C, X, Y, Z) in the array axis order produced by
            ``nnunet_mlx.storage.imageio`` (the reverse of SimpleITK's physical
            x, y, z order). 2-D inputs use a singleton leading spatial axis.
            Real integer or floating-point values must remain finite when cast to
            float32; complex data is rejected.
        properties: Must contain ``"spacing"``, three positive voxel sizes in mm in
            the same axis order as ``data``'s spatial axes (before the transpose).
        plans: Parsed plans for the selected configuration. Null spacing entries
            keep this image's spacing on those axes after transposition.
        prefer_mlx: Retain changed-shape Torch resampling results on Metal,
            including cascade cases; other paths return host data.
        segmentation_previous_stage: Cascade input, (1, X, Y, Z) non-negative
            integer labels representable in int32, in the same axis order as ``data``.

    Returns:
        The preprocessed case. ``data`` is normalized per channel according to
        ``plans.configuration.normalization_schemes`` after cropping.

    Raises:
        ContractError: If shapes, spacing or dtypes violate the contract, the image
            has no nonzero voxels, or a normalization scheme is unsupported.
    """

    values = np.asarray(data)
    if values.ndim != 4 or int(values.shape[0]) < 1:
        raise ContractError("raw nnU-Net cases must have CXYZ layout")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ContractError("raw nnU-Net cases must contain finite real numeric values")
    previous = _validate_previous_stage(segmentation_previous_stage, values.shape[1:])
    configuration = plans.configuration
    if len(configuration.normalization_schemes) != int(values.shape[0]):
        raise ContractError("normalization schemes do not match the input channels")
    result_properties = dict(properties)
    spacing = _float_tuple(result_properties.get("spacing"), name="image spacing")
    if len(spacing) != 3:
        raise ContractError("raw medical-image spacing must contain three values")
    transpose = (0, *(axis + 1 for axis in plans.transpose_forward))
    with np.errstate(over="ignore"):
        transposed = np.asarray(values.transpose(transpose), dtype=np.float32)
    if values.dtype != np.float32 and not np.isfinite(transposed).all():
        raise ContractError("raw nnU-Net cases must remain finite after float32 conversion")
    transposed_previous = None if previous is None else np.asarray(previous.transpose(transpose))
    original_spacing = tuple(spacing[axis] for axis in plans.transpose_forward)
    result_properties["shape_before_cropping"] = tuple(transposed.shape[1:])
    # Only masked z-score normalization and cascade labels consume the filled mask.
    mask_required = transposed_previous is not None or any(
        scheme == "ZScoreNormalization" and use_mask
        for scheme, use_mask in zip(
            configuration.normalization_schemes, configuration.use_mask_for_norm, strict=True,
        )
    )
    cropped, mask, cropped_previous, bounding_box = crop_to_nonzero(
        transposed, transposed_previous, mask_required=mask_required,
    )
    result_properties["bbox_used_for_cropping"] = [list(pair) for pair in bounding_box]
    result_properties["shape_after_cropping_and_before_resampling"] = tuple(cropped.shape[1:])
    normalized = _normalize(cropped, mask if cropped_previous is None else cropped_previous, plans)
    target_spacing = configuration.resolve_spacing(original_spacing)
    new_shape = compute_new_shape(normalized.shape[1:], original_spacing, target_spacing)
    resampled = resample_probabilities_or_data(
        normalized,
        new_shape,
        original_spacing,
        target_spacing,
        configuration.data_resampling,
        prefer_mlx=prefer_mlx,
    )
    resampled_previous = (
        None
        if cropped_previous is None
        else resample_segmentation(
            cropped_previous,
            new_shape,
            original_spacing,
            target_spacing,
            configuration.segmentation_resampling,
        )
    )
    geometry = PreprocessingGeometry(bounding_box, original_spacing, target_spacing)
    return cast(
        "PreprocessedRawCase[FloatArray] | PreprocessedRawCase[array]",
        PreprocessedRawCase(resampled, resampled_previous, result_properties, geometry),
    )


def mask_bounds(mask: npt.NDArray[np.bool_]) -> tuple[tuple[int, int], ...] | None:
    """Return half-open bounds of the selected voxels, or None for an empty mask."""
    bounds: list[tuple[int, int]] = []
    for axis in range(mask.ndim):
        others = tuple(other for other in range(mask.ndim) if other != axis)
        occupied = np.flatnonzero(np.any(mask, axis=others))
        if not occupied.size:
            return None
        bounds.append((int(occupied[0]), int(occupied[-1]) + 1))
    return tuple(bounds) if bounds or bool(mask) else None


def crop_to_nonzero(
    data: FloatArray,
    previous_stage: HostArray | None,
    *,
    mask_required: bool = True,
) -> tuple[
    FloatArray,
    npt.NDArray[np.int8],
    HostArray | None,
    tuple[tuple[int, int], ...],
]:
    """Crop to the shared nonzero bounds, retaining mask semantics when needed.

    The nonzero mask is true where any channel of ``data`` (C, X, Y, Z) is nonzero,
    with enclosed holes filled, as in upstream's ``crop_to_nonzero``.
    ``mask_required=False`` returns an unused zero mask. Enclosed holes do not
    affect crop bounds.

    Returns:
        The cropped float32 data; an int8 mask (1, X, Y, Z) that is 0 inside the
        nonzero region and -1 outside it; the cropped ``previous_stage`` with
        background (0) outside the nonzero region set to -1, or ``None``; and the
        half-open ``(start, stop)`` bounds per spatial axis.

    Raises:
        ContractError: If ``data`` has no nonzero voxel.
    """
    if not mask_required and previous_stage is None and data.size:
        spatial = data.shape[1:]
        first = (slice(None),) + (0,) * len(spatial)
        last = (slice(None),) + (-1,) * len(spatial)
        # Two opposite supported corners certify the full bounding box.
        if np.any(data[first]) and np.any(data[last]):
            return (
                np.ascontiguousarray(data[:], dtype=np.float32),
                np.zeros((1, *spatial), dtype=np.int8), None,
                tuple((0, length) for length in spatial),
            )
    mask = np.any(data, axis=0)
    bounding_box = mask_bounds(mask)
    if bounding_box is None:
        raise ContractError("raw nnU-Net case has no nonzero voxels")
    slices = tuple(slice(start, stop) for start, stop in bounding_box)
    cropped = np.ascontiguousarray(data[(slice(None), *slices)], dtype=np.float32)
    cropped_mask = mask[slices]
    if mask_required:
        # Every background voxel on a crop face connects to the grid boundary.
        cropped_mask = np.asarray(_binary_fill_holes()(cropped_mask), dtype=bool)
    segmentation_mask = (
        np.where(cropped_mask, np.int8(0), np.int8(-1))[None]
        if mask_required else np.zeros((1, *cropped.shape[1:]), dtype=np.int8)
    )
    cropped_previous = None
    if previous_stage is not None:
        # Sentinels belong to this crop, never to a reusable caller-owned array.
        cropped_previous = np.array(previous_stage[(slice(None), *slices)], order="C", copy=True)
        outside = (cropped_previous == 0) & ~cropped_mask[None]
        cropped_previous[outside] = -1
    return cropped, segmentation_mask, cropped_previous, bounding_box


def _validate_previous_stage(
    segmentation: HostArray | None, spatial_shape: Sequence[int]
) -> HostArray | None:
    """Validate a cascade previous-stage label map of shape ``(1, *spatial_shape)``.

    Returns contiguous int32 labels; non-integer, negative or int32-overflowing
    values raise ``ContractError``.
    """
    if segmentation is None:
        return None
    values = np.asarray(segmentation)
    if values.shape != (1, *spatial_shape):
        raise ContractError("previous-stage segmentation shape does not match the image")
    if not np.issubdtype(values.dtype, np.integer):
        raise ContractError("previous-stage segmentation must contain integer labels")
    integer_values = cast(npt.NDArray[np.integer], values)
    if np.any(integer_values < 0):
        raise ContractError("raw previous-stage segmentation labels must be non-negative")
    if np.any(integer_values > np.iinfo(np.int32).max):
        raise ContractError("raw previous-stage segmentation labels must fit in int32")
    return np.ascontiguousarray(integer_values, dtype=np.int32)


def _normalize(
    data: FloatArray,
    segmentation_mask: HostArray,
    plans: PlansContract,
) -> FloatArray:
    """Apply each channel's normalization scheme in owned crop storage.

    ``data`` is ``(C, *spatial)``; the mask is the ``(1, *spatial)`` non-zero crop
    segmentation used by schemes with ``use_mask_for_norm`` (labels >= 0).
    Previous-stage foreground remains eligible even outside image support.
    Non-finite output raises.
    """
    # Basic crop slicing borrows the input until contiguity requires a copy.
    result = data if data.flags.owndata else data.copy()
    configuration = plans.configuration
    for channel, scheme in enumerate(configuration.normalization_schemes):
        image = result[channel]
        if scheme == "CTNormalization":
            intensity = plans.intensity_properties.get(str(channel), {})
            mean = _number(intensity.get("mean"), name="CT mean")
            deviation = _positive_number(intensity.get("std"), name="CT std")
            lower = _number(intensity.get("percentile_00_5"), name="CT lower percentile")
            upper = _number(intensity.get("percentile_99_5"), name="CT upper percentile")
            if lower > upper:
                raise ContractError("CT intensity percentiles are reversed")
            np.clip(image, lower, upper, out=image)
            image -= mean
            image /= max(deviation, 1e-8)
        elif scheme == "ZScoreNormalization":
            labels = cast(npt.NDArray[np.signedinteger], segmentation_mask[0])
            mask = labels >= 0 if configuration.use_mask_for_norm[channel] else None
            selected = image.reshape(-1) if mask is None else image[mask]
            if not len(selected):
                raise ContractError("z-score normalization mask is empty")
            mean, deviation = float(selected.mean()), float(selected.std())
            selected -= mean
            selected /= max(deviation, 1e-8)
            if mask is not None:
                image[mask] = selected
        elif scheme == "RescaleTo01Normalization":
            image -= float(image.min())
            image /= max(float(image.max()), 1e-8)
        elif scheme == "RGBTo01Normalization":
            if float(image.min()) < 0 or float(image.max()) > 255:
                raise ContractError("RGB normalization requires values in [0, 255]")
            image /= 255
        elif scheme != "NoNormalization":
            raise ContractError(f"unsupported nnU-Net normalization scheme {scheme!r}")
    if not np.isfinite(result).all():
        raise ContractError("normalization produced non-finite values")
    return result


def _float_tuple(value: object, *, name: str) -> tuple[float, ...]:
    """Parse a sequence of positive numeric values as floats."""
    if not isinstance(value, list | tuple):
        raise ContractError(f"{name} must be an array")
    result: list[float] = []
    for item in cast(Sequence[object], value):
        result.append(_positive_number(item, name=name))
    return tuple(result)


def _positive_number(value: object, *, name: str) -> float:
    """Require a positive numeric value."""
    result = _number(value, name=name)
    if result <= 0:
        raise ContractError(f"{name} must be positive")
    return result


def _binary_fill_holes() -> Callable[..., npt.NDArray[np.generic]]:
    """Resolve the SciPy hole-filling operation for nonzero masks."""
    function = import_module("scipy.ndimage").binary_fill_holes
    return cast(Callable[..., npt.NDArray[np.generic]], function)


def labelmap_to_one_hot(segmentation: HostArray, labels: Sequence[int]) -> npt.NDArray[np.float32]:
    """Convert one integer label map to upstream cascade foreground channels.

    Returns a float32 array (n_foreground, *spatial) with one binary channel per
    nonzero entry of ``labels``, in the order given.
    """

    values = np.asarray(segmentation)
    if values.ndim not in (2, 3) or not np.issubdtype(values.dtype, np.integer):
        raise ContractError("cascade input must be one integer 2-D/3-D label map")
    foreground = tuple(label for label in labels if label != 0)
    if not foreground:
        raise ContractError("cascade input requires at least one foreground label")
    return np.ascontiguousarray(
        np.stack([values == label for label in foreground]), dtype=np.float32
    )
