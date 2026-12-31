"""MLX-native array inference, fold averaging, and probability/label conversion."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache, partial
from math import prod
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec, validate_tile
from nnunet_mlx.prediction.sliding_window import (
    CascadeInput,
    InputArray,
    predict_host_logits,
    queue_single_tile_slices,
    visit_fold_slabs,
)
from nnunet_mlx.runtime import validate_inference_execution

if TYPE_CHECKING:
    from mlx.core import Dtype, array

    from nnunet_mlx.model.types import PredictionModel

type HostArray = npt.NDArray[np.generic]
type FloatArray = npt.NDArray[np.float32]
type LogitArray = npt.NDArray[np.float16] | npt.NDArray[np.float32]

_MAX_LABEL = np.iinfo(np.uint16).max


def average_fold_logits(
    models: Sequence[PredictionModel],
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_outputs: int,
    mirroring_axes: Sequence[int] = (),
    step_fraction: float = 0.5,
    accumulation: str = "float32",
) -> LogitArray:
    """Average per-fold sliding-window logits, following upstream's ensemble arithmetic.

    Args:
        models: One callable per fold, each mapping a channels-last tile to logits.
        data_channels_first: Host or MLX finite float32 preprocessed ``(C, *spatial)`` data in the
            plans' axis order.
        patch_size: Patch shape. With two entries, ``(C, S, H, W)`` data runs
            slice by slice along ``S`` and ``(C, H, W)`` data runs directly.
        num_outputs: Number of network output channels.
        mirroring_axes: Spatial axes for test-time mirroring.
        step_fraction: Sliding-window stride as a fraction of the patch size.
        accumulation: ``"float32"`` or ``"nnunet-fp16"``; see ``predict_host_logits``.

    Returns:
        ``(num_outputs, *spatial)`` logits: the fold sum divided by the number of
        folds. With ``nnunet-fp16`` each fold is rounded to float16 before the
        in-order sum and division and the result stays float16, because upstream
        keeps half tensors through the ensemble and its restoration rounds
        resampled logits back to that dtype. Otherwise the result is float32.

    Raises:
        ContractError: If ``models`` is empty or any fold or the average is non-finite.
    """

    if not models:
        raise ContractError("fold inference requires at least one model")
    patch = tuple(int(value) for value in patch_size)
    folds = (
        _predict_model_logits(
            model,
            data_channels_first,
            patch_size=patch,
            num_outputs=num_outputs,
            mirroring_axes=mirroring_axes,
            step_fraction=step_fraction,
            accumulation=accumulation,
        )
        for model in models
    )
    return combine_fold_logits(folds, count=len(models), accumulation=accumulation)


def combine_fold_logits(
    folds: Iterable[LogitArray],
    *,
    count: int,
    accumulation: str = "float32",
) -> LogitArray:
    """Average already-predicted per-fold logits in nnU-Net accumulation order."""
    if count < 1:
        raise ContractError("fold inference requires at least one model")
    if accumulation not in {"float32", "nnunet-fp16"}:
        raise ContractError(f"unsupported sliding-window accumulation {accumulation!r}")
    stream = iter(folds)
    fp16 = accumulation == "nnunet-fp16"
    first = next(stream, None)
    if first is None:
        raise ContractError("fold inference yielded fewer folds than expected")
    # The source adds already rounded folds, including the first fold.
    if fp16:
        total: LogitArray = np.asarray(first, dtype=np.float16)
        if count > 1 and not total.flags.writeable:
            total = total.copy()
    elif count > 1:
        total = np.array(first, dtype=np.float32, copy=True)
    else:
        total = np.asarray(first, dtype=np.float32)
    del first
    if count == 1:
        if next(stream, None) is not None:
            raise ContractError("fold inference yielded more folds than expected")
        if not np.isfinite(total).all():
            raise ContractError("fold averaging produced non-finite logits")
        return total
    seen = 1
    for values in stream:
        seen += 1
        if seen > count:
            raise ContractError("fold inference yielded more folds than expected")
        term = np.asarray(values, dtype=np.float16) if fp16 else values
        del values
        if term.shape != total.shape:
            raise ContractError(
                f"fold logits disagree on shape: {total.shape} vs {term.shape}"
            )
        # Leave overflow to the finite check, independent of caller NumPy settings.
        with np.errstate(over="ignore"):
            total += term
        del term
    if seen != count:
        raise ContractError("fold inference yielded fewer folds than expected")
    # A finite half-precision mean may round below the smallest subnormal.
    with np.errstate(under="ignore"):
        total /= np.float32(count)
    if not np.isfinite(total).all():
        raise ContractError("fold averaging produced non-finite logits")
    return total


def average_fold_device_logits(
    models: Sequence[PredictionModel],
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_outputs: int,
    mirroring_axes: Sequence[int] = (),
    step_fraction: float = 0.5,
    accumulation: str = "float32",
) -> array:
    """Average 3-D fold logits on Metal as channels-last `(*spatial,C)` arrays.

    Values and dtype equal ``average_fold_logits`` transposed: folds are summed in
    order in the accumulation dtype and divided in float32, then rounded back to
    float16 for ``nnunet-fp16``. Later folds update the first fold's volume slab by slab.
    Non-finite fold or averaged logits raise ``ContractError``.
    """
    from nnunet_mlx.prediction.sliding_window import predict_device_logits
    from nnunet_mlx.runtime import import_mlx

    if not models:
        raise ContractError("fold inference requires at least one model")
    if len(patch_size) != 3:
        raise ContractError("device fold averaging requires a three-dimensional patch")
    mx, _ = import_mlx()
    first, *remaining = models
    total = predict_device_logits(
        first, data_channels_first, patch_size=patch_size, num_classes=num_outputs,
        mirroring_axes=mirroring_axes, step_fraction=step_fraction, accumulation=accumulation,
    )
    if not _device_all_finite(total):
        raise ContractError("sliding-window inference produced non-finite logits")
    if not remaining:
        return total
    for model in remaining:
        predict_device_logits(
            model, data_channels_first, patch_size=patch_size, num_classes=num_outputs,
            mirroring_axes=mirroring_axes, step_fraction=step_fraction,
            accumulation=accumulation, add_to=total,
        )
    # Wait for the final fold's completion handlers to drop references to total
    # so the compiled float32 division can reuse its buffer instead of allocating
    # full-volume float32 and bool temporaries.
    mx.synchronize()
    divide = _device_fold_divider(total.dtype)
    total = divide(total, mx.array(len(models), dtype=mx.float32))
    mx.eval(total)
    if not _device_all_finite(total):
        raise ContractError("fold averaging produced non-finite logits")
    return total


@lru_cache(maxsize=2)
def _device_fold_divider(dtype: Dtype) -> Callable[[array, array], array]:
    """Compile float32 fold division and cast back without a full float32 buffer."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()

    def divide(total: array, count: array) -> array:
        return (total.astype(mx.float32) / count).astype(dtype)

    return mx.compile(divide, shapeless=True)


def _device_all_finite(volume: array) -> bool:
    """Check finiteness in bounded first-axis slabs to avoid a full-volume bool mask."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    plane_bytes = prod(volume.shape[1:]) * volume.itemsize
    chunk = max(1, (256 << 20) // max(1, plane_bytes))
    for start in range(0, int(volume.shape[0]), chunk):
        if not bool(mx.all(mx.isfinite(volume[start : start + chunk])).item()):
            return False
    return True


def accumulate_mapped_folds(
    predictor: ArrayPredictor, data: InputArray, totals: HostArray,
    *, labels: npt.NDArray[np.uint16] | None,
    background_override: float | None = None,
) -> None:
    """Accumulate ordered folds on Metal, staging only the running sums in mapped DHWC storage.

    Each normalized fold is rounded before addition. On the last fold, reduce
    same-grid labels immediately or write the rounded mean for interpolation.
    """
    from nnunet_mlx.kernels.metal_restore import voxel_argmax
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    folds = len(predictor.models)
    count = mx.array(folds, dtype=mx.float32)
    divide = _device_fold_divider(mx.float16 if totals.dtype == np.float16 else mx.float32)

    def update(index: int, destination: slice, slab: array) -> None:
        finite = mx.all(mx.isfinite(slab))
        total = mx.array(totals[destination]) + slab if index else slab
        last = index + 1 == folds
        if last:
            total = divide(total, count)
            total_finite = mx.all(mx.isfinite(total))
            if background_override is not None:
                total[..., 0] = background_override
                total_finite = total_finite & mx.all(mx.isfinite(total[..., 0]))
            mx.eval(finite, total, total_finite)
        else:
            total_finite = mx.array(True)
            mx.eval(finite, total)
        if not bool(finite.item()):
            raise ContractError("sliding-window inference produced non-finite logits")
        if last and not bool(total_finite.item()):
            raise ContractError("fold averaging produced non-finite logits")
        if last and labels is not None:
            shape = (total.shape[0], total.shape[1], total.shape[2])
            reduced = voxel_argmax(total, shape, predictor.num_outputs, channels_last=True)
            labels[destination] = np.asarray(reduced)
        else:
            totals[destination] = np.asarray(total)

    visit_fold_slabs(
        predictor.models, data, patch_size=predictor.patch_size,
        num_classes=predictor.num_outputs, mirroring_axes=predictor.mirroring_axes,
        step_fraction=predictor.step_fraction, accumulation=predictor.accumulation,
        consume=update,
    )


def device_logits_to_host(logits: array) -> LogitArray:
    """Copy channels-last `(*spatial,C)` device logits to channel-first host logits.

    Float16 logits stay float16: restoration rounds resampled values back to them.
    """
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    if logits.dtype == mx.float16:
        return np.ascontiguousarray(np.moveaxis(np.asarray(logits, dtype=np.float16), -1, 0))
    return np.ascontiguousarray(np.moveaxis(np.asarray(logits, dtype=np.float32), -1, 0))


def _predict_model_logits(
    model: PredictionModel,
    data: InputArray,
    *,
    patch_size: tuple[int, ...],
    num_outputs: int,
    mirroring_axes: Sequence[int],
    step_fraction: float,
    accumulation: str,
) -> LogitArray:
    # A 2-D network on (C, S, H, W) data runs on each slice along axis 1 independently.
    """Run sliding-window logits for one model, in the accumulation dtype."""
    predict = partial(
        predict_host_logits, model, patch_size=patch_size, num_classes=num_outputs,
        mirroring_axes=mirroring_axes, step_fraction=step_fraction, accumulation=accumulation,
    )
    if len(patch_size) == 2 and data.ndim == 4:
        if data.shape[1] == 0:
            raise ContractError("2-D volume inference requires at least one slice")
        # Each slice is already restored to its input size. Write it into the
        # final channel-first volume instead of retaining slices alongside stack.
        shape = (num_outputs, *data.shape[1:])
        output: LogitArray = (
            np.empty(shape, dtype=np.float16)
            if accumulation == "nnunet-fp16"
            else np.empty(shape, dtype=np.float32)
        )
        if (
            isinstance(data, np.ndarray) and data.shape[1] > 1
            and accumulation in ("float32", "nnunet-fp16") and not mirroring_axes
            and all(0 < size <= tile <= 256 for size, tile in zip(
                data.shape[2:], patch_size, strict=True,
            ))
        ):
            from nnunet_mlx.model.network import PlainConvUNet

            if type(model) is PlainConvUNet and not cast(PlainConvUNet, model).training:
                queue_single_tile_slices(model, data, output, patch_size, step_fraction)
                return output
        for slice_index in range(int(data.shape[1])):
            plane = CascadeInput(
                data.images[:, slice_index], data.labels[slice_index], data.foreground,
            ) if isinstance(data, CascadeInput) else data[:, slice_index]
            output[:, slice_index] = predict(plane)
        return output
    return predict(data)


def logits_to_probabilities(logits: HostArray, *, has_regions: bool) -> FloatArray:
    """Convert finite ``(C, H, W)`` or ``(C, D, H, W)`` logits to probabilities.

    Region channels use independent sigmoids; class channels use a softmax
    across axis 0. Return contiguous float32 data with the input shape without
    modifying the input. Class normalization uses one owned output buffer while
    retaining the input's memory order for the float32 class reduction.
    Malformed rank or non-finite values raise ``ContractError``.
    """
    raw = np.asarray(logits)
    if (
        raw.dtype.hasobject
        or raw.dtype.kind not in "biuf"
        or raw.ndim not in (3, 4)
        or any(dim < 1 for dim in raw.shape)
    ):
        raise ContractError(f"expected finite channel-first 2-D/3-D logits, got {raw.shape}")
    values = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ContractError(f"expected finite channel-first 2-D/3-D logits, got {values.shape}")
    if has_regions:
        probabilities = _stable_sigmoid(values)
    else:
        # K order preserves NumPy's fast-axis/pairwise reduction choice for
        # Fortran or transposed inputs. Normalize only this owned buffer.
        probabilities = np.empty_like(values, order="K")
        np.subtract(values, np.max(values, axis=0, keepdims=True), out=probabilities)
        np.exp(probabilities, out=probabilities)
        np.divide(
            probabilities, np.sum(probabilities, axis=0, keepdims=True), out=probabilities,
        )
    return np.ascontiguousarray(probabilities, dtype=np.float32)


def _stable_sigmoid(values: FloatArray) -> FloatArray:
    """Compute sigmoid probabilities without overflowing large-magnitude logits."""
    numerator = np.abs(values)
    np.negative(numerator, out=numerator)
    np.exp(numerator, out=numerator)
    denominator = numerator + np.float32(1)
    # Both branches use exp(-abs(x)). Only their numerators differ.
    np.copyto(numerator, np.float32(1), where=values >= 0)
    return np.divide(numerator, denominator, out=numerator)


def probabilities_to_segmentation(
    probabilities: HostArray,
    *,
    regions_class_order: Sequence[int] | None,
) -> npt.NDArray[np.uint16]:
    """Decode channel-first 2D/3D probabilities to a uint16 spatial label map.

    With no region order, labels are axis-0 argmax indices. Otherwise, each
    channel exceeding 0.5 writes its corresponding positive label; later
    channels overwrite earlier labels on overlap. Unselected voxels stay zero.
    Scores must be finite, and every class or region label must fit in uint16.
    """
    raw = np.asarray(probabilities)
    if (
        raw.dtype.hasobject
        or raw.dtype.kind not in "biuf"
        or raw.ndim not in (3, 4)
        or any(dim < 1 for dim in raw.shape)
    ):
        raise ContractError(
            f"expected finite channel-first 2-D/3-D probabilities, got {raw.shape}"
        )
    values = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ContractError(
            f"expected finite channel-first 2-D/3-D probabilities, got {values.shape}"
        )
    if regions_class_order is None:
        if not 1 <= int(values.shape[0]) <= _MAX_LABEL + 1:
            raise ContractError("probability class indices must fit in uint16")
        return np.asarray(np.argmax(values, axis=0), dtype=np.uint16)
    order = _validated_region_order(regions_class_order, int(values.shape[0]))
    segmentation = np.zeros(values.shape[1:], dtype=np.uint16)
    for channel, label in enumerate(order):
        segmentation[values[channel] > 0.5] = label
    return segmentation


def _validated_region_order(regions_class_order: Sequence[int], channels: int) -> tuple[int, ...]:
    """Validate the class order used to map region predictions to labels."""
    order = tuple(int(label) for label in regions_class_order)
    if len(order) != channels or any(not 1 <= label <= _MAX_LABEL for label in order):
        raise ContractError(
            "regions_class_order must match the channels and use positive uint16 labels"
        )
    return order


class ArrayPredictor:
    """Predict from already-preprocessed ``(C, *spatial)`` arrays with a fold ensemble.

    Method names follow upstream's ``nnUNetPredictor``. Every model is checked with
    ``validate_inference_execution``, so architectures outside the supported envelope
    are rejected at construction. ``regions_class_order`` is ``None`` for class-based
    models, which then need at least two output channels; label decoding happens
    after restoration, outside this class.
    """

    def __init__(
        self,
        models: Sequence[PredictionModel],
        *,
        patch_size: Sequence[int],
        num_outputs: int,
        mirroring_axes: Sequence[int] = (),
        regions_class_order: Sequence[int] | None = None,
        step_fraction: float = 0.5,
        accumulation: str = "float32",
    ) -> None:
        """Bind the models, patch settings and dataset label semantics for prediction."""
        if regions_class_order is None and num_outputs < 2:
            raise ContractError("class inference requires at least two output channels")
        if not models:
            raise ContractError("predictor requires at least one fold model")
        self.patch_size = tuple(int(value) for value in patch_size)
        for model in models:
            validate_inference_execution(model)
            spec = getattr(model, "spec", None)
            if isinstance(spec, PlainConvUNetSpec | ResidualEncoderUNetSpec):
                validate_tile(spec, self.patch_size)
        self.models = tuple(models)
        self.num_outputs = num_outputs
        self.mirroring_axes = tuple(int(axis) for axis in mirroring_axes)
        self.step_fraction = step_fraction
        self.accumulation = accumulation

    def predict_logits_from_preprocessed_data(self, data_channels_first: InputArray) -> LogitArray:
        """Return fold-averaged host logits ``(num_outputs, *spatial)``, float16 for nnunet-fp16."""
        return average_fold_logits(
            self.models,
            data_channels_first,
            patch_size=self.patch_size,
            num_outputs=self.num_outputs,
            mirroring_axes=self.mirroring_axes,
            step_fraction=self.step_fraction,
            accumulation=self.accumulation,
        )

    def predict_device_logits_from_preprocessed_data(
        self, data_channels_first: InputArray,
    ) -> array:
        """Return fold-averaged logits left on Metal, channels-last ``(*spatial, C)`` (3-D only)."""
        return average_fold_device_logits(
            self.models,
            data_channels_first,
            patch_size=self.patch_size,
            num_outputs=self.num_outputs,
            mirroring_axes=self.mirroring_axes,
            step_fraction=self.step_fraction,
            accumulation=self.accumulation,
        )
