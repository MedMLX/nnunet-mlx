"""Synchronized MLX sliding-window inference for 2-D/3-D nnU-Net logits."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib import import_module
from itertools import batched, combinations, product, tee
from math import ceil, prod
from sys import maxsize
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from medmlx_core.typing import IndexedUpdates, MlxRuntime

from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_mirror import add_mirrored_view
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import Dtype, array

    from nnunet_mlx.model.types import PredictionModel

type HostArray = npt.NDArray[np.generic]
type FloatArray = npt.NDArray[np.float32]
type InputArray = HostArray | array | CascadeInput
type LogitArray = npt.NDArray[np.float16] | npt.NDArray[np.float32]

_MIRROR_OUTPUT_BUDGET_BYTES = 256 * 1024**2
_FINALIZE_SLAB_BUDGET_BYTES = 256 * 1024**2
_CONSTANT_TILE_BUDGET_BYTES = 32 * 1024**2


@dataclass(frozen=True, slots=True)
class CascadeInput:
    """Keep one label map until a tile needs its channels-last foreground planes."""

    images: FloatArray
    labels: HostArray
    foreground: tuple[int, ...]

    @classmethod
    def prepare(cls, images: FloatArray, labels: HostArray, classes: Sequence[int]) -> CascadeInput:
        """Preserve exact labels, including the -1 mask sentinel and large class IDs."""
        foreground = tuple(label for label in classes if label != 0)
        if not foreground:
            raise ContractError("cascade input requires at least one foreground label")
        if labels.shape != images.shape[1:] or labels.dtype.kind not in "iu":
            raise ContractError("cascade input requires an aligned integer label map")
        values = cast(npt.NDArray[np.integer], labels)
        if values.itemsize > 1 and int(values.min()) >= -128 and int(values.max()) <= 127:
            labels = values.astype(np.int8)
        return cls(images, labels, foreground)

    @property
    def shape(self) -> tuple[int, ...]:
        """Report the logical network shape, including the foreground channels."""
        return (self.images.shape[0] + len(self.foreground), *self.labels.shape)

    @property
    def ndim(self) -> int:
        return self.images.ndim

    @property
    def nbytes(self) -> int:
        """Budget the physical worker payload."""
        return self.images.nbytes + self.labels.nbytes

    def tile(self, slices: tuple[slice, ...]) -> FloatArray:
        """Expand only this patch, in the label order required by the checkpoint."""
        labels = self.labels[slices]
        result = np.empty((*labels.shape, self.shape[0]), dtype=np.float32)
        count = self.images.shape[0]
        result[..., :count] = np.moveaxis(self.images[(slice(None), *slices)], 0, -1)
        for index, label in enumerate(self.foreground, start=count):
            np.equal(labels, label, out=result[..., index], casting="unsafe")
        return result


def compute_steps(
    image_size: Sequence[int],
    patch_size: Sequence[int],
    *,
    step_fraction: float = 0.5,
) -> tuple[tuple[int, ...], ...]:
    """Return per-axis patch start offsets, as upstream's ``compute_steps_for_sliding_window``.

    ``image_size`` is the (padded) spatial shape and ``patch_size`` the patch shape
    in the same axis order. Along each axis ideal offsets are evenly spread from 0
    to ``image - patch`` with a stride of at most ``patch * step_fraction``;
    offsets are then rounded to integer voxels, so individual gaps can be larger.

    Raises:
        ContractError: If the shapes or step fraction are invalid, or a requested
            axis requires more offsets than Python can index.
    """
    if not 0 < step_fraction <= 1:
        raise ContractError(f"step_fraction must be in (0, 1], got {step_fraction}")
    if len(image_size) not in (2, 3) or len(patch_size) != len(image_size):
        raise ContractError("sliding-window inference requires matching 2-D or 3-D shapes")
    axes = tuple(
        _axis_steps(int(image), int(patch), step_fraction=step_fraction)
        for image, patch in zip(image_size, patch_size, strict=True)
    )
    return axes


def _axis_steps(image: int, patch: int, *, step_fraction: float) -> tuple[int, ...]:
    """Compute sliding-window start positions along one spatial axis."""
    if patch < 1:
        raise ContractError("sliding-window patch dimensions must be positive")
    if image < patch:
        raise ContractError(f"padded image dimension {image} is smaller than patch {patch}")
    maximum = image - patch
    intervals = maximum / (patch * step_fraction)
    if intervals > maxsize - 1:
        raise ContractError("step_fraction requires too many sliding-window offsets")
    count = ceil(intervals) + 1
    actual = maximum / (count - 1) if count > 1 else 0.0
    return tuple(round(actual * index) for index in range(count))


@lru_cache(maxsize=8)
def gaussian_importance(patch_size: tuple[int, ...]) -> FloatArray:
    """Return the float32 tile weight map: a separable Gaussian scaled to a maximum of 1.

    The Gaussian is centered at ``size // 2`` with sigma ``size / 8`` per axis, as
    upstream's ``compute_gaussian``, but built analytically instead of by filtering
    an impulse, and with exact zeros replaced by the smallest positive normal float32. The
    accumulated logits are divided by the accumulated weights, so the overall scale
    cancels; ``nnunet_fp16_gaussian`` reproduces upstream's scaled float16 map for
    the half-precision path.
    """
    if any(size < 1 for size in patch_size):
        raise ContractError(f"invalid patch size {patch_size}")
    exponent = np.zeros(patch_size, dtype=np.float32)
    for axis, size in enumerate(patch_size):
        center = size // 2
        sigma = size / 8
        coordinates = np.arange(size, dtype=np.float32)
        shape = tuple(size if index == axis else 1 for index in range(len(patch_size)))
        exponent += (((coordinates - center) / sigma) ** 2).reshape(shape)
    values = np.exp(-0.5 * exponent).astype(np.float32, copy=False)
    values /= np.float32(values.max())
    values[values == 0] = np.finfo(np.float32).tiny
    return values


@lru_cache(maxsize=8)
def nnunet_fp16_gaussian(patch_size: tuple[int, ...]) -> npt.NDArray[np.float16]:
    """Match nnU-Net's scaled, rounded Gaussian, including its nonzero floor.

    An impulse at ``size // 2`` is filtered with sigma ``size / 8`` per axis, scaled
    so the maximum is 10 (upstream's ``value_scaling_factor``) and cast to float16.
    Entries that round to zero take the smallest nonzero value.
    """
    gaussian_filter1d = cast(
        Callable[..., npt.NDArray[np.float64]], import_module("scipy.ndimage").gaussian_filter1d
    )
    # A centered impulse has one nonzero tap in each axis pass. The outer
    # products reproduce SciPy's float64 multiplications in the same order.
    weights = np.ones((), dtype=np.float64)
    for size in patch_size:
        impulse = np.zeros(size, dtype=np.float64)
        impulse[size // 2] = 1
        profile = gaussian_filter1d(impulse, size / 8, mode="constant")
        weights = np.multiply.outer(weights, profile)
    weights /= weights[tuple(size // 2 for size in patch_size)] / 10
    rounded = weights.astype(np.float16)
    zeros = rounded == 0
    if zeros.any():
        rounded[zeros] = rounded.min(where=~zeros, initial=np.float16(10))
    return rounded


def predict_host_logits(
    model: PredictionModel,
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_classes: int,
    mirroring_axes: Sequence[int] = (),
    step_fraction: float = 0.5,
    accumulation: str = "float32",
) -> LogitArray:
    """Return finite host ``(num_classes, *spatial)`` logits after synchronized MLX inference.

    Args:
        model: Callable mapping a channels-last tile ``(1, *patch, C_in)`` to float32
            ``(1, *patch, num_classes)`` logits.
        data_channels_first: Host or MLX finite float32 ``(C_in, *spatial)`` input, 2-D or 3-D,
            in the plans' axis order.
        patch_size: Patch shape in the same axis order as ``spatial``.
        num_classes: Number of output channels of ``model``.
        mirroring_axes: Spatial axis indices (0-based, excluding the channel axis)
            for test-time mirroring; every non-empty subset is averaged in, as in
            upstream.
        step_fraction: Tile stride as a fraction of the patch size, in (0, 1].
        accumulation: ``"float32"``, or ``"nnunet-fp16"`` to accumulate and round in
            float16 like upstream's default predictor.

    Returns:
        Gaussian-weighted average in the accumulation dtype, cropped to the input
        extent. Inputs smaller than the patch are zero-padded for inference and the
        padding is removed from the result.

    Raises:
        ContractError: If the input, patch, class count or mirroring axes are invalid,
            the model output has the wrong shape or dtype, or the logits are non-finite.
    """
    patch, axes = _validate_request(data_channels_first, patch_size, num_classes, mirroring_axes)
    padded, crop = _pad_minimum(data_channels_first, patch)
    mx, _ = import_mlx()
    upstream_fp16 = accumulation == "nnunet-fp16"
    dtype = mx.float16 if upstream_fp16 else mx.float32
    normalize = _slab_normalizer(dtype)
    cropped_shape = tuple(int(item.stop - item.start) for item in crop)
    shape = (num_classes, *cropped_shape)
    output: LogitArray = (
        np.empty(shape, dtype=np.float16) if upstream_fp16 else np.empty(shape, dtype=np.float32)
    )

    all_finite = mx.array(True)

    def store_contiguous(destination: slice, channels_first: array) -> None:
        """Store a completed channels-first logits slab on the host."""
        output[:, destination] = np.asarray(channels_first, dtype=output.dtype)

    # A single worker copies one slab to the host while Metal runs later tiles;
    # each normalized slab is evaluated before submission and owned by its task.
    with ThreadPoolExecutor(max_workers=1) as copier:
        pending: list[Future[None]] = []

        def finalize(start: int, stop: int, logits: array, normalizer: array) -> None:
            """Normalize and copy a completed logits slab to the output array."""
            nonlocal all_finite
            placement = _cropped_slab(crop, start, stop)
            if placement is None:
                return
            source, destination = placement
            normalized = normalize(logits[source], normalizer[source])
            perm = (normalized.ndim - 1, *range(normalized.ndim - 1))
            channels_first = mx.contiguous(mx.transpose(normalized, perm))
            del normalized
            all_finite = all_finite & mx.all(mx.isfinite(channels_first))
            mx.eval(channels_first, all_finite)
            while pending:
                pending.pop().result()
            pending.append(copier.submit(store_contiguous, destination, channels_first))

        try:
            _accumulate_logits(
                model, padded, patch=patch, axes=axes, num_classes=num_classes,
                step_fraction=step_fraction, accumulation=accumulation, finalize=finalize,
                finish_update_first=not axes and upstream_fp16,
            )
        finally:
            while pending:
                pending.pop().result()
    if not bool(all_finite.item()):
        raise ContractError("sliding-window inference produced non-finite logits")
    return output


def _slice_batch_size(model: object, patch: tuple[int, ...], mx: MlxRuntime) -> int:
    """Keep the native TS2D cardiac convolutions on their batch-one algorithms."""
    if patch != (256, 256):
        return 1
    from medmlx_core.nax_conv import nax_available

    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.model.topology import PlainConvUNetSpec

    # Four slices would make the 32x32 layers reach MLX's 4096-position
    # Winograd threshold, changing score bits and occasionally the winning label.
    if (
        type(model) is PlainConvUNet and not model.training
        and model.inference_precision == "fast-fp32" and nax_available(mx)
        and model.spec == PlainConvUNetSpec(
            input_channels=2, num_classes=19, features=(32, 64, 128, 256, 512, 512, 512),
            kernel_sizes=((3, 3),) * 7, strides=((1, 1),) + ((2, 2),) * 6,
            encoder_convs=(2,) * 7, decoder_convs=(2,) * 6,
        )
    ):
        return 3
    return 1


def queue_single_tile_slices(
    model: PredictionModel, data: HostArray, output: LogitArray,
    patch: tuple[int, ...], step_fraction: float,
) -> None:
    """Copy completed slices while Metal runs the next group of independent tiles.

    Each slice fits one tile and has no mirrored views. Preserve the Gaussian
    multiplication, addition to zero and accumulator rounding even for one tile.
    """
    compute_steps(patch, patch, step_fraction=step_fraction)
    mx, _ = import_mlx()
    num_classes = int(output.shape[0])
    batch = _slice_batch_size(model, patch, mx)
    half = output.dtype == np.float16
    dtype = mx.float16 if half else mx.float32
    gaussian = mx.array(nnunet_fp16_gaussian(patch) if half else gaussian_importance(patch))
    zero = mx.array(0, dtype=dtype)
    weight = _weighted_tile_adder()
    normalize = _slab_normalizer(dtype)
    all_finite = mx.array(True)

    def queue() -> Iterator[tuple[slice, array]]:
        nonlocal all_finite
        for start in range(0, data.shape[1], batch):
            destination = slice(start, start + batch)
            group = data[:, destination]
            extent = (group.shape[1], *patch)
            _validate_request(group, extent, num_classes, ())
            padded, crop = _pad_minimum(group, extent)
            tile = mx.array(np.transpose(cast(HostArray, padded), (1, 2, 3, 0)))
            score = mirrored_prediction(model, tile, (), mx, num_classes=num_classes)
            weights = gaussian[crop[1:]][..., None]
            normalized = normalize(weight(zero, score[crop], weights), weights)
            slab = mx.contiguous(mx.transpose(normalized, (3, 0, 1, 2)))
            all_finite = all_finite & mx.all(mx.isfinite(slab))
            mx.async_eval(slab, all_finite)
            yield destination, slab

    pending = queue()
    destination, previous = next(pending)
    for current in pending:
        output[:, destination] = np.asarray(previous, dtype=output.dtype)
        destination, previous = current
    output[:, destination] = np.asarray(previous, dtype=output.dtype)
    if not bool(all_finite.item()):
        raise ContractError("sliding-window inference produced non-finite logits")


def predict_device_logits(
    model: PredictionModel,
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_classes: int,
    mirroring_axes: Sequence[int] = (),
    step_fraction: float = 0.5,
    accumulation: str = "float32",
    add_to: array | None = None,
) -> array:
    """Write cropped channels-last ``(*spatial,C)`` normalized logits on Metal.

    A new volume stores the first fold in the requested accumulation dtype.
    ``add_to`` reuses that volume for subsequent folds. Each cropped fold is
    rounded before addition. When adding, non-finite logits in the cropped
    fold raise ``ContractError``. The first fold's caller checks finiteness.
    """
    patch, axes = _validate_request(data_channels_first, patch_size, num_classes, mirroring_axes)
    mx, _ = import_mlx()
    dtype = mx.float16 if accumulation == "nnunet-fp16" else mx.float32
    volume = (
        add_to if add_to is not None
        else mx.zeros((*data_channels_first.shape[1:], num_classes), dtype=dtype)
    )
    finite = None if add_to is None else mx.array(True)

    def store(destination: slice, slab: array) -> None:
        """Write a completed slab directly into the cropped output grid."""
        nonlocal finite
        # Evaluate before replacing the slice, releasing views of the total so
        # the update can reuse its storage instead of copying a complete volume.
        if finite is not None:
            finite = finite & mx.all(mx.isfinite(slab))
            slab = volume[destination] + slab
            mx.eval(slab, finite)
        else:
            mx.eval(slab)
        volume[destination] = slab
        del slab
        mx.eval(volume)

    _visit_device_slabs(
        model, data_channels_first, patch=patch, axes=axes, num_classes=num_classes,
        step_fraction=step_fraction, accumulation=accumulation, dtype=volume.dtype, consume=store,
    )
    if finite is not None and not bool(finite.item()):
        raise ContractError("sliding-window inference produced non-finite logits")
    return volume


def visit_fold_slabs(
    models: Sequence[PredictionModel], data: InputArray, *, patch_size: Sequence[int],
    num_classes: int, mirroring_axes: Sequence[int], step_fraction: float, accumulation: str,
    consume: Callable[[int, slice, array], None],
) -> None:
    """Emit cropped scores in fold order without allocating a complete logit volume."""
    patch, axes = _validate_request(data, patch_size, num_classes, mirroring_axes)
    mx, _ = import_mlx()
    dtype = mx.float16 if accumulation == "nnunet-fp16" else mx.float32
    for index, model in enumerate(models):
        _visit_device_slabs(
            model, data, patch=patch, axes=axes, num_classes=num_classes,
            step_fraction=step_fraction, accumulation=accumulation, dtype=dtype,
            consume=partial(consume, index),
        )


def _visit_device_slabs(
    model: PredictionModel, data: InputArray, *, patch: tuple[int, ...],
    axes: tuple[int, ...], num_classes: int, step_fraction: float, accumulation: str,
    dtype: Dtype, consume: Callable[[slice, array], None],
) -> None:
    """Visit normalized channels-last slabs of a validated input in ascending crop order."""
    padded, crop = _pad_minimum(data, patch)
    normalize = _slab_normalizer(dtype)

    def finalize(start: int, stop: int, logits: array, normalizer: array) -> None:
        placement = _cropped_slab(crop, start, stop)
        if placement is not None:
            source, destination = placement
            consume(destination, normalize(logits[source], normalizer[source]))

    _accumulate_logits(
        model, padded, patch=patch, axes=axes, num_classes=num_classes,
        step_fraction=step_fraction, accumulation=accumulation, finalize=finalize,
        finish_update_first=not axes and accumulation == "nnunet-fp16",
    )


def _cropped_slab(
    crop: tuple[slice, ...], start: int, stop: int,
) -> tuple[tuple[slice, ...], slice] | None:
    """Map the slab's overlap with the crop to its source and destination slices."""
    first = crop[0]
    lower, upper = max(start, first.start), min(stop, first.stop)
    if lower >= upper:
        return None
    return (slice(lower - start, upper - start), *crop[1:]), slice(
        lower - first.start, upper - first.start,
    )


def predict_restored_labels(
    model: PredictionModel,
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_classes: int,
    target_shape: tuple[int, int, int],
    mirroring_axes: Sequence[int] = (),
    step_fraction: float = 0.5,
    accumulation: str = "float32",
    background_override: float | None = None,
) -> npt.NDArray[np.uint16]:
    """Stream order-1 restored uint16 labels for a single 3-D fold without full device logits."""
    from nnunet_mlx.kernels.metal_restore import StreamingDeviceRestorer

    if data_channels_first.ndim != 4 or len(patch_size) != 3:
        raise ContractError("streaming label restoration requires three-dimensional class data")
    patch, axes = _validate_request(data_channels_first, patch_size, num_classes, mirroring_axes)
    padded, crop = _pad_minimum(data_channels_first, patch)
    mx, _ = import_mlx()
    upstream_fp16 = accumulation == "nnunet-fp16"
    dtype = mx.float16 if upstream_fp16 else mx.float32
    normalize = _slab_normalizer(dtype)
    restorer = StreamingDeviceRestorer(
        cast("tuple[int, int, int]", tuple(int(v) for v in data_channels_first.shape[1:])),
        target_shape,
        num_classes,
        round_to_half=upstream_fp16,
        background_override=background_override,
    )

    def finalize(start: int, stop: int, logits: array, normalizer: array) -> None:
        placement = _cropped_slab(crop, start, stop)
        if placement is None:
            return
        source, destination = placement
        slab = normalize(logits[source], normalizer[source])
        restorer.push_slab(destination.start, destination.stop, slab)
        del slab

    _accumulate_logits(
        model, padded, patch=patch, axes=axes, num_classes=num_classes,
        step_fraction=step_fraction, accumulation=accumulation, finalize=finalize,
        finish_update_first=not axes and upstream_fp16,
    )
    return restorer.finish()


def predict_labels(
    model: PredictionModel,
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_classes: int,
    mirroring_axes: Sequence[int] = (),
    step_fraction: float = 0.5,
    accumulation: str = "float32",
) -> npt.NDArray[np.uint16]:
    """Reduce 3-D class logits on Metal, transferring only cropped spatial labels.

    Tile order, Gaussian accumulation and final half rounding match
    ``predict_host_logits``. Equal normalized values choose the earliest channel.
    This path does not resample logits or average multiple folds.
    """
    from nnunet_mlx.kernels.metal_normalized_labels import INVALID_LABEL

    if data_channels_first.ndim != 4 or len(patch_size) != 3:
        raise ContractError("label-only inference requires three-dimensional class data")
    patch, axes = _validate_request(data_channels_first, patch_size, num_classes, mirroring_axes)
    padded, crop = _pad_minimum(data_channels_first, patch)
    mx, _ = import_mlx()
    any_invalid = mx.array(False)
    output = np.empty(data_channels_first.shape[1:], dtype=np.uint16)

    def store_labels(destination: slice, labels: array) -> None:
        """Store a completed label slab on the host."""
        output[destination] = np.asarray(labels)

    with ThreadPoolExecutor(max_workers=1) as copier:
        pending: list[Future[None]] = []

        def collect(destination: slice, labels: array) -> None:
            """Evaluate one cropped label slab and copy it to the host."""
            nonlocal any_invalid
            any_invalid = any_invalid | mx.any(labels == INVALID_LABEL)
            mx.eval(labels, any_invalid)
            while pending:
                pending.pop().result()
            pending.append(copier.submit(store_labels, destination, labels))

        try:
            _reduce_label_slabs(
                model, padded, crop, patch=patch, axes=axes, num_classes=num_classes,
                step_fraction=step_fraction,
                accumulation=accumulation, consume=collect,
            )
        finally:
            while pending:
                pending.pop().result()
    if bool(any_invalid.item()):
        raise ContractError("sliding-window inference produced non-finite logits")
    return output


def visit_validation_label_slabs(
    model: PredictionModel,
    data_channels_first: InputArray,
    *,
    patch_size: Sequence[int],
    num_classes: int,
    consume: Callable[[int, npt.NDArray[np.uint16]], None],
) -> None:
    """Score native 3-D validation slabs without building a full prediction.

    The consumer runs synchronously after clipping minimum padding and checking
    the labels for non-finite logits. Its offset is relative to the input grid.
    No mirroring or half-precision accumulation is used. A consumer must not
    publish intermediate results: the case can still fail after a valid slab.
    """
    from nnunet_mlx.kernels.metal_normalized_labels import INVALID_LABEL

    if data_channels_first.ndim != 4 or len(patch_size) != 3:
        raise ContractError("label-only inference requires three-dimensional class data")
    patch, axes = _validate_request(data_channels_first, patch_size, num_classes, ())
    padded, crop = _pad_minimum(data_channels_first, patch)
    invalid = False

    def visit(destination: slice, labels: array) -> None:
        """Transfer one cropped slab and then release its device storage."""
        nonlocal invalid
        host = np.asarray(labels, dtype=np.uint16)
        invalid |= int(host.max(initial=0)) == INVALID_LABEL
        if not invalid:
            consume(destination.start, host)

    _reduce_label_slabs(
        model, padded, crop, patch=patch, axes=axes, num_classes=num_classes,
        step_fraction=0.5, accumulation="float32", consume=visit,
        gather_validation_weights=True,
    )
    # Match full-volume inference: model/geometry errors take precedence.
    if invalid:
        raise ContractError("sliding-window inference produced non-finite logits")


def _reduce_label_slabs(
    model: PredictionModel,
    padded: InputArray,
    crop: tuple[slice, ...],
    *,
    patch: tuple[int, ...],
    axes: tuple[int, ...],
    num_classes: int,
    step_fraction: float,
    accumulation: str,
    consume: Callable[[slice, array], None],
    gather_validation_weights: bool = False,
) -> None:
    """Pass each cropped label slab and its input-grid slice to the consumer."""
    from nnunet_mlx.kernels.metal_normalized_labels import normalized_labels

    def finalize(start: int, stop: int, logits: array, normalizer: array) -> None:
        """Run reduction in the same order as tile accumulation."""
        placement = _cropped_slab(crop, start, stop)
        if placement is None:
            return
        source, destination = placement
        labels = normalized_labels(
            logits, normalizer, round_to_float16=accumulation == "nnunet-fp16",
        )
        consume(destination, labels[source])

    _accumulate_logits(
        model, padded, patch=patch, axes=axes, num_classes=num_classes,
        step_fraction=step_fraction, accumulation=accumulation, finalize=finalize,
        finish_update_first=not axes and accumulation == "nnunet-fp16",
        gather_validation_weights=gather_validation_weights,
    )


@lru_cache(maxsize=2)
def _slab_normalizer(dtype: Dtype) -> Callable[[array, array], array]:
    """Compile float32 division and the final cast without a full float32 slab."""
    mx, _ = import_mlx()

    def normalize(logits: array, weights: array) -> array:
        denom = weights.astype(mx.float32)
        valid = mx.isfinite(denom) & (denom > 0)
        normalized = (logits.astype(mx.float32) / denom).astype(dtype)
        return mx.where(valid, normalized, mx.array(float("nan"), dtype=dtype))

    return mx.compile(normalize, shapeless=True)


@lru_cache(maxsize=1)
def _weighted_tile_adder() -> Callable[[array, array, array], array]:
    mx, _ = import_mlx()
    return mx.compile(_add_weighted_tile, shapeless=True)


def _add_weighted_tile(window: array, scores: array, weights: array) -> array:
    """Weight and add in float32 before rounding to the accumulator dtype."""
    weighted = scores * weights.astype(scores.dtype)
    return (window.astype(scores.dtype) + weighted).astype(window.dtype)


def _weighted_projection(
    model: object, classes: int,
) -> Callable[[array, array, array, tuple[int, int, int]], array] | None:
    """Select the measured TotalSegmentator CT head on an unmirrored FP16 window."""
    if classes != 118:
        return None
    from nnunet_mlx.kernels.metal_fused_ordered_conv import weighted_ordered_head
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.prediction.arithmetic import PaddedOrderedConv3d

    if type(model) is not PlainConvUNet or model.training:
        return None
    head = model.segmentation_head()
    if (
        type(head) is not PaddedOrderedConv3d or head.training
        or head.weight.shape != (classes, 1, 1, 1, 32)
    ):
        return None
    mx, _ = import_mlx()

    def project(
        tile: array, window: array, weights: array, origin: tuple[int, int, int],
    ) -> array:
        """Release decoder temporaries before allocating the weighted output tile."""
        features = model.decoder_features(tile, materialize=True)
        mx.eval(features)
        return weighted_ordered_head(features, head.weight, head.bias, window, weights, origin)

    return project


def _can_share_forward(model: object) -> bool:
    """A built-in network in evaluation mode gives the same logits for identical inputs."""
    from nnunet_mlx.model.network import PlainConvUNet, ResidualEncoderUNet

    if type(model) is PlainConvUNet or type(model) is ResidualEncoderUNet:
        return not model.training
    return False


def _spatially_constant(tile: HostArray) -> bool:
    """Check whether every voxel in each float32 channel has the same bits."""
    bits = tile.view(np.uint32)
    spatial = bits.shape[1:]
    first = bits[(slice(None), *(slice(1) for _ in spatial))]
    # Reject ordinary CT tiles cheaply. An isolated differing voxel anywhere
    # in a sampled-uniform tile still requires separate mirrored forwards.
    sample = bits[(slice(None), *(slice(None, None, max(1, n // 4)) for n in spatial))]
    return bool(np.all(sample == first) and np.all(bits == first))


def _can_batch_tiles(
    model: object, patch: tuple[int, ...], classes: int, mx: MlxRuntime,
) -> bool:
    """Restrict batching to the native FP32 plans checked against individual forwards."""
    if classes != 3 or patch not in ((64, 96, 96), (80, 96, 96), (96, 96, 96)):
        return False
    from medmlx_core.nax_conv import nax_available

    from nnunet_mlx.model.network import PlainConvUNet

    if (
        type(model) is not PlainConvUNet or model.training
        or model.inference_precision != "fast-fp32"
    ):
        return False
    spec = model.spec
    return (
        spec.input_channels == 1 and spec.num_classes == classes
        and spec.features == (16, 32, 64, 128, 192)
        and spec.kernel_sizes == ((1, 3, 3),) + ((3, 3, 3),) * 4
        and spec.strides == ((1, 1, 1), (2 if patch[0] == 64 else 1, 2, 2)) + ((2, 2, 2),) * 3
        and spec.encoder_convs == (2,) * 5 and spec.decoder_convs == (2,) * 4
        and nax_available(mx)
    )


def _batched_predictions(
    model: PredictionModel, read_tile: Callable[[tuple[slice, ...]], array],
    tiles: Iterator[tuple[slice, ...]],
    classes: int, mx: MlxRuntime,
) -> Iterator[array]:
    """Group only network calls. The ring consumes each score in the original tile order."""
    for group in batched(tiles, 4, strict=False):
        if len(group) < 4:
            # Avoid compiling more convolution shapes for an incomplete final batch.
            for slices in group:
                tile = read_tile(slices)[None]
                prediction = mirrored_prediction(model, tile, (), mx, num_classes=classes)
                mx.async_eval(prediction)
                yield prediction
            return
        inputs = mx.stack([read_tile(slices) for slices in group])
        output = model(inputs)
        _validate_prediction(output, (*inputs.shape[:-1], classes), mx)
        scores = cast("array", output)
        mx.async_eval(scores)
        for index in range(len(group)):
            yield scores[index:index + 1]
        del inputs, output, scores


def _accumulate_logits(
    model: PredictionModel,
    padded: InputArray,
    *,
    patch: tuple[int, ...],
    axes: tuple[int, ...],
    num_classes: int,
    step_fraction: float,
    accumulation: str,
    finalize: Callable[[int, int, array, array], None],
    finish_update_first: bool = False,
    gather_validation_weights: bool = False,
) -> None:
    """Accumulate Gaussian-weighted tiles, finalizing first-axis slabs as they complete.

    Tiles run in ``itertools.product`` order, first spatial axis outermost. After
    the last tile starting at first-axis offset ``s_i``, no later tile touches
    planes before ``s_(i+1)``, so ``finalize(start, stop, logits, normalizer)``
    receives those padded planes in ascending, bounded contiguous chunks as
    channels-last ``(stop-start,*rest,C)`` and ``(stop-start,*rest,1)`` views.
    Score storage therefore spans one patch along that axis instead of the whole
    volume, while every voxel receives the same additions in the same order as a
    full-volume accumulator.

    ``finalize`` must evaluate whatever it derives and keep no reference to
    the views: the window is replaced when it returns.
    """
    if accumulation not in {"float32", "nnunet-fp16"}:
        raise ContractError(f"unsupported sliding-window accumulation {accumulation!r}")
    spatial = padded.shape[1:]
    steps = compute_steps(spatial, patch, step_fraction=step_fraction)
    mx, _ = import_mlx()
    upstream_fp16 = accumulation == "nnunet-fp16"
    dtype = mx.float16 if upstream_fp16 else mx.float32
    depth = patch[0]
    plane_bytes = prod(spatial[1:]) * num_classes * (2 if upstream_fp16 else 4)
    finalize_chunk = max(1, _FINALIZE_SLAB_BUDGET_BYTES // plane_bytes)
    weights = nnunet_fp16_gaussian(patch) if upstream_fp16 else gaussian_importance(patch)
    gaussian = mx.array(weights)[..., None]
    add_weighted_tile = _weighted_tile_adder()
    permutation = (*range(1, padded.ndim), 0)
    volume = None if isinstance(padded, (CascadeInput, np.ndarray)) else mx.transpose(
        padded, permutation,
    )

    def read_tile(slices: tuple[slice, ...]) -> array:
        """Transfer only the requested host tile, including when batching predictions."""
        if isinstance(padded, CascadeInput):
            return mx.array(padded.tile(slices))
        if isinstance(padded, np.ndarray):
            return mx.array(
                np.ascontiguousarray(np.transpose(padded[(slice(None), *slices)], permutation))
            )
        if volume is None:
            raise ContractError("device sliding-window buffer was not initialized")
        return volume[slices]

    tiles: Iterator[tuple[slice, ...]] = (
        tuple(slice(start, start + size) for start, size in zip(offsets, patch, strict=True))
        for offsets in product(*steps)
    )
    # Inspect host tiles without synchronizing or copying a device input.
    # Keep at most one small FP32 prediction per fold. Repeated constant
    # tiles still receive separate Gaussian weights at their own positions.
    cache_constant = (
        len(patch) == 3 and prod(patch) * num_classes * 4 <= _CONSTANT_TILE_BUDGET_BYTES
    )
    cached: tuple[bytes, array] | None = None
    host_tiles = (
        padded if (axes or cache_constant) and isinstance(padded, np.ndarray)
        and _can_share_forward(model)
        else None
    )

    # The fused projection reads the current ring, so the previous tile must
    # have finished updating it before the next forward starts.
    project = (
        _weighted_projection(model, num_classes)
        if finish_update_first and upstream_fp16 and not axes and len(patch) == 3
        and spatial != patch else None
    )

    batches = None
    # FP32 window updates already overlap forwards. Only the 64-plane plan
    # gained enough throughput there to justify a larger working set.
    if (
        not axes and (upstream_fp16 or patch[0] == 64)
        and _can_batch_tiles(model, patch, num_classes, mx)
    ):
        # The forward iterator reads at most one batch ahead of the ring.
        tiles, inputs = tee(tiles)
        batches = _batched_predictions(model, read_tile, inputs, num_classes, mx)

    def forward(slices: tuple[slice, ...]) -> array:
        """Submit one input tile and its mirrored views."""
        nonlocal cached
        if batches is not None:
            return next(batches)
        tile = read_tile(slices)[None]
        if project is not None:
            return project(tile, logits, gaussian, (ring, slices[1].start, slices[2].start))
        constant = host_tiles is not None and _spatially_constant(host_tiles[:, *slices])
        key = None
        if constant and cache_constant and host_tiles is not None:
            key = host_tiles[:, *(axis.start for axis in slices)].tobytes()
            if cached is not None and key == cached[0]:
                return cached[1]
        prediction = mirrored_prediction(
            model, tile, axes, mx, num_classes=num_classes, constant_input=constant,
        )
        mx.async_eval(prediction)
        if key is not None:
            cached = key, prediction
        return prediction

    if spatial == patch:
        # Even a single tile must keep the multiply, accumulator rounding and
        # final division. Its Gaussian already is the complete denominator.
        scores = forward(next(tiles)).squeeze(0)
        zero = mx.array(0, dtype=dtype)
        for first in range(0, depth, finalize_chunk):
            stop = min(depth, first + finalize_chunk)
            weight = gaussian[first:stop]
            finalize(first, stop, add_weighted_tile(zero, scores[first:stop], weight), weight)
        return

    if (
        not upstream_fp16 and not axes and not gather_validation_weights
        and len(patch) == 3 and len(steps[2]) == 2 and len(steps[1]) <= 2
        and num_classes >= 32 and max(spatial) < (1 << 31)
        and spatial[2] * num_classes < (1 << 32)
    ):
        from nnunet_mlx.kernels.metal_paired_tiles import accumulate_paired_tiles

        accumulate_paired_tiles(
            steps, spatial, patch, num_classes, gaussian, finalize_chunk, forward, finalize,
        )
        return

    window_shape = (depth, *spatial[1:])
    logits = mx.zeros((*window_shape, num_classes), dtype=dtype)
    origin = ring = 0
    gather = None
    if (
        gather_validation_weights and len(patch) == 3 and not axes and not upstream_fp16
        and max(spatial) < (1 << 31) and prod(window_shape) < (1 << 31)
    ):
        from nnunet_mlx.kernels.metal_gaussian_slab import gaussian_slab_weights

        gather = gaussian_slab_weights(steps, spatial, patch, gaussian)
    normalizer = mx.zeros((*window_shape, 1), dtype=dtype) if gather is None else None
    # Graph construction for the next tile overlaps this tile's accumulation.
    # Unmirrored FP16 streaming instead finishes this tile first, so its
    # scores do not overlap the next forward's peak.
    slices = next(tiles)
    queued = [forward(slices)]
    while True:
        upcoming = next(tiles, None)
        prediction = queued.pop()
        if slices[0].start != origin or slices[0].stop != origin + depth:
            raise ContractError("tile depth slice must align with the active ring window")
        parts = _ring_slices(slices[1:], ring, depth)
        pending_updates: list[tuple[tuple[slice, ...], array]] = []
        # MLX copies the whole tile for an integer index; squeeze returns a view.
        scores = prediction.squeeze(0)
        if upstream_fp16:
            for window_slice, tile_slice in parts:
                updated = scores[tile_slice] if project is not None else add_weighted_tile(
                    logits[window_slice], scores[tile_slice], gaussian[tile_slice],
                )
                pending_updates.append((window_slice, updated))
            mx.async_eval(*(item for _, item in pending_updates))
        else:
            for window_slice, tile_slice in parts:
                logits = cast(IndexedUpdates, logits.at)[window_slice].add(
                    scores[tile_slice] * gaussian[tile_slice]
                )
        # The update retains the operands it needs. Extra Python references
        # can keep tile buffers alive during the next forward.
        del prediction, scores
        if upcoming is not None and not finish_update_first:
            queued.append(forward(upcoming))
        if pending_updates:
            # Finishing the tile first drops its view of the window, letting the
            # slice update reuse the buffer instead of copying the whole window.
            mx.eval(*(item for _, item in pending_updates))
            for window_slice, updated in pending_updates:
                logits[window_slice] = updated
                # A name outliving the loop would keep the last part through the next forward.
                del updated
            del pending_updates
        following = spatial[0] if upcoming is None else upcoming[0].start
        # When continuing in the same depth band, the ring updates in place so
        # it can overlap with the next tile's stem once pending_updates freed scores.
        submit = mx.eval if (finish_update_first and following > origin) else mx.async_eval
        if normalizer is None:
            submit(logits)
        else:
            for window_slice, tile_slice in parts:
                normalizer = cast(IndexedUpdates, normalizer.at)[window_slice].add(
                    gaussian[tile_slice]
                )
            submit(logits, normalizer)
        if following > origin:
            completed = following - origin
            spans, zero_slices = _ring_completed_spans(ring, completed, depth)
            logical = origin
            for span_start, span_stop in spans:
                for phys_start in range(span_start, span_stop, finalize_chunk):
                    phys_stop = min(phys_start + finalize_chunk, span_stop)
                    count = phys_stop - phys_start
                    chunk = slice(phys_start, phys_stop)
                    chunk_logits = logits[chunk]
                    if normalizer is not None:
                        chunk_weights = normalizer[chunk]
                        finalize(logical, logical + count, chunk_logits, chunk_weights)
                        del chunk_weights
                    elif gather is not None:
                        finalize(
                            logical, logical + count, chunk_logits,
                            gather(logical, logical + count),
                        )
                    else:
                        raise ContractError("sliding-window weight gather was not initialized")
                    del chunk_logits
                    logical += count
            if upcoming is None:
                break
            # Reuse the ring buffer in place: zero only the finalized planes so the
            # carried overlap stays in position without allocating or copying a window.
            for window_slice in zero_slices:
                logits[window_slice] = 0
                if normalizer is not None:
                    normalizer[window_slice] = 0
            if normalizer is None:
                mx.eval(logits)
            else:
                mx.eval(logits, normalizer)
            ring = 0 if completed >= depth else (ring + completed) % depth
            origin = following
        if upcoming is None:
            break
        slices = upcoming
        if finish_update_first:
            queued.append(forward(upcoming))


def _ring_slices(
    spatial_tail: tuple[slice, ...], ring: int, depth: int,
) -> tuple[tuple[tuple[slice, ...], slice], ...]:
    """Map logical ``[0, depth)`` tile planes onto one or two contiguous ring slices."""
    if ring == 0:
        return (((slice(0, depth), *spatial_tail), slice(None)),)
    first = depth - ring
    return (
        ((slice(ring, depth), *spatial_tail), slice(0, first)),
        ((slice(0, ring), *spatial_tail), slice(first, depth)),
    )


def _ring_completed_spans(
    ring: int, completed: int, depth: int,
) -> tuple[tuple[tuple[int, int], ...], tuple[slice, ...]]:
    """Return contiguous ``(start, stop)`` ring spans for completed planes and slices to clear."""
    if ring + completed <= depth:
        span = (ring, ring + completed)
        clear = (slice(None),) if completed >= depth else (slice(*span),)
        return (span,), clear
    first = depth - ring
    second = completed - first
    spans = ((ring, depth), (0, second))
    clear = (slice(None),) if completed >= depth else (slice(ring, depth), slice(0, second))
    return spans, clear


def _validate_request(
    data: InputArray,
    patch_size: Sequence[int],
    num_classes: int,
    mirroring_axes: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate float32 data, patch dimensions, classes and mirroring axes."""
    if isinstance(data, CascadeInput):
        data = data.images
    spatial_dims = data.ndim - 1
    if isinstance(data, np.ndarray):
        valid = data.dtype == np.dtype(np.float32) and bool(np.isfinite(data).all())
    else:
        mx, _ = import_mlx()
        valid = data.dtype == mx.float32 and bool(mx.all(mx.isfinite(data)).item())
    if not valid or spatial_dims not in (2, 3):
        raise ContractError(f"expected finite float32 (C,*spatial) 2-D/3-D input, got {data.shape}")
    patch = tuple(int(value) for value in patch_size)
    if len(patch) != spatial_dims or any(value < 1 for value in patch):
        raise ContractError(f"invalid patch size {patch}")
    if num_classes < 1:
        raise ContractError("sliding-window inference requires at least one output channel")
    axes = tuple(int(axis) for axis in mirroring_axes)
    if any(axis not in range(spatial_dims) for axis in axes) or len(set(axes)) != len(axes):
        raise ContractError(f"invalid mirroring axes {axes}")
    return patch, axes


def _batched_mirror_views(
    model: PredictionModel, tile: array, axes: tuple[int, ...], mx: MlxRuntime, classes: int,
) -> Iterator[array]:
    """Run four independent views at a time and restore their original coordinates."""
    views = (
        tuple(axis + 1 for axis in selected)
        for count in range(len(axes) + 1)
        for selected in combinations(axes, count)
    )
    for group in batched(views, 4, strict=True):
        inputs = mx.concatenate([mx.flip(tile, axis=view) if view else tile for view in group])
        output = model(inputs)
        _validate_prediction(output, (*inputs.shape[:-1], classes), mx)
        scores = cast("array", output)
        mx.async_eval(scores)
        for index, view in enumerate(group):
            score = scores[index:index + 1]
            yield mx.flip(score, axis=view) if view else score


def mirrored_prediction(
    model: PredictionModel,
    tile: array,
    axes: tuple[int, ...],
    mx: MlxRuntime,
    *,
    num_classes: int,
    constant_input: bool = False,
) -> array:
    """Average the tile and its mirrored predictions, flipped back, in upstream order.

    Mirrored inputs are made contiguous before the network; outputs stay on
    Metal. When retaining all views would exceed 256 MiB, the first forward and each
    running sum finish before starting the next decoder. Smaller heads
    retain queued execution. The three-class CT plans queue a single inverse
    mirror and FP32 add so earlier logits can be released between forwards.
    For a deterministic model on a spatially constant input, each view
    reuses the first forward. Its logits can be asymmetric near padding, so
    every output is still flipped back and added in the original order.
    """
    if (
        len(axes) >= 2 and not constant_input and tile.shape == (1, 64, 96, 96, 1)
        and _can_batch_tiles(model, tile.shape[1:-1], num_classes, mx)
    ):
        # Preserve left-to-right addition, including the boundary between batches.
        views = _batched_mirror_views(model, tile, axes, mx, num_classes)
        total = next(views)
        for view in views:
            total = total + view
        return total / (1 << len(axes))
    expected_shape = (*tile.shape[:-1], num_classes)
    raw_prediction = model(tile)
    _validate_prediction(raw_prediction, expected_shape, mx)
    prediction = cast("array", raw_prediction)
    if not axes:
        return prediction
    shared = prediction if constant_input else None
    fused = (
        num_classes == 3 and tile.shape in ((1, 128, 128, 128, 1), (1, 192, 192, 192, 1))
        and sorted(axes) == [0, 1, 2] and _can_share_forward(model)
    )
    count = 1
    evaluate_sum = prediction.nbytes * (1 << len(axes)) > _MIRROR_OUTPUT_BUDGET_BYTES
    submit = mx.eval if evaluate_sum else mx.async_eval
    submit(prediction)
    for axis_count in range(1, len(axes) + 1):
        for selected in combinations(axes, axis_count):
            mlx_axes = tuple(axis + 1 for axis in selected)
            if shared is None:
                mirrored = mx.contiguous(mx.flip(tile, axis=mlx_axes))
                raw_prediction = model(mirrored)
                _validate_prediction(raw_prediction, expected_shape, mx)
            else:
                raw_prediction = shared
            if fused:
                prediction = add_mirrored_view(prediction, cast("array", raw_prediction), selected)
                submit(prediction)
            else:
                current = mx.flip(cast("array", raw_prediction), axis=mlx_axes)
                mx.async_eval(current)
                prediction = prediction + current
                if evaluate_sum:
                    mx.eval(prediction)
                del current
            count += 1
            del raw_prediction
    return prediction if fused else prediction / count


def _validate_prediction(
    prediction: object, expected_shape: tuple[int, ...], mx: MlxRuntime
) -> None:
    """Check each output before broadcasting or host staging can hide a mismatch."""
    if not isinstance(prediction, cast("type[array]", mx.array)) or prediction.dtype != mx.float32:
        raise ContractError("model output must be a float32 MLX array")
    if prediction.shape != expected_shape:
        raise ContractError(
            f"model output shape {prediction.shape} does not match {expected_shape}"
        )


def _pad_minimum(
    data: InputArray,
    patch: tuple[int, ...],
) -> tuple[InputArray, tuple[slice, ...]]:
    # Zero-pad axes shorter than the patch, with the odd voxel after, as upstream's
    # ``pad_nd_image``; the returned slices crop the padding back off.
    """Zero-pad spatial axes on the input backend and return slices that undo it."""
    padding: list[tuple[int, int]] = [(0, 0)]
    crop: list[slice] = []
    for size, minimum in zip(data.shape[1:], patch, strict=True):
        total = max(0, minimum - size)
        before = total // 2
        padding.append((before, total - before))
        crop.append(slice(before, before + size))
    needs_padding = any(before or after for before, after in padding)
    if isinstance(data, CascadeInput):
        # Label zero pads every foreground channel with zeros.
        padded = CascadeInput(
            np.pad(data.images, padding), np.pad(data.labels, padding[1:]), data.foreground,
        ) if needs_padding else data
    elif isinstance(data, np.ndarray):
        padded = np.pad(data, padding) if needs_padding else np.ascontiguousarray(data)
    else:
        mx, _ = import_mlx()
        padded = mx.pad(data, padding) if needs_padding else mx.contiguous(data)
    return padded, tuple(crop)
