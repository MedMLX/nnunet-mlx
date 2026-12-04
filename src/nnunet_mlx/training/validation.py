"""Held-out case validation with the production sliding-window predictor."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from statistics import fmean
from typing import cast

import numpy as np
import numpy.typing as npt
from mlx import core as mx

from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_normalized_labels import INVALID_LABEL
from nnunet_mlx.model.network import Network
from nnunet_mlx.prediction.sliding_window import (
    predict_device_logits,
    predict_labels,
    visit_validation_label_slabs,
)
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.training.data import (
    Labels,
    PreparedDataset,
    cached_label_limit,
    validate_cached_labels,
)

_mx, _ = import_mlx()
_DICE_COUNT_BLOCK = 1 << 16
_DICE_HISTOGRAM_HEADS = 64
_DICE_HISTOGRAM_MIN_VOXELS = 1 << 20
_DICE_HISTOGRAM_SMALL_CASE_HEADS = 96
# First float32 logit whose rounded exp, add and divide give sigmoid > 0.5.
_REGION_LOGIT_THRESHOLD = float.fromhex("0x1.800002p-24")


@dataclass(frozen=True, slots=True)
class ValidationScore:
    """Foreground Dice pooled over the validation cases in preprocessed space."""

    dice: float | None
    per_output: tuple[float | None, ...]


def _exclusive_dice_counts(
    target: npt.NDArray[np.integer],
    prediction: npt.NDArray[np.uint16 | np.int32],
    *,
    classes: int,
    ignore_label: int | None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return foreground intersections and count sums on the same label grid.

    Prepared targets have consecutive, checked IDs; the optional ignore ID
    is one past the last class. The predictor emits the same class indices.
    Bound scratch space independently of volume size, including when the
    mapped target and decoded prediction have different memory layouts.
    """
    if target.shape != prediction.shape:
        raise ContractError("validation prediction and target grids have different shapes")
    counts = np.zeros((3, classes), dtype=np.int64)
    with np.nditer(
        (target, prediction),
        flags=("buffered", "external_loop"),
        op_flags=(("readonly",), ("readonly",)),
        order="C",
        buffersize=_DICE_COUNT_BLOCK,
    ) as blocks:
        for truth, predicted in blocks:
            truth_mask = truth != 0
            predicted_mask = predicted != 0
            if ignore_label is not None:
                valid = truth != ignore_label
                truth_mask &= valid
                predicted_mask &= valid
            for row, values, mask in zip(
                counts,
                (truth, predicted, truth),
                (truth_mask, predicted_mask, truth_mask & (truth == predicted)),
                strict=True,
            ):
                selected = values[mask].astype(np.intp, copy=False)
                row += np.bincount(selected, minlength=classes)
    return counts[2, 1:], counts[0, 1:] + counts[1, 1:]


def validate_cases(model: Network, data: PreparedDataset) -> ValidationScore:
    """Evaluate whole held-out cases without mirroring and exclude ignored voxels."""
    semantics = data.semantics
    maximum_label = cached_label_limit(semantics)
    patch = data.plans.configuration.patch_size
    regions = (
        semantics.regions
        if semantics.has_regions
        else tuple((label,) for label in semantics.all_labels[1:])
    )
    intersections = [0] * len(regions)
    totals = [0] * len(regions)

    def count(
        prediction: npt.NDArray[np.uint16 | np.bool_ | np.int32], target: Labels,
    ) -> None:
        """Add integer foreground counts from one full target or contiguous slab."""
        # A class-by-class scan dominates scoring once the class list is large.
        if not semantics.has_regions and (
            semantics.output_channels >= _DICE_HISTOGRAM_SMALL_CASE_HEADS
            or (
                len(patch) == 3 and semantics.output_channels >= _DICE_HISTOGRAM_HEADS
                and target.size >= _DICE_HISTOGRAM_MIN_VOXELS
            )
        ):
            matched, sums = _exclusive_dice_counts(
                target,
                cast(npt.NDArray[np.uint16 | np.int32], prediction),
                classes=semantics.output_channels,
                ignore_label=semantics.ignore_label,
            )
            for index, (match, total) in enumerate(zip(matched, sums, strict=True)):
                intersections[index] += int(match)
                totals[index] += int(total)
            return
        valid = (
            target != semantics.ignore_label if semantics.ignore_label is not None else True
        )
        for index, region in enumerate(regions):
            label, *other_labels = region
            truth = np.isin(target, region) if other_labels else target == label
            positive = (
                prediction[..., index] if semantics.has_regions else prediction == label
            )
            positive = positive & valid
            intersections[index] += int(np.count_nonzero(positive & truth))
            totals[index] += int(np.count_nonzero(positive)) + int(np.count_nonzero(truth))

    def count_slab(target: Labels, offset: int, prediction: npt.NDArray[np.uint16]) -> None:
        """Pool the completed planes of the current case before moving on."""
        count(prediction, target[offset : offset + prediction.shape[0]])

    model.eval()
    try:
        for identifier in data.split.val:
            image, labels = data.arrays(identifier)
            validate_cached_labels(labels, case=identifier, maximum=maximum_label)
            # Avoid a full uint16 allocation once the label map would exceed 128 MiB.
            if (
                not semantics.has_regions and semantics.output_channels == 3 and len(patch) == 3
                and labels.shape[0] > patch[0] and labels.size > (64 << 20)
            ):
                visit_validation_label_slabs(
                    model, np.moveaxis(image, -1, 0), patch_size=patch,
                    num_classes=semantics.output_channels, consume=partial(count_slab, labels),
                )
                continue
            items = ((image, labels),) if len(patch) == 3 else zip(image, labels, strict=True)
            for values, target in items:
                channels_first = np.moveaxis(values, -1, 0)
                prediction: npt.NDArray[np.uint16 | np.bool_ | np.int32]
                # The fused uint16 decoder reserves its highest value for invalid scores.
                if (
                    not semantics.has_regions
                    and len(patch) == 3
                    and semantics.output_channels <= INVALID_LABEL
                ):
                    prediction = predict_labels(
                        model,
                        channels_first,
                        patch_size=patch,
                        num_classes=semantics.output_channels,
                    )
                else:
                    logits = predict_device_logits(
                        model,
                        channels_first,
                        patch_size=patch,
                        num_classes=semantics.output_channels,
                    )
                    finite = mx.all(mx.isfinite(logits))
                    decoded = (
                        logits >= _REGION_LOGIT_THRESHOLD if semantics.has_regions
                        else mx.argmax(logits, axis=-1)
                    )
                    _mx.eval(decoded, finite)
                    if not bool(finite.item()):
                        raise ContractError("validation produced non-finite logits")
                    prediction = np.asarray(
                        decoded, dtype=np.bool_ if semantics.has_regions else np.int32
                    )
                count(prediction, target)
    finally:
        model.train()
    scores = tuple(
        2 * intersection / total if total else None
        for intersection, total in zip(intersections, totals, strict=True)
    )
    measured = [score for score in scores if score is not None]
    return ValidationScore(fmean(measured) if measured else None, scores)
