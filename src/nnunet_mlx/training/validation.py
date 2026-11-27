"""Held-out case validation with the production sliding-window predictor."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from statistics import fmean

import numpy as np
import numpy.typing as npt
from mlx import core as mx

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.network import Network
from nnunet_mlx.prediction.sliding_window import (
    predict_device_logits,
    predict_labels,
    visit_validation_label_slabs,
)
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.training.data import Labels, PreparedDataset

_mx, _ = import_mlx()


@dataclass(frozen=True, slots=True)
class ValidationScore:
    """Foreground Dice pooled over the validation cases in preprocessed space."""

    dice: float | None
    per_output: tuple[float | None, ...]


def validate_cases(model: Network, data: PreparedDataset) -> ValidationScore:
    """Evaluate whole held-out cases without mirroring and exclude ignored voxels."""
    semantics = data.semantics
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
        if not semantics.has_regions and semantics.output_channels >= 96:
            hits, sizes = _class_counts(
                prediction, target,
                classes=semantics.output_channels, ignore=semantics.ignore_label,
            )
            for index, (hit, size) in enumerate(zip(hits, sizes, strict=True)):
                intersections[index] += int(hit)
                totals[index] += int(size)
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
                if not semantics.has_regions and len(patch) == 3:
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
                    decoded = logits > 0 if semantics.has_regions else mx.argmax(logits, axis=-1)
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


def _class_counts(
    prediction: npt.NDArray[np.uint16 | np.int32 | np.bool_],
    target: Labels,
    *,
    classes: int,
    ignore: int | None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Count exact foreground intersections and pooled sizes for consecutive classes."""
    hits = np.zeros(classes, dtype=np.int64)
    sizes = np.zeros(classes, dtype=np.int64)
    # A volume-sized intp conversion would make the scoring scratch grow with the scan.
    block = 1 << 18
    for start in range(0, target.size, block):
        expected = target.flat[start : start + block]
        predicted = prediction.flat[start : start + block]
        # Older NumPy releases reject even in-range uint64 input to bincount.
        sizes += np.bincount(
            expected[(expected >= 0) & (expected < classes)].astype(np.intp, copy=False),
            minlength=classes,
        )
        if ignore is not None:
            sizes += np.bincount(predicted[expected != ignore], minlength=classes)
        else:
            sizes += np.bincount(predicted, minlength=classes)
        hits += np.bincount(predicted[expected == predicted], minlength=classes)
    return hits[1:], sizes[1:]
