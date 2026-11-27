"""Label-only Metal reduction must match the independent host-logit boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from nnunet_reference.oracle.network import real_image_input

from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.sliding_window import (
    predict_labels,
    predict_logits,
    visit_validation_label_slabs,
)

if TYPE_CHECKING:
    from mlx.core import array


@pytest.mark.parametrize(
    ("accumulation", "shape"), [("float32", (2, 3, 4)), ("nnunet-fp16", (5, 6, 7))],
)
def test_label_only_matches_normalized_host_logits(
    accumulation: str, shape: tuple[int, ...],
) -> None:
    """Match label-only inference with labels from normalized host logits."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()

    def model(values: array) -> array:
        """Return synthetic logits for label-only comparison."""
        return mx.concatenate((values, -values, mx.zeros(values.shape) + 1e-5), axis=-1)

    data = real_image_input(shape, 1)
    expected = predict_logits(
        model, data, patch_size=(4, 4, 4), num_classes=3,
        step_fraction=0.5, accumulation=accumulation,
    ).argmax(axis=0).astype(np.uint16)
    actual = predict_labels(
        model, data, patch_size=(4, 4, 4), num_classes=3,
        step_fraction=0.5, accumulation=accumulation,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.metal
def test_gaussian_validation_slabs_preserve_ordered_weights() -> None:
    """Every float32 addition follows tile order, even for repeated starts."""
    from itertools import product

    from nnunet_mlx.kernels.metal_gaussian_slab import gaussian_slab_weights
    from nnunet_mlx.prediction.sliding_window import compute_steps
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    shape, patch = (5, 7, 9), (3, 4, 5)
    steps = compute_steps(shape, patch, step_fraction=0.25)
    assert len(set(steps[0])) < len(steps[0])
    rng = np.random.default_rng(718)
    weights = rng.lognormal(0.0, 2.0, (*patch, 1)).astype(np.float32)
    expected = np.zeros((*shape, 1), dtype=np.float32)
    for origin in product(*steps):
        tile = tuple(
            slice(start, start + width) for start, width in zip(origin, patch, strict=True)
        )
        expected[tile] += weights
    gather = gaussian_slab_weights(steps, shape, patch, mx.array(weights))
    for first, stop in ((0, 1), (1, 3), (3, 5)):
        slab = gather(first, stop)
        assert slab.dtype == mx.float32
        actual = np.asarray(slab, dtype=np.float32)
        np.testing.assert_array_equal(actual.view(np.uint32), expected[first:stop].view(np.uint32))


@pytest.mark.metal
@pytest.mark.parametrize(("shape", "patch"), [((9, 3, 7), (4, 6, 6)), ((3, 7, 4), (6, 4, 7))])
def test_validation_label_slabs_match_cropped_labels(
    shape: tuple[int, int, int], patch: tuple[int, int, int],
) -> None:
    """Cover first-axis overlap, odd minimum padding, and invalid padded logits."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    values = (np.arange(np.prod(shape), dtype=np.float32).reshape((1, *shape)) % 8) + 1

    def model(tile: array) -> array:
        """Map coordinate-coded values to classes and put NaNs outside the real grid."""
        x = mx.where(tile == 0, float("nan"), tile)
        return mx.concatenate((4 - x, x - 4, mx.zeros_like(x)), axis=-1)

    expected = predict_labels(model, values, patch_size=patch, num_classes=3)
    actual = np.empty_like(expected)
    next_plane = 0

    def consume(offset: int, slab: npt.NDArray[np.uint16]) -> None:
        """Place labels on the caller's unpadded grid."""
        nonlocal next_plane
        assert offset == next_plane
        next_plane += slab.shape[0]
        actual[offset:next_plane] = slab

    visit_validation_label_slabs(model, values, patch_size=patch, num_classes=3, consume=consume)
    assert next_plane == shape[0]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.metal
@pytest.mark.parametrize("late_shape_failure", [False, True])
def test_validation_label_slabs_preserve_prediction_failures(late_shape_failure: bool) -> None:
    """Report an invalid crop only if all model forwards passed their output contract."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    forwards = 0

    def model(tile: array) -> array:
        """Disable the class head on the last tile only in the shape failure case."""
        nonlocal forwards
        forwards += 1
        if forwards == 3 and late_shape_failure:
            return tile
        first = mx.full(tile.shape, float("nan")) if forwards == 1 else tile
        return mx.concatenate((first, tile, tile), axis=-1)

    def unused(_offset: int, _slab: npt.NDArray[np.uint16]) -> None:
        """Discard any partial prediction."""

    label = "model output shape" if late_shape_failure else "non-finite logits"
    with pytest.raises(ContractError, match=label):
        visit_validation_label_slabs(
            model, np.ones((1, 8, 4, 4), dtype=np.float32),
            patch_size=(4, 4, 4), num_classes=3, consume=unused,
        )


@pytest.mark.host
@pytest.mark.parametrize("restriction", ["ensemble", "resample", "regions", "2d"])
def test_streamed_labels_decline_cases_requiring_score_restoration(
    tiny_model_plans: dict[str, object], restriction: str,
) -> None:
    """Keep fold averaging, region thresholds and spatial restoration ahead of labels."""
    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.plans import PlansContract
    from nnunet_mlx.prediction.export import predict_same_grid_segmentation
    from nnunet_mlx.prediction.inference import ArrayPredictor

    def model(values: array) -> array:
        raise AssertionError("ineligible streamed-label requests must not execute a fold")

    regions = restriction == "regions"
    semantics = parse_dataset_label_semantics({
        "labels": {"background": 0, "a": 1, "both": [1, 2] if regions else 2},
        **({"regions_class_order": [1, 2]} if regions else {}),
    })
    runner = ArrayPredictor(
        (model, model) if restriction == "ensemble" else (model,),
        patch_size=(4, 4) if restriction == "2d" else (4, 4, 4),
        num_outputs=semantics.output_channels, regions_class_order=semantics.regions_class_order,
    )
    crop_shape = [6, 4, 5] if restriction == "resample" else [3, 4, 5]
    result = predict_same_grid_segmentation(
        runner, np.ones((1, 3, 4, 5), dtype=np.float32),
        {
            "shape_after_cropping_and_before_resampling": crop_shape,
            "shape_before_cropping": crop_shape,
            "bbox_used_for_cropping": [[0, size] for size in crop_shape],
        },
        PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres"), semantics,
    )
    assert result is None
