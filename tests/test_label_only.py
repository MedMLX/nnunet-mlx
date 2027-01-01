"""Label-only Metal reduction must match the independent host-logit boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.oracle.network import real_image_input

from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.sliding_window import (
    predict_host_logits,
    predict_labels,
    visit_validation_label_slabs,
)

if TYPE_CHECKING:
    from mlx.core import array


@pytest.mark.metal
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
    expected = predict_host_logits(
        model, data, patch_size=(4, 4, 4), num_classes=3,
        step_fraction=0.5, accumulation=accumulation,
    ).argmax(axis=0).astype(np.uint16)
    actual = predict_labels(
        model, data, patch_size=(4, 4, 4), num_classes=3,
        step_fraction=0.5, accumulation=accumulation,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.metal
@pytest.mark.parametrize("retained", (False, True))
@pytest.mark.parametrize(("axis", "padding", "overlap"), [(0, 1, 0), (1, 2, 2), (2, 4, 3)])
def test_label_only_checks_nonfinite_scores_in_the_retained_crop(
    axis: int, padding: int, overlap: int, retained: bool,
) -> None:
    """Check a bad score inside the crop while ignoring scores removed with padding."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    patch = (6, 7, 8)
    shape: list[int] = list(patch)
    shape[axis] -= padding
    shape[(axis + 1) % 3] += overlap
    invalid = [0, 0, 0]
    invalid[axis] = padding // 2 if retained else patch[axis] - 1
    scores = np.zeros((1, *patch, 2), dtype=np.float32)
    scores[..., 1] = 1
    scores[(0, *invalid, 1)] = np.nan
    tile_logits = mx.array(scores)

    def model(_input: array) -> array:
        return tile_logits

    data = np.ones((1, *shape), dtype=np.float32)
    if retained:
        with pytest.raises(ContractError, match="inference produced non-finite logits"):
            predict_labels(model, data, patch_size=patch, num_classes=2, accumulation="nnunet-fp16")
    else:
        labels = predict_labels(
            model, data, patch_size=patch, num_classes=2, accumulation="nnunet-fp16",
        )
        np.testing.assert_array_equal(labels, np.ones(shape, dtype=np.uint16), strict=True)


@pytest.mark.metal
@pytest.mark.parametrize("denominator", (0.75, 1.5, 3.0))
@pytest.mark.parametrize("classes", (2, 33, 65))
@settings(max_examples=2, deadline=None, derandomize=True)
@given(score=st.integers(0x3800, 0x4BFF))
@example(score=0x3F00)
def test_normalized_label_preserves_half_ties(score: int, denominator: float, classes: int) -> None:
    """Select the earliest maximum after division and the optional half cast."""
    from nnunet_mlx.kernels.metal_normalized_labels import normalized_labels
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    values = np.full((1, 1, 1, classes), -1, dtype=np.float16)
    values[..., -2:] = np.array([score, score + 1], dtype=np.uint16).view(np.float16)
    weights = np.full((1, 1, 1, 1), denominator, dtype=np.float16)
    quotients = values.astype(np.float32) / weights.astype(np.float32)
    for round_to_float16 in (False, True):
        expected = quotients.astype(np.float16) if round_to_float16 else quotients
        labels = normalized_labels(
            mx.array(values), mx.array(weights), round_to_float16=round_to_float16,
        )
        assert labels.item() == int(expected.argmax())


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
    with pytest.raises(ContractError, match="depth bounds"):
        gather(3, 3)
    with pytest.raises(ContractError, match="depth bounds"):
        gather(0, 6)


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


@pytest.mark.metal
def test_normalized_labels_works_across_dynamic_shapes_and_marks_zero_weight_invalid() -> None:
    """Pass dynamic extents via uint32 buffers and mark zero-weight voxels invalid."""
    from math import prod

    from nnunet_mlx.kernels.metal_normalized_labels import INVALID_LABEL, normalized_labels
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    for shape in ((2, 3, 4), (3, 5, 7)):
        logits = mx.array(np.arange(prod(shape) * 4, dtype=np.float32).reshape(*shape, 4))
        weights_host = np.ones((*shape, 1), dtype=np.float32)
        weights_host[0, 0, 0, 0] = 0.0
        actual = np.asarray(normalized_labels(logits, mx.array(weights_host)), dtype=np.uint16)
        assert actual.shape == shape
        assert actual[0, 0, 0] == INVALID_LABEL
        assert np.all(actual.reshape(-1)[1:] == 3)


@pytest.mark.metal
@pytest.mark.parametrize("bad_weight", [0.0, -1.0, float("inf"), float("nan")])
def test_slab_normalizer_rejects_nonpositive_or_nonfinite_weights(
    bad_weight: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-positive or non-finite normalizer weights must emit NaN and fail inference."""
    from nnunet_mlx.prediction import sliding_window
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    weights = np.ones((4, 4, 4), dtype=np.float32)
    weights[1, 1, 1] = bad_weight
    def bad_gaussian(_patch: tuple[int, ...]) -> npt.NDArray[np.float32]:
        return weights

    monkeypatch.setattr(sliding_window, "gaussian_importance", bad_gaussian)

    def model(tile: array) -> array:
        return mx.ones((*tile.shape[:-1], 2), dtype=mx.float32)

    data = np.ones((1, 4, 4, 4), dtype=np.float32)
    with pytest.raises(ContractError, match="non-finite logits"):
        predict_host_logits(model, data, patch_size=(4, 4, 4), num_classes=2)
