"""Label-only Metal reduction must match the independent host-logit boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.oracle.network import real_image_input

from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.sliding_window import predict_labels, predict_logits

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
@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    padding=st.integers(1, 4),
    overlap=st.integers(0, 3),
    retained=st.booleans(),
)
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
@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    score=st.integers(0x3800, 0x4BFF),
    denominator=st.sampled_from((0.25, 0.75, 1.5, 2.0, 3.0, 7.0)),
    classes=st.sampled_from((2, 33, 65)),
)
@example(score=0x3F00, denominator=1.5, classes=33)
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
