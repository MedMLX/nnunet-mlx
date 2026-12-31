"""Separate-axis logits and labels match the pinned upstream restorer."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from nnunet_mlx.data.resampling import resample_probabilities_or_data
from nnunet_mlx.kernels.metal_restore import resample_class_logits_argmax_optimized
from nnunet_mlx.plans import ResamplingContract
from nnunet_mlx.prediction.restore import (
    resample_class_logits_argmax_parallel,
    separate_plane_argmax,
)

_size = st.integers(1, 13)


@pytest.mark.oracle
@pytest.mark.parametrize(
    ("order", "order_z", "half", "reverse"),
    [
        (0, 0, False, False),
        (1, 0, True, True),
        (3, 0, True, True),
        (3, 1, False, True),
        (1, 1, True, False),
    ],
)
@settings(max_examples=6, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    source_shape=st.tuples(_size, _size, _size),
    target_shape=st.tuples(_size, _size, _size),
)
@example(axis=0, source_shape=(8, 6, 10), target_shape=(5, 11, 13))
@example(axis=2, source_shape=(5, 6, 3), target_shape=(5, 6, 11))
def test_separate_axis_restoration_matches_pinned_nnunet(
    axis: int,
    source_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
    order: int,
    order_z: int,
    half: bool,
    reverse: bool,
) -> None:
    """Preserve FP16 rounding, strict first-class ties, shape and input ownership."""
    source = import_module("nnunetv2.preprocessing.resampling.default_resampling")
    spacing = tuple(5.0 if i == axis else 1.0 for i in range(3))
    dtype = np.float16 if half else np.float32
    logits = np.random.default_rng(31).normal(size=(5, *source_shape)).astype(dtype)
    logits[1] = logits[0]
    logits[2] = np.nextafter(logits[0], dtype(np.inf))
    if reverse:
        logits = logits[..., ::-1]
    original = logits.copy()
    args = (target_shape, spacing, spacing)
    expected = source.resample_data_or_seg_to_shape(
        logits, *args, is_seg=False, order=order, order_z=order_z, force_separate_z=True,
    )
    contract = ResamplingContract("resample_data_or_seg_to_shape", order, order_z, True)
    restored = resample_probabilities_or_data(logits, *args, contract)
    labels = (
        separate_plane_argmax(logits, target_shape, axis, order=order)
        if order_z == 0 and source_shape != target_shape
        else resample_class_logits_argmax_parallel(logits, *args, contract)
    )
    np.testing.assert_array_equal(restored, expected.astype(np.float32), strict=True)
    np.testing.assert_array_equal(labels, np.argmax(expected, axis=0).astype(np.uint16),
                                  strict=True)
    np.testing.assert_array_equal(logits, original, strict=True)
    assert restored.flags.c_contiguous and labels.flags.c_contiguous


@pytest.mark.oracle
@pytest.mark.parametrize(
    ("axis", "offset", "half"),
    [(0, -1, False), (0, 0, True), (1, -1, True), (1, 0, False), (2, -1, False), (2, 0, True)],
)
def test_automatic_separate_axis_restoration_preserves_labels_at_work_threshold(
    axis: int, offset: int, half: bool,
) -> None:
    """Preserve pinned label semantics on both sides of the plane-work cutoff."""
    source = import_module("nnunetv2.preprocessing.resampling.default_resampling")
    spacing = tuple(5.0 if index == axis else 1.0 for index in range(3))
    dtype = np.float16 if half else np.float32
    logits = np.moveaxis(
        np.random.default_rng(318).normal(size=(8, 2, 3, 5)).astype(dtype), 1, axis + 1,
    )
    logits[1] = logits[0]
    in_plane = (250, 1000 + offset)
    target = (*in_plane[:axis], 5, *in_plane[axis:])
    args = (target, spacing, spacing)
    expected = source.resample_data_or_seg_to_shape(
        logits, *args, is_seg=False, order=1, order_z=0, force_separate_z=True,
    )
    contract = ResamplingContract("resample_data_or_seg_to_shape", 1, 0, True)
    actual = resample_class_logits_argmax_optimized(logits, *args, contract)
    np.testing.assert_array_equal(actual, expected.argmax(0).astype(np.uint16), strict=True)
