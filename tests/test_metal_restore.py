"""Tests that fused Metal restoration matches the materialized reference."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nnunet_mlx.data.resampling import resample_probabilities_or_data
from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels import metal_restore
from nnunet_mlx.kernels.metal_restore import (
    FusedRestoreRangeError,
    StreamingDeviceRestorer,
    device_class_restore_supported,
    resample_class_logits_argmax_optimized,
    resample_device_logits_argmax,
    restore_mapped_logits,
)
from nnunet_mlx.plans import ResamplingContract

CONTRACT = ResamplingContract("resample_data_or_seg_to_shape", 1, 0, False)
SPACING = (1.0, 1.0, 1.0)


@pytest.mark.host
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("slack", [1, 2])
def test_resize_checks_coordinate_count_independently_of_volume(axis: int, slack: int) -> None:
    """Admit a representable identity grid and check table length for the same resize target."""
    limit = np.iinfo(np.int32).max
    target = tuple(limit - slack if index == axis else 1 for index in range(3))
    assert device_class_restore_supported(target, target, SPACING, SPACING, CONTRACT, classes=2)
    if sum(target) > limit:
        with pytest.raises(ContractError, match="coordinate table exceeds"):
            device_class_restore_supported((1, 1, 1), target, SPACING, SPACING, CONTRACT, classes=2)
    else:
        assert device_class_restore_supported(
            (1, 1, 1), target, SPACING, SPACING, CONTRACT, classes=2,
        )


def _device_channels_last(
    logits: np.ndarray[tuple[int, ...], np.dtype[np.float16 | np.float32]],
    target_shape: tuple[int, int, int],
) -> np.ndarray[tuple[int, ...], np.dtype[np.uint16]] | None:
    """Run device restoration on channels-last logits, or return None if unsupported."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    return resample_device_logits_argmax(
        mx.array(np.moveaxis(logits, 0, -1)), target_shape, SPACING, SPACING, CONTRACT,
    )


def _reference(
    logits: np.ndarray[tuple[int, ...], np.dtype[np.float16 | np.float32]],
    target_shape: tuple[int, int, int],
) -> np.ndarray[tuple[int, ...], np.dtype[np.uint16]]:
    """Restore class logits using the materialized reference path."""
    restored = resample_probabilities_or_data(logits, target_shape, SPACING, SPACING, CONTRACT)
    return np.asarray(np.argmax(restored, axis=0), dtype=np.uint16)


@pytest.mark.metal
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize(
    ("classes", "source_shape", "target_shape"),
    [
        pytest.param(2, (2, 3, 4), (3, 5, 7), id="tiny-upsample"),
        pytest.param(3, (5, 7, 11), (3, 4, 6), id="odd-downsample"),
        pytest.param(32, (1, 5, 7), (3, 7, 1), id="thin-source-and-target"),
        pytest.param(118, (4, 5, 6), (7, 8, 9), id="large-label-vocabulary"),
        pytest.param(3, (2, 3, 5), (2, 3, 5), id="identity"),
    ],
)
def test_fused_restore_matches_materialized_reference_across_shapes(
    classes: int,
    source_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
    dtype: type[np.float16] | type[np.float32],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare fused class restoration with the reference across supported shapes.

    Float16 logits must round interpolated values to float16 before the argmax,
    as the reference does; small logits make the resulting ties frequent.
    """
    monkeypatch.setattr(metal_restore, "MINIMUM_FUSED_CLASS_VOXELS", 0)
    scale = 0.01 if dtype is np.float16 else 1.0
    logits = np.random.default_rng(classes).normal(
        scale=scale, size=(classes, *source_shape)
    ).astype(dtype)

    result = resample_class_logits_argmax_optimized(
        logits, target_shape, SPACING, SPACING, CONTRACT,
    )
    device = _device_channels_last(logits, target_shape)

    assert result.dtype == np.uint16
    assert result.flags.c_contiguous
    expected = _reference(logits, target_shape)
    assert np.array_equal(result, expected)
    assert device is not None and np.array_equal(device, expected)


@pytest.mark.metal
@pytest.mark.parametrize(
    ("heads", "depth", "half"), [(2, 1, True), (3, 5, False), (33, 2, True), (118, 3, False)],
)
def test_same_grid_preserves_subnormals_and_first_ties(
    heads: int, depth: int, half: bool,
) -> None:
    """Compare same-grid class selection across IEEE scores and both memory layouts."""
    dtype = np.float16 if half else np.float32
    smallest = np.nextafter(dtype(0), dtype(1))
    maximum = np.finfo(dtype).max if half else np.float32(1e30)
    scores = np.array([-maximum, -2, -smallest, -0.0, 0.0, smallest, 2, maximum], dtype=dtype)
    logits = np.random.default_rng(77).choice(scores, size=(heads, depth, 3, 7))
    logits[:, 0, 0, 0] = 0
    logits[-1, 0, 0, 0] = smallest
    logits[:, 0, 0, 1] = -smallest
    logits[:2, 0, 0, 1] = (-0.0, 0.0)
    logits = logits[:, :, ::-1, :]
    shape = (depth, 3, 7)
    expected = np.asarray(np.argmax(logits, axis=0), dtype=np.uint16)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(metal_restore, "MINIMUM_FUSED_CLASS_VOXELS", 0)
        output = resample_class_logits_argmax_optimized(
            logits, shape, SPACING, SPACING, CONTRACT,
        )
    device = _device_channels_last(np.ascontiguousarray(logits), shape)
    np.testing.assert_array_equal(output, expected, strict=True)
    np.testing.assert_array_equal(device, expected, strict=True)


@pytest.mark.host
@pytest.mark.parametrize(
    ("bits", "reverse"), [(0x7c00, False), (0x7c01, True), (0xfc00, True), (0xffff, False)],
)
def test_fused_restore_rejects_nonfinite_half_scores(bits: int, reverse: bool) -> None:
    """Reject either sign of infinity and varied NaNs near the end of a large score grid."""
    words = np.zeros((2, 33, 65, 67), dtype=np.uint16)
    words[-1, -1, -1, -1] = bits
    values = words.view(np.float16)
    if reverse:
        values = values[:, :, ::-1, :]
    with pytest.raises(ContractError, match="requires finite"):
        resample_class_logits_argmax_optimized(
            values, (33, 65, 67), SPACING, SPACING, CONTRACT,
        )


@pytest.mark.metal
@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    width=st.integers(1, 3),
    exponent=st.integers(0, 14),
    earlier=st.integers(0, 7),
    later=st.integers(8, 31),
)
def test_device_restoration_preserves_ties_between_shared_source_winners(
    axis: int, width: int, exponent: int, earlier: int, later: int,
) -> None:
    """Expand both high-margin and near-tie regions of the same source volume."""
    source_shape = tuple(4 if i == axis else width for i in range(3))
    target_shape = (
        20 if axis == 0 else width, 20 if axis == 1 else width, 20 if axis == 2 else width,
    )
    peak = np.float16(2**exponent)
    minimum = np.nextafter(np.float16(0), np.float16(1))
    logits = np.full((32, *source_shape), -peak, dtype=np.float16)
    planes = np.moveaxis(logits, axis + 1, 1)
    planes[later, :2] = peak
    planes[earlier, 2:] = (np.array([0, np.nextafter(peak, np.float16(0))], dtype=np.float16)
                           .reshape(2, 1, 1))
    planes[later, 2:] = np.array([minimum, peak], dtype=np.float16).reshape(2, 1, 1)
    assert np.all(np.argmax(logits, axis=0) == later)

    # The stencil at index 16 gives the last plane weight 0.8.
    expected = _reference(logits, target_shape)
    assert np.all(np.take(expected, 16, axis=axis) == earlier)
    restored = _device_channels_last(logits, target_shape)
    np.testing.assert_array_equal(restored, expected, strict=True)


@pytest.mark.metal
@pytest.mark.parametrize(
    ("bits", "expanded"), [(0x7c00, False), (0x7c01, True), (0xfc00, True), (0xffff, False)],
)
def test_device_restoration_declines_nonfinite_half_scores(bits: int, expanded: bool) -> None:
    """Reject infinities and NaNs before either half-precision device dispatch."""
    words = np.zeros((16, 2, 3, 4), dtype=np.uint16)
    words[-1, -1, -1, -1] = bits
    target = (4, 6, 8) if expanded else (2, 3, 4)
    assert _device_channels_last(words.view(np.float16), target) is None


@pytest.mark.metal
def test_device_restoration_retains_the_largest_uint16_label() -> None:
    """A source winner with the same ID as the ambiguity marker still wins after resizing."""
    logits = np.zeros((65536, 2, 1, 1), dtype=np.float16)
    logits[-1] = 16.0
    target = (10, 1, 1)
    expected = np.full(target, 65535, dtype=np.uint16)
    np.testing.assert_array_equal(_device_channels_last(logits, target), expected, strict=True)


@pytest.mark.metal
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("background_override", [None, -1e4])
@pytest.mark.parametrize(
    ("source_shape", "target_shape", "slab_splits"),
    [
        pytest.param((4, 5, 6), (7, 8, 9), (1, 3, 4), id="upsample-slabs"),
        pytest.param((7, 5, 6), (3, 4, 5), (2, 5, 7), id="downsample-slabs"),
    ],
)
def test_streaming_device_restorer_matches_materialized_device_and_bg_override(
    source_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
    slab_splits: tuple[int, ...],
    dtype: type[np.float16] | type[np.float32],
    background_override: float | None,
) -> None:
    """Compare slab-by-slab order-1 restoration against full-volume device restore."""
    from nnunet_mlx.kernels.metal_restore import StreamingDeviceRestorer
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    classes = 6
    logits = np.random.default_rng(77).normal(size=(classes, *source_shape)).astype(dtype)
    if background_override is not None:
        logits[0, 0, :, :] = 10.0
    dev_logits = mx.array(np.moveaxis(logits, 0, -1))
    expected_full = resample_device_logits_argmax(
        dev_logits, target_shape, SPACING, SPACING, CONTRACT,
        background_override=background_override,
    )
    assert expected_full is not None
    expected_host = logits.copy()
    if background_override is not None:
        expected_host[0] = np.asarray(background_override, dtype=dtype)
    expected_ref = _reference(expected_host, target_shape)
    assert np.array_equal(expected_full, expected_ref)

    restorer = StreamingDeviceRestorer(
        source_shape, target_shape, classes,
        round_to_half=dtype is np.float16,
        background_override=background_override,
    )
    start = 0
    for stop in slab_splits:
        restorer.push_slab(start, stop, dev_logits[start:stop])
        start = stop
    actual = restorer.finish()
    assert np.array_equal(actual, expected_full)


@pytest.mark.metal
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_same_grid_device_restore_applies_the_background_override(
    dtype: type[np.float16] | type[np.float32],
) -> None:
    """Replace background scores when no interpolation is needed."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    shape = (4, 5, 6)
    logits = np.random.default_rng(77).normal(size=(6, *shape)).astype(dtype)
    logits[0, 0] = 10.0
    actual = resample_device_logits_argmax(
        mx.array(np.moveaxis(logits, 0, -1)), shape, SPACING, SPACING, CONTRACT,
        background_override=-1e4,
    )
    np.testing.assert_array_equal(actual, np.argmax(logits[1:], axis=0) + 1)


@pytest.mark.metal
def test_streaming_restorer_raises_range_error_for_finite_overflow_and_contract_for_nonfinite(
) -> None:
    """Distinguish finite float32 magnitude overflow from non-finite logits in push_slab."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    restorer = StreamingDeviceRestorer(
        (2, 2, 2), (3, 3, 3), 2, round_to_half=False,
    )
    overflow = mx.full((2, 2, 2, 2), float(np.finfo(np.float32).max) * 0.5, dtype=mx.float32)
    with pytest.raises(FusedRestoreRangeError, match="magnitude range"):
        restorer.push_slab(0, 2, overflow)
    nonfinite = mx.array(np.full((2, 2, 2, 2), float("inf"), dtype=np.float32))
    with pytest.raises(ContractError, match="non-finite logits"):
        restorer.push_slab(0, 2, nonfinite)


@pytest.mark.host
def test_restore_mapped_logits_validates_half_and_float32_ranges() -> None:
    """Reject non-finite float16 logits with float16 wording and return None on float32 overflow."""
    bad_half = np.zeros((2, 2, 2, 2), dtype=np.float16)
    bad_half[0, 0, 0, 0] = np.float16("inf")
    with pytest.raises(ContractError, match="finite float16 logits"):
        restore_mapped_logits(bad_half, (3, 3, 3), slab_bytes=1024)

    overflow_f32 = np.full(
        (2, 2, 2, 2), np.float32(np.finfo(np.float32).max) * 0.5, dtype=np.float32,
    )
    assert restore_mapped_logits(overflow_f32, (3, 3, 3), slab_bytes=1024) is None
