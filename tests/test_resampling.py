"""Host resampling compared with the pinned upstream libraries."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import cast
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.oracle.network import real_image_input
from nnunet_reference.real_cases import anatomical_labels

from nnunet_mlx.data.resampling import resample_probabilities_or_data, resample_segmentation
from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import ResamplingContract


def _segmentation_contract(
    mode: str | None, *, order: int = 1, order_z: int = 0,
) -> ResamplingContract:
    """Build a segmentation resampling contract for label tests."""
    kwargs: dict[str, object] = {
        "is_seg": True, "order": order, "order_z": order_z, "force_separate_z": None,
    }
    if mode is not None:
        kwargs["seg_tiebreak"] = mode
    return ResamplingContract.from_configuration(
        {"resampling_fn_seg": "resample_data_or_seg_to_shape",
         "resampling_fn_seg_kwargs": kwargs},
        field="resampling_fn_seg", expected_is_seg=True,
    )


@pytest.mark.oracle
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
@pytest.mark.parametrize("order", [0, 1, 3])
@pytest.mark.parametrize("mode", ["nearest", "lowest", "highest"])
def test_explicit_segmentation_modes_match_batchgenerators(
    axis: int | None, order: int, mode: str,
) -> None:
    """Compare explicit segmentation modes with the source implementation."""
    resize_segmentation = import_module("batchgenerators.augmentations.utils").resize_segmentation
    segmentation = anatomical_labels()
    # Retain the upstream ignore-label case in a real source grid.
    segmentation[0, 0, 0] = -1
    target: list[int] = [8, 9, 10] if axis is None else list(segmentation.shape)
    spacing = [1.0, 1.0, 1.0]
    if axis is not None:
        target[axis] = 2 * target[axis] - 1
        spacing[axis] = 6.0
    expected = resize_segmentation(segmentation, target, order=order, seg_tiebreak=mode)
    result = resample_segmentation(
        segmentation[None], target, spacing, (1, 1, 1),
        _segmentation_contract(mode, order=order, order_z=order),
    )
    np.testing.assert_array_equal(result[0], expected)
    assert result.dtype == segmentation.dtype
    assert result.flags.c_contiguous


@pytest.mark.oracle
@pytest.mark.parametrize("separate", (False, True))
@given(axis=st.integers(0, 2), old=st.integers(1, 50), new=st.integers(1, 60))
@example(axis=0, old=2, new=49)
@example(axis=2, old=2, new=49)
def test_axis_gather_matches_installed_scipy_half_pixel_mapping(
    axis: int, old: int, new: int, separate: bool,
) -> None:
    """Keep upstream's half-pixel ties when separate-axis labels are gathered."""
    map_coordinates = import_module("scipy.ndimage").map_coordinates
    shape = [3, 4, 5]
    shape[axis] = old
    target = list(shape)
    target[axis] = new
    spacing = [1.0, 1.0, 1.0]
    spacing[axis] = 5.0 if separate else 1.0
    array = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)[..., ::-1]
    coords = np.indices(target, dtype=np.float64)
    coords[axis] = old / new * (coords[axis] + 0.5) - 0.5
    expected = map_coordinates(array, coords, order=0, mode="nearest")
    result = resample_segmentation(
        array[None], target, spacing, spacing, _segmentation_contract(None, order=0),
    )
    np.testing.assert_array_equal(result[0], expected, strict=True)


@pytest.mark.host
@pytest.mark.parametrize(
    ("unsigned", "descending"),
    [(False, False), (True, False), (False, True), (True, True)],
)
@settings(max_examples=12, deadline=None, derandomize=True)
@given(offset=st.integers(1, 4095), axis=st.integers(0, 2))
@example(offset=1, axis=2)
def test_nearest_labels_keep_large_integer_ids(
    offset: int, axis: int, unsigned: bool, descending: bool,
) -> None:
    """Nearest resampling repeats the original integer ID, including beyond binary64 precision."""
    base = (1 << 63) if unsigned else -(1 << 53)
    dtype = np.uint64 if unsigned else np.int64
    labels = np.array([base + offset if unsigned else base - offset, base], dtype=dtype)
    if descending:
        labels = labels[::-1]
    shape = tuple(2 if dim == axis else 1 for dim in range(3))
    labels = labels.reshape((1, *shape))
    expected = np.repeat(labels, 2, axis=axis + 1)
    actual = resample_segmentation(
        labels, expected.shape[1:], (1, 1, 1), (1, 1, 1),
        _segmentation_contract(None, order=0),
    )
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.oracle
@pytest.mark.parametrize("mode", ("nearest", "highest", "lowest"))
@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    shape=st.tuples(st.integers(2, 6), st.integers(2, 6), st.integers(2, 6)),
    target=st.tuples(st.integers(1, 8), st.integers(1, 8), st.integers(1, 8)),
    axis=st.one_of(st.none(), st.integers(0, 2)),
)
@example(shape=(4, 4, 4), target=(7, 7, 7), axis=None)
@example(shape=(6, 6, 2), target=(13, 3, 4), axis=0)
def test_linear_labels_match_pinned_stencils(
    shape: tuple[int, int, int], target: tuple[int, int, int],
    mode: str, axis: int | None,
) -> None:
    """Match complete label maps across mixed and homogeneous neighborhoods and exact ties."""
    resize = import_module("batchgenerators.augmentations.utils").resize_segmentation
    labels = np.random.default_rng(55).integers(-1, 14, size=shape, dtype=np.int16)[..., ::-1]
    spacing = [1.0] * 3
    if axis is None:
        expected = resize(labels, target, order=1, seg_tiebreak=mode)
    else:
        spacing[axis] = 5.0
        in_plane = target[:axis] + target[axis + 1:]
        resized = [resize(plane, in_plane, order=1, seg_tiebreak=mode)
                   for plane in np.moveaxis(labels, axis, 0)]
        expected = resize(np.moveaxis(np.stack(resized), 0, axis), target,
                          order=1, seg_tiebreak=mode)
    actual = resample_segmentation(
        labels[None], target, spacing, (1, 1, 1), _segmentation_contract(mode, order_z=1),
    )
    np.testing.assert_array_equal(actual[0], expected, strict=True)


@pytest.mark.oracle
@settings(max_examples=24, deadline=None, derandomize=True)
@given(axis=st.integers(0, 2), old=st.integers(2, 8), new=st.integers(1, 15))
@example(axis=0, old=2, new=3)
def test_separate_axis_linear_labels_retain_strict_threshold(
    axis: int, old: int, new: int,
) -> None:
    """The legacy pass leaves a voxel at zero when no indicator exceeds one half."""
    resample = import_module("nnunetv2.preprocessing.resampling.default_resampling")
    shape = [3, 4, 5]
    shape[axis] = old
    labels = np.random.default_rng(4).integers(1, 6, (1, *shape), dtype=np.int16)
    target = list(shape)
    target[axis] = new
    spacing = [1.0] * 3
    spacing[axis] = 5.0
    expected = resample.resample_data_or_seg(
        labels, np.asarray(target), True, axis=axis, order=0, order_z=1, do_separate_z=True,
    )
    actual = resample_segmentation(
        labels, target, spacing, (1, 1, 1), _segmentation_contract(None, order=0, order_z=1),
    )
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.oracle
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize(
    ("order", "order_z", "force_separate_z"),
    [(1, 0, False), (3, 0, False), (3, 0, None), (1, 0, True), (1, 1, True), (3, 1, True)],
)
def test_float_resampling_matches_pinned_nnunet_bitwise(
    dtype: type[np.float16] | type[np.float32],
    order: int,
    order_z: int,
    force_separate_z: bool | None,
) -> None:
    """Interpolate in float64 and round once to the input dtype, as upstream does.

    Half input is what nnU-Net's float16 accumulation hands to restoration; the
    rounding back to float16 decides near-tie labels. An interpolating separate
    axis must not round the in-plane pass first.
    """
    source = import_module("nnunetv2.preprocessing.resampling.default_resampling")
    # The whole-volume cases span multiple output slabs with mixed axis scales.
    shape, target = ((97, 101, 37), (111, 93, 39)) if force_separate_z is False else (
        (7, 20, 22), (13, 31, 17)
    )
    data = real_image_input(shape, 3).astype(dtype)
    arguments = (target, (5.0, 1.0, 1.0), (1.0, 0.7, 1.3))
    expected = source.resample_data_or_seg_to_shape(
        data, *arguments, is_seg=False, order=order, order_z=order_z,
        force_separate_z=force_separate_z,
    )
    actual = resample_probabilities_or_data(
        data, *arguments,
        ResamplingContract("resample_data_or_seg_to_shape", order, order_z, force_separate_z),
    )
    assert expected.dtype == dtype
    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.float32))


@pytest.mark.oracle
@pytest.mark.parametrize("in_plane_order", (1, 3))
@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    source=st.tuples(*(st.integers(2, 7) for _ in range(3))),
)
def test_separate_axis_rounds_half_after_both_passes(
    axis: int, source: tuple[int, int, int], in_plane_order: int,
) -> None:
    """Keep FP64 intermediates until the final interpolation and half-precision cast."""
    upstream = pytest.importorskip("nnunetv2.preprocessing.resampling.default_resampling")
    data = np.random.default_rng(221).uniform(-3, 3, (2, *source)).astype(np.float16)
    data = np.flip(data, axis=axis + 1)
    target = tuple(width + 2 for width in source)
    spacing = tuple(4.0 if index == axis else 1.0 for index in range(3))
    target_spacing = (1.0, 1.0, 1.0)
    contract = ResamplingContract("resample_data_or_seg_to_shape", in_plane_order, 1, True)
    expected = upstream.resample_data_or_seg_to_shape(
        data, target, spacing, target_spacing, is_seg=False, order=in_plane_order,
        order_z=1, force_separate_z=True,
    ).astype(np.float32)
    actual = resample_probabilities_or_data(data, target, spacing, target_spacing, contract)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.host
@pytest.mark.parametrize("half", (False, True))
@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    source=st.tuples(*(st.integers(1, 9) for _ in range(3))),
    target=st.tuples(st.integers(1, 32), st.integers(1, 13), st.integers(1, 13)),
    flip_axis=st.integers(0, 2),
)
@example(source=(3, 1, 7), target=(11, 4, 3), flip_axis=0)
@example(source=(5, 7, 3), target=(19, 4, 9), flip_axis=1)
@example(source=(25, 7, 9), target=(16, 19, 7), flip_axis=2)
@example(source=(1, 1, 5), target=(27, 3, 9), flip_axis=1)
@example(source=(53, 29, 41), target=(65, 17, 49), flip_axis=1)
@example(source=(69, 31, 9), target=(35, 27, 11), flip_axis=0)
def test_cubic_slabs_match_padded_spline_bits(
    source: tuple[int, int, int], target: tuple[int, int, int], flip_axis: int,
    half: bool,
) -> None:
    """Retain cubic edge weights and half rounding across mixed axis scales."""
    from nnunet_mlx.data import resampling

    resize = cast(
        "Callable[..., npt.NDArray[np.floating]]", import_module("skimage.transform").resize,
    )
    dtype = np.float16 if half else np.float32
    channel = np.random.default_rng(19).normal(size=source).astype(dtype)
    channel.flat[0] = -0.0
    channel.flat[-1] = np.finfo(dtype).smallest_subnormal
    channel = np.flip(channel, axis=flip_axis)
    if target[0] == 1 or source == target:
        target = (target[0] + 1, *target[1:])
    expected = resize(
        channel.astype(np.float64) if half else channel, target,
        order=3, mode="edge", anti_aliasing=False,
    ).astype(dtype).astype(np.float32)
    contract = ResamplingContract("resample_data_or_seg_to_shape", 3, 0, False)
    # Exercise the slab path on the small edge and singleton grids.
    with patch.object(resampling, "_SPLINE_SLAB_VOXELS", 0):
        actual = resampling.resample_probabilities_or_data(
            channel[None], target, (1., 1., 1.), (1., 1., 1.), contract,
        )
    np.testing.assert_array_equal(actual[0].view(np.uint32), expected.view(np.uint32))


@pytest.mark.host
def test_cubic_sampling_retains_rounding_at_halfway_values() -> None:
    """Alternating adjacent FP32 intensities place interpolated voxels near a midpoint."""
    from nnunet_mlx.data import resampling

    resize = cast(
        "Callable[..., npt.NDArray[np.floating]]", import_module("skimage.transform").resize,
    )
    channel = np.ones((16, 8, 6), dtype=np.float32)
    channel[1::2] = np.nextafter(np.float32(1), np.float32(2))
    target = (31, 9, 7)
    expected = resize(channel, target, order=3, mode="edge", anti_aliasing=False)
    contract = ResamplingContract("resample_data_or_seg_to_shape", 3, 0, False)
    with patch.object(resampling, "_SPLINE_SLAB_VOXELS", 0):
        actual = resample_probabilities_or_data(
            channel[None], target, (1., 1., 1.), (1., 1., 1.), contract,
        )
    np.testing.assert_array_equal(actual[0].view(np.uint32), expected.view(np.uint32))


@pytest.mark.oracle
@pytest.mark.parametrize(
    ("force_separate_z", "tied", "target_is_coarser"),
    [
        ("omitted", False, False),
        (None, False, False),
        (True, True, False),
        (False, False, True),
        (None, True, True),
    ],
)
@settings(max_examples=8, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    coarse=st.integers(2, 8),
    threshold=st.one_of(st.none(), st.integers(2, 7)),
)
@example(axis=0, coarse=4, threshold=5)
def test_spline_plan_options_match_pinned_upstream(
    force_separate_z: str | bool | None,
    threshold: int | None,
    axis: int,
    coarse: int,
    tied: bool,
    target_is_coarser: bool,
) -> None:
    """Retain omitted defaults and explicit anisotropy policy through restoration."""
    from nnunet_mlx.data.resampling import resample_probabilities_or_data
    from nnunet_mlx.kernels.metal_restore import resample_class_logits_argmax_optimized
    from nnunet_mlx.prediction.restore import resample_class_logits_argmax_parallel

    options: dict[str, object] = (
        {}
        if force_separate_z == "omitted"
        else {
            "force_separate_z": force_separate_z,
            **({"separate_z_anisotropy_threshold": threshold} if threshold is not None else {}),
        }
    )

    source = import_module("nnunetv2.preprocessing.resampling.default_resampling")
    values = np.random.default_rng(904).normal(size=(3, 3, 5, 7)).astype(np.float32)
    coarse_axes = (axis, (axis + 1) % 3) if tied else (axis,)
    spacing = tuple(float(coarse) if index in coarse_axes else 1.0 for index in range(3))
    args = ((2, 7, 7), (1.0, 1.0, 1.0) if target_is_coarser else spacing, spacing)
    kwargs = {"is_seg": False, "order": 1, "order_z": 0, **options}
    contract = ResamplingContract.from_configuration(
        {"resampling_fn_probabilities": "resample_data_or_seg_to_shape",
         "resampling_fn_probabilities_kwargs": kwargs},
        field="resampling_fn_probabilities", expected_is_seg=False,
    )
    expected = source.resample_data_or_seg_to_shape(values, *args, **kwargs)
    np.testing.assert_array_equal(
        resample_probabilities_or_data(values, *args, contract), expected,
    )
    np.testing.assert_array_equal(
        resample_class_logits_argmax_parallel(values, *args, contract), expected.argmax(0),
    )
    np.testing.assert_array_equal(
        resample_class_logits_argmax_optimized(values, *args, contract), expected.argmax(0),
    )


@pytest.mark.host
def test_resampling_rejects_non_positive_dimensions_and_preserves_unchanged_out_of_plane(
) -> None:
    """Reject empty input/target shapes and skip cubic out-of-plane when shape matches."""
    from nnunet_mlx.data.resampling import coordinate_map, nearest_axis_indices, resize_plane

    contract = ResamplingContract("resample_data_or_seg_to_shape", 1, 0, False)
    with pytest.raises(ContractError, match="positive"):
        resample_probabilities_or_data(
            np.empty((1, 0, 2, 2), dtype=np.float32), (1, 2, 2), (1, 1, 1), (1, 1, 1), contract,
        )
    with pytest.raises(ContractError, match="positive"):
        resample_segmentation(
            np.empty((0, 2, 2, 2), dtype=np.int32), (2, 2, 2), (1, 1, 1), (1, 1, 1), contract,
        )
    with pytest.raises(ContractError, match="positive"):
        resize_plane(np.zeros((0, 2), dtype=np.float32), (2, 2), order=1)
    with pytest.raises(ContractError, match="positive"):
        nearest_axis_indices(0, 2)
    with pytest.raises(ContractError, match="positive"):
        coordinate_map((2, 0, 2), (2, 2, 2))

    seg = np.array([[[[0, 1], [1, 0]], [[1, 0], [0, 1]]]], dtype=np.int32)
    same_z_contract = ResamplingContract("resample_data_or_seg_to_shape", 0, 3, True)
    with patch("scipy.ndimage.map_coordinates", side_effect=AssertionError("must not interpolate")):
        out = resample_segmentation(seg, (2, 3, 3), (5.0, 1.0, 1.0), (1.0, 1.0, 1.0),
                                    same_z_contract)
    assert out.shape == (1, 2, 3, 3)
