"""Coverage and halfway rounding contracts on the actual prediction grid."""

from __future__ import annotations

from itertools import pairwise
from math import inf, ldexp, nextafter

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from nnunet_mlx.data.resampling import separate_z_axis
from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.inference import logits_to_probabilities, probabilities_to_segmentation
from nnunet_mlx.prediction.sliding_window import compute_steps

pytestmark = pytest.mark.host


@st.composite
def _tile_grid(
    draw: st.DrawFn,
) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    rank = draw(st.sampled_from((2, 3)))
    patch = tuple(draw(st.integers(1, 96)) for _ in range(rank))
    image = tuple(p + draw(st.integers(0, 128)) for p in patch)
    return image, patch, draw(st.floats(0.0625, 1.0, allow_nan=False, allow_infinity=False))


@given(grid=_tile_grid())
@example(grid=((3, 5), (1, 3), 0.5))
def test_sliding_window_covers_every_plane(
    grid: tuple[tuple[int, ...], tuple[int, ...], float],
) -> None:
    """The rounded windows cover both endpoints and leave no gap."""
    image, patch, fraction = grid
    offsets = compute_steps(image, patch, step_fraction=fraction)
    for starts, size, width in zip(offsets, image, patch, strict=True):
        assert starts[0] == 0
        assert starts[-1] + width == size
        assert all(0 <= right - left <= width for left, right in pairwise(starts))


@given(grid=_tile_grid(), invalid=st.integers(-8, 0))
def test_sliding_window_rejects_nonpositive_patch_axes(
    grid: tuple[tuple[int, ...], tuple[int, ...], float], invalid: int,
) -> None:
    image, patch, fraction = grid
    with pytest.raises(ContractError, match="positive"):
        compute_steps(image, (invalid, *patch[1:]), step_fraction=fraction)


def test_sliding_window_rejects_unrepresentable_axis_schedule() -> None:
    """The smallest positive float cannot specify an indexable nonzero interval."""
    with pytest.raises(ContractError, match="too many"):
        compute_steps((2, 2), (1, 1), step_fraction=float.fromhex("0x0.0000000000001p-1022"))


@given(exponent=st.integers(-1074, 1023), axis=st.integers(0, 2), tied=st.booleans())
@example(exponent=-1074, axis=2, tied=False)
@example(exponent=1023, axis=0, tied=True)
def test_separate_axis_requires_a_unique_coarsest_spacing(
    exponent: int, axis: int, tied: bool,
) -> None:
    """Separate adjacent binary64 spacings while treating exact ties as isotropic."""
    finer = ldexp(1.0, exponent)
    coarser = nextafter(finer, inf)
    spacings = [finer, finer, finer]
    spacings[axis] = coarser
    if tied:
        spacings[(axis + 1) % 3] = coarser
    spacing = (spacings[0], spacings[1], spacings[2])
    assert separate_z_axis(spacing, spacing, force=True) == (
        (False, None) if tied else (True, axis)
    )


@given(side=st.integers(1, 9), significant=st.sampled_from((2.0**-26, 2.0**-25)))
def test_positive_region_logits_can_still_decode_as_background(
    side: int, significant: float,
) -> None:
    """A positive logit at the float32 sigmoid tie remains below the active threshold."""
    logits = np.full((1, side, side), significant, dtype=np.float32)
    probabilities = logits_to_probabilities(logits, has_regions=True)
    np.testing.assert_array_equal(probabilities, 0.5)
    labels = probabilities_to_segmentation(probabilities, regions_class_order=(1,))
    assert not labels.any()


@given(label=st.integers(65530, 65542), region=st.booleans())
@example(label=65535, region=False)
@example(label=65536, region=False)
@example(label=65536, region=True)
def test_probability_labels_fit_the_output_dtype(label: int, region: bool) -> None:
    """Decoded class and region labels survive uint16 storage or raise before conversion."""
    probabilities = np.zeros((1 if region else label + 1, 1, 1), dtype=np.float32)
    probabilities[-1] = 1
    order = (label,) if region else None
    if label <= np.iinfo(np.uint16).max:
        actual = probabilities_to_segmentation(probabilities, regions_class_order=order)
        assert actual.dtype == np.uint16
        assert actual.item() == label
    else:
        with pytest.raises(ContractError, match="uint16"):
            probabilities_to_segmentation(probabilities, regions_class_order=order)
