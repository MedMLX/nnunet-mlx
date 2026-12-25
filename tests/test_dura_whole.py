"""Exercise the native MRI mapping and conservative no-click surface decisions."""

from pathlib import Path

import numpy as np
import pytest

from scripts.dura_whole import (
    ADDED,
    CHECK,
    DISAGREE,
    GAP,
    GRAY,
    REMOVED,
    WEAK,
    Prior,
    blocks,
    keep_connected,
    lookup,
    profile_fit,
    review_table,
    scan,
    shifted_input,
)

pytestmark = pytest.mark.host


def test_shifted_sampling_and_inverse_at_all_parities() -> None:
    x = np.arange(6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10)
    moved = shifted_input(x)
    assert moved[0, 1, 2] == pytest.approx(x[1:3, 3:5, 5:7].mean())
    assert moved[-1, -1, -1] == x[-1, -1, -1]
    with pytest.raises(ValueError, match="even-sized"):
        shifted_input(x[1:])
    lattice = np.zeros(moved.shape, bool)
    lattice[1, 1, 2] = True
    lattice[2, 3, 4] = True
    expected = np.zeros_like(x, bool)
    expected[3:5, 3:5, 5:7] = True
    expected[-1, -1, -1] = True
    np.testing.assert_array_equal(blocks(lattice, 1), expected)
    centers = np.indices(lattice.shape).reshape(3, -1).T
    actual = lookup(lattice, centers, 1)
    np.testing.assert_array_equal(
        actual, expected.reshape(3, 2, 4, 2, 5, 2).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)
    )


def test_bright_sheet_or_cortical_step() -> None:
    z = np.arange(-7, 8)
    ridge = np.exp(-(((z - 1) / 1.5) ** 2))
    profiles = np.stack([ridge, ridge[::-1], z > 0, np.ones_like(z), 1 - ridge]).astype(np.float32)
    peak, width, strength = profile_fit(profiles, 1.0)
    np.testing.assert_allclose(peak[:2], [1, -1], atol=0.03)
    assert (width[:2] > 2).all() and (strength[:2] > 0.9).all()
    assert not strength[2:].any()


def test_reconnect_cut_and_reject_unanchored_addition(tmp_path: Path) -> None:
    prior = np.zeros((9, 9, 9), bool)
    prior[2:7, 4, 4] = True
    flags = np.zeros((18, 18, 18), np.uint8)
    flags[8, 8:10, 8:10] = REMOVED | DISAGREE
    flags[9, 8:10, 8:10] = REMOVED | DISAGREE
    flags[1:5, 1:5, 1:5] = ADDED | GRAY | GAP
    flags[6:13, 10:12, 8:10] = ADDED | DISAGREE
    # Ensure the cut remains split even after applying the new edge strip.
    flags[8:10, 10:12, 8:10] = 0
    result = keep_connected(prior, flags)
    assert result[8:10, 8:10, 8:10].all()
    assert (flags[8:10, 8:10, 8:10] == CHECK | DISAGREE).all()
    assert not result[1:5, 1:5, 1:5].any()
    assert (flags[1:5, 1:5, 1:5] == CHECK).all()
    assert result[11, 10, 8]
    assert review_table(flags, tmp_path / "regions.tsv") == 1
    row = (tmp_path / "regions.tsv").read_text().splitlines()[1].split()
    assert flags[tuple(map(int, row[:3]))] & CHECK


def test_no_click_gap_vessel_and_tissue_restrictions() -> None:
    _, j, k = np.indices((48, 48, 32))
    image = (0.15 + np.exp(-(((k - 15.5) / 1.6) ** 2)) + 0.03 * np.sin(j)).astype(np.float32)
    x, y, z = np.indices((24, 24, 16))
    hole = (x - 12) ** 2 + (y - 12) ** 2 <= 6
    tissue = np.full(z.shape, 6, np.uint8)
    vessel = np.zeros_like(hole)
    first = Prior(((z == 7) | (z == 8)) & ~hole, tissue, vessel)
    second = Prior((z == 7) & ~hole, tissue, vessel)
    flags = scan(image, first, second)
    result = keep_connected(first.dura, flags)
    assert result[24, 24, 15] and flags[24, 24, 15] & GAP
    assert (flags & ADDED).any()
    vessel[hole] = True
    masked = scan(image, first, second, batch=2048)
    assert not (masked[blocks(vessel)] & ADDED).any()
    vessel[hole] = False
    tissue[hole] = 4
    masked = scan(image, first, second)
    assert not (masked[blocks(hole)] & GAP).any()


def test_review_includes_weak_only_voxels_and_ranks_conflicts_first(tmp_path: Path) -> None:
    flags = np.zeros((64, 32, 32), np.uint8)
    flags[0:3, 6, 7] = WEAK
    flags[45:50, 6, 7] = WEAK
    flags[62, 20, 23] = GRAY | ADDED
    path = tmp_path / "review.tsv"
    assert review_table(flags, path) == 2
    header, first, second = (s.split() for s in path.read_text().splitlines())
    assert first[:3] == ["62", "20", "23"]
    assert [r[header.index("weak")] for r in (first, second)] == ["5", "3"]
