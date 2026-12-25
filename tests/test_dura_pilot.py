"""Synthetic single-sheet and native NIfTI contracts for the dura research pilot."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts import dura_pilot as pilot
from scripts.dura_sheet import Image, Marks, Mask, cut, metrics, refine
from scripts.dura_view import plane

pytestmark = pytest.mark.host


def curved() -> tuple[Image, Mask, Mask, Marks]:
    """A known thin sheet and adjacent tissue have matching center intensities."""
    i, j, k = np.indices((48, 48, 32))
    center = 15 + np.rint(1.8 * np.sin(i / 10) + 1.5 * np.cos(j / 15)).astype(int)
    target = (k >= center) & (k < center + 2)
    prior = target & ((i < 18) | (i > 30))
    noise = np.random.default_rng(17).normal(0, 0.025, target.shape)
    image = ((target | (k > center + 5)) + noise).astype(np.float32)
    marks = np.zeros(target.shape, np.uint8)
    for x in (12, 36):
        for y in range(19, 29):
            z = int(center[x, y, 0])
            marks[x, y, z : z + 2] = 1
            marks[x, y, z - 2] = 2
            marks[x, y, z + 4 : z + 9] = 2
    return image, target, prior, marks


def test_cut_matches_exhaustive_minimum() -> None:
    """Allowing empty columns must not break the paired boundary objective."""
    rng = np.random.default_rng(5)
    spans = [(a, b) for a in range(4) for b in range(a, 4) if b - a <= 2]
    for _ in range(15):
        unary = rng.integers(-75, 76, (2, 1, 3))
        marks = np.zeros(unary.shape, np.uint8)
        marks[0, 0, 1], marks[1, 0, 2] = 1, 2
        result = cut(unary.astype(np.float32) / np.float32(100), marks, 2, 2)
        costs: list[tuple[int, bool]] = []
        for (a, b), (c, d) in product(spans, repeat=2):
            mask = np.zeros(unary.shape, bool)
            mask[0, 0, a:b] = True
            mask[1, 0, c:d] = True
            if mask[0, 0, 1] and not mask[1, 0, 2]:
                energy = int(unary[mask].sum()) + 32 * (abs(a - c) + abs(b - d))
                costs.append((energy, np.array_equal(mask, result)))
        assert min(e for e, ok in costs if ok) == min(e for e, _ in costs)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_single_sheet_recovers_a_gap_without_entering_lookalike(axis: int) -> None:
    image, target, prior, marks = curved()
    image = np.moveaxis(image, 2, axis)
    truth = np.moveaxis(target, 2, axis)
    seeds = np.moveaxis(marks, 2, axis)
    for base in (np.moveaxis(prior, 2, axis), np.zeros_like(truth)):
        proposal = refine([image], base, seeds, axis, 0.25)
        assert proposal[seeds == 1].all() and not proposal[seeds == 2].any()
        # Boundary smoothing can include a neighbor but must not label the adjacent slab.
        assert proposal[truth].all()
        assert not proposal[(image > 0.5) & ~truth].any()
        assert (proposal & ~truth).sum() < 0.01 * truth.sum()


def test_only_the_marked_gap_changes() -> None:
    image, truth, prior, marks = curved()
    prior[5:9] = False
    protected = prior.any(axis=2)
    with pytest.raises(ValueError, match="empty SIAM"):
        refine([image], prior, marks, 2, 0.25, gaps_only=True)
    z = int(truth[24, 24].argmax())
    marks[24, 24, z] = 1
    edited = refine([image], prior, marks, 2, 0.25, gaps_only=True)
    assert edited[24, 24, z] and not edited[5:9].any()
    np.testing.assert_array_equal(edited[protected], prior[protected])
    marks[12, 24, int(truth[12, 24].argmax())] = 2
    with pytest.raises(ValueError, match="protected"):
        refine([image], prior, marks, 2, 0.25, gaps_only=True)


def test_conflicting_strokes_and_empty_columns() -> None:
    cost = np.ones((5, 5, 5), np.float32)
    marks = np.zeros(cost.shape, np.uint8)
    assert not cut(cost, marks, 2, 3).any()
    marks[0, 0, [0, 4]] = 1
    with pytest.raises(ValueError, match="width"):
        cut(cost, marks, 2, 2)
    marks[0, 0, 2] = 2
    with pytest.raises(ValueError, match="sheet"):
        cut(cost, marks, 2, 5)


def test_axis_errors_exclude_missing_and_multiple_intervals() -> None:
    truth = np.zeros((3, 1, 6), bool)
    truth[:, :, 1:3] = True
    proposal = np.zeros_like(truth)
    proposal[0, 0, 2:4] = True
    proposal[1, 0, [1, 3]] = True
    scores = metrics(proposal, truth, 2, 0.25)
    assert scores["mean_paired_edge_error_mm"] == 0.25
    assert scores["matched_single_layer_columns"] == scores["missed_columns"] == 1
    assert scores["prediction_multilayer_columns"] == 1
    assert metrics(np.zeros_like(truth), truth, 2, 0.25)["mean_paired_edge_error_mm"] is None


def test_case_edit_and_score_on_flipped_odd_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only substitute SIAM inference. Use its two real label groups on a shifted block grid."""
    mr, truth, _, marks = curved()
    affine = np.array([[0, -0.25, 0, 31], [-0.25, 0, 0, -10], [0, 0, 0.25, 50], [0, 0, 0, 1]])
    full = np.pad(mr, ((9, 8), (8, 8), (16, 16)))
    source, work, roi, run = (tmp_path / name for name in ("t1.nii", "case", "patch", "run"))
    pilot.save(source, full, affine)

    def predict(path: Path, out: Path, folds: int) -> pilot.Record:
        image = pilot.read_grid(path)
        assert image.shape == (33, 32, 32)
        np.testing.assert_allclose(image.affine @ [1, 2, 1, 1], affine @ [2.5, 4.5, 2.5, 1])
        assert np.asarray(image.dataobj)[4, 4, 8] == pytest.approx(full[8:10, 8:10, 16:18].mean())
        out.mkdir()
        tissue = np.ones(image.shape, np.uint8)
        merged = np.zeros_like(tissue)
        tissue[5:15, 4:20, 15] = 6
        tissue[25:28, 4:20, 16] = 8
        merged[5:15, 4:20, 15] = 7
        merged[25:28, 4:20, 16] = 36
        pilot.save(out / "t.nii", tissue, image.affine)
        pilot.save(out / "r.nii", merged, image.affine)
        return dict(
            tissue=str(out / "t.nii"),
            merged=str(out / "r.nii"),
            labels=dict(zip(pilot.NAMES, (7, 8, 35, 36), strict=True)),
        )

    monkeypatch.setattr(pilot, "infer", predict)
    pilot.prepare(source, work)
    case = pilot.Case.load(work)
    case.patch(roi, (33, 32, 32), "k")
    p = pilot.Patch.load(roi)
    np.testing.assert_array_equal(p.image, mr)
    np.testing.assert_allclose(p.affine @ [0, 0, 0, 1], affine @ [9, 8, 16, 1])
    assert p.dura.sum() == 1280 and p.head.sum() == 384
    assert p.dura[1, 0, 14] and not p.dura[0, 0, 14]
    assert plane(p.dura, 2, 14)[-1, 1] and not plane(p.dura, 2, 14)[0, 1]
    pilot.save(roi / "seeds.nii", marks, p.affine)
    pilot.save(roi / "truth.nii", truth, p.affine)
    pilot.save(roi / "bad.nii", marks, affine)
    with pytest.raises(ValueError, match="mismatch"):
        p.edit(run, marks=roi / "bad.nii")
    with pytest.raises(ValueError, match="both"):
        p.edit(run)
    summary = p.edit(run, marks=roi / "seeds.nii", t2=roi / "t1.nii.gz")
    assert summary["baseline_voxels"] == 1280
    result = p.score(run, roi / "truth.nii")
    assert result["reference_assigned_GM"] == (truth & (p.parent == 1)).sum()
    assert result["reference_outside_selected_parents"] == (truth & (p.parent != 6)).sum()
    union = roi / "union"
    p.edit(union, marks=roi / "seeds.nii", include_head=True)
    assert (
        p.score(union, roi / "truth.nii")["reference_outside_selected_parents"]
        == (truth & ~np.isin(p.parent, [6, 8])).sum()
    )
    _, base, proposal = p.compare(run)
    assert (proposal & truth).sum() > (base & truth).sum()
    assert (proposal & (p.parent == 1)).any()
    with pytest.raises(FileExistsError):
        p.edit(run, marks=roi / "seeds.nii")
    with pytest.raises(ValueError, match="Empty"):
        p.score(run, roi / "marks.nii.gz")
    source.touch()
    with pytest.raises(ValueError, match="changed"):
        pilot.Case.load(work)
