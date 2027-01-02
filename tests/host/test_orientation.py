"""Voxel order a named model was trained on: turning a scan and turning its mask back."""

from __future__ import annotations

from importlib import import_module
from itertools import permutations, product
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models._orientation import segment_in_axes
from nnunet_mlx.named_models.dkfz import flare2022, toothfairy2, word

pytestmark = pytest.mark.host
nib = import_module("nibabel")

SHAPE = (5, 6, 7)


def _right_half(scan: Path, destination: Path, _overwrite: bool) -> RunResult:
    """Label by stored order alone, as a model trained without mirroring does.

    The training order is LPS: the first voxel axis runs to the patient's left, so the
    first half of that axis is the right side (1) and the rest the left side (2).
    """
    image = nib.load(scan)
    mask = np.full(image.shape, 2, np.uint8)
    mask[: image.shape[0] // 2] = 1
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, image.affine), target)
    result = {"outputs": {"mask": str(target)}, "artifacts": {}, "details": {}}
    return cast(RunResult, result)


def test_sides_follow_the_patient_for_every_stored_order(tmp_path: Path) -> None:
    """A scan keeps its sides, shape and position whichever way its voxels are stored."""
    spacing = (0.8, 1.1, 2.5)
    orders = [
        "".join(codes[axis] for axis in axes)
        for axes in permutations(range(3))
        for codes in product("LR", "PA", "SI")
    ]
    assert len(orders) == 48
    for order in orders:
        turn = nib.orientations.axcodes2ornt(order)
        affine = np.zeros((4, 4))
        for axis, (world, sign) in enumerate(turn):
            affine[int(world), axis] = sign * spacing[axis]
        affine[:, 3] = (3.0, -4.0, 5.0, 1.0)
        source = tmp_path / f"{order}.nii.gz"
        nib.save(nib.Nifti1Image(np.arange(210, dtype=np.int16).reshape(SHAPE), affine), source)

        result = segment_in_axes(
            source, tmp_path / order, axes="LPS", name="test", overwrite=False,
            predict=_right_half,
        )

        mask = nib.load(result["outputs"]["mask"])
        assert mask.shape == SHAPE
        np.testing.assert_allclose(mask.affine, affine, rtol=0, atol=1e-6)
        labels = np.asarray(mask.dataobj)
        x = nib.affines.apply_affine(affine, np.argwhere(np.ones(SHAPE)))[:, 0].reshape(SHAPE)
        # World x grows towards the patient's right, so the right side has the larger x.
        assert x[labels == 1].min() > x[labels == 2].max(), order


def test_side_labelling_models_turn_the_scan_and_pass_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One scan and a loaded batch both reach the predictor in the training order."""
    seen: list[tuple[str, object]] = []

    def predict(**options: object) -> RunResult:
        (scan,) = cast(list[Path], options["image_paths"])
        order = "".join(nib.aff2axcodes(nib.load(scan).affine))
        seen.append((order, options.get("step_fraction")))
        return _right_half(scan, cast(Path, options["output_dir"]), False)

    class Loaded:
        segment_case = staticmethod(predict)

    def load(**options: object) -> Loaded:
        seen.append(("load", options["step_fraction"]))
        return Loaded()

    monkeypatch.setattr(medmlx, "segment_case", predict)
    monkeypatch.setattr(medmlx, "load_model", load)
    source = tmp_path / "ras.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.int16), np.eye(4)), source)

    word.run(image_path=source, output_dir=tmp_path / "word", step_fraction=0.7)
    toothfairy2.run(image_path=source, output_dir=tmp_path / "teeth")
    word.load_model(step_fraction=0.7).run(image_path=source, output_dir=tmp_path / "batch")
    flare2022.run(image_path=source, output_dir=tmp_path / "flare")

    assert seen == [("LPS", 0.7), ("RAS", 0.5), ("load", 0.7), ("LPS", None), ("RAS", 0.5)]
    first, batch = (nib.load(tmp_path / name / "mask.nii.gz") for name in ("word", "batch"))
    np.testing.assert_array_equal(np.asarray(first.dataobj), np.asarray(batch.dataobj))
    # In the input's RAS order the first voxel axis runs to the patient's right.
    assert np.asarray(first.dataobj)[0, 0, 0] == 2 and np.asarray(first.dataobj)[-1, 0, 0] == 1
