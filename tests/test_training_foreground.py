"""Prepared foreground tables preserve class-directed sampling on the host."""

from __future__ import annotations

import json
import shutil
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Image

from nnunet_mlx.errors import ContractError
from nnunet_mlx.training.data import Batch, PatchSampler, PreparedDataset, prepare_training_data

_CASE = "both"


@pytest.fixture(scope="module")
def prepared_foreground(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Prepare two distant target classes, one absent class, and declared ignore."""
    root = tmp_path_factory.mktemp("foreground-tables")
    raw = root / "raw"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "MRI"},
        "labels": {"background": 0, "organ": 1, "lesion": 2, "ignore": 3},
        "file_ending": ".nii.gz",
    }), encoding="utf-8")
    splits = root / "splits.json"
    splits.write_text(json.dumps([{"train": [_CASE, "organ-only"], "val": ["validation"]}]))
    nibabel = import_module("nibabel")
    for case in (_CASE, "organ-only", "validation"):
        labels = np.zeros((40, 40, 40), dtype=np.uint8)
        labels[6:11, 6:11, 6:11] = 1
        if case != "organ-only":
            labels[26:31, 26:31, 26:31] = 2
        affine = np.eye(4)
        image = labels.astype(np.float32) + np.float32(0.25)
        nibabel.save(Nifti1Image(image, affine), raw / "imagesTr" / f"{case}_0000.nii.gz")
        nibabel.save(Nifti1Image(labels, affine), raw / "labelsTr" / f"{case}.nii.gz")
    prepare_training_data(raw, root / "prepared", patch_size=(16, 16, 16), splits_file=splits)
    return root / "prepared"


def _clone(prepared: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Modify only this test's prepared cache copy."""
    clone = tmp_path / "prepared"
    shutil.copytree(prepared, clone)
    return clone, clone / "cases" / _CASE / "foreground.npz"


def _sample(prepared: Path) -> list[Batch]:
    sampler = PatchSampler(
        PreparedDataset.load(prepared), batch_size=1, augment=False, focus_label=2,
    )
    return list(sampler.batches(seed=217, epoch=2, steps=24))


@pytest.mark.host
def test_focus_sampling_is_independent_of_zip_member_order(
    prepared_foreground: Path, tmp_path: Path,
) -> None:
    clone, path = _clone(prepared_foreground, tmp_path)
    with np.load(path, allow_pickle=False) as saved:
        organ = np.asarray(saved["arr_0"], dtype=np.int32)
        lesion = np.asarray(saved["arr_1"], dtype=np.int32)
    np.savez(path, arr_1=lesion, arr_0=organ, allow_pickle=False)

    expected = _sample(prepared_foreground)
    actual = _sample(clone)
    assert any(np.any(target == 2) for _, target in expected)
    for (image, labels), (expected_image, expected_labels) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(image, expected_image)
        np.testing.assert_array_equal(labels, expected_labels)


@pytest.mark.host
@pytest.mark.parametrize("damage", [
    "wrong_class", "outside", "all_ignore", "float", "rank", "oversize", "missing", "not_archive",
])
def test_focus_sampler_refuses_malformed_or_stale_coordinate_tables(
    prepared_foreground: Path, tmp_path: Path, damage: str,
) -> None:
    clone, path = _clone(prepared_foreground, tmp_path)
    with np.load(path, allow_pickle=False) as saved:
        first = np.asarray(saved["arr_0"], dtype=np.int32)
        second = np.asarray(saved["arr_1"], dtype=np.int32)

    match damage:
        case "wrong_class":
            np.savez(path, first, first, allow_pickle=False)
        case "outside":
            np.savez(path, first, np.array([[-1, 0, 0]], dtype=np.int32), allow_pickle=False)
        case "all_ignore":
            label_file = path.parent / "labels.npy"
            shape = np.load(label_file, allow_pickle=False).shape
            np.save(label_file, np.full(shape, 3, dtype=np.uint8), allow_pickle=False)
        case "float":
            np.savez(path, first, second.astype(np.float32), allow_pickle=False)
        case "rank":
            np.savez(path, first, second[0], allow_pickle=False)
        case "oversize":
            np.savez(path, first, np.repeat(second[:1], 1025, axis=0), allow_pickle=False)
        case "missing":
            np.savez(path, first, allow_pickle=False)
        case "not_archive":
            with path.open("wb") as file:
                np.save(file, second, allow_pickle=False)
        case _:
            raise AssertionError(damage)
    with pytest.raises(ContractError, match="invalid prepared foreground for 'both'"):
        _sample(clone)


@pytest.mark.host
@pytest.mark.parametrize("invalid", [-3, 4])
def test_invalid_prepared_label_at_a_cached_point_reports_the_label_error(
    prepared_foreground: Path, tmp_path: Path, invalid: int,
) -> None:
    clone, path = _clone(prepared_foreground, tmp_path)
    with np.load(path, allow_pickle=False) as saved:
        location = tuple(int(coordinate) for coordinate in saved["arr_1"][0])
    labels = path.parent / "labels.npy"
    targets = np.load(labels, allow_pickle=False).astype(np.int16)
    assert targets[location] == 2
    targets[location] = invalid
    np.save(labels, targets, allow_pickle=False)

    with pytest.raises(
        ContractError, match=r"prepared labels for 'both'.*absent from dataset\.json",
    ):
        _sample(clone)


@pytest.mark.host
@pytest.mark.parametrize("dense_tail", [False, True], ids=["indexed", "dense_tail"])
def test_preparation_publishes_foreground_across_full_and_partial_blocks(
    tmp_path: Path, dense_tail: bool,
) -> None:
    """Retain early and late samples, absent tables, and the ignore exclusion."""
    raw = tmp_path / "raw"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "MRI"},
        "labels": {"background": 0, **{f"class_{k}": k for k in range(1, 33)}, "ignore": 33},
        "file_ending": ".nii",
    }), encoding="utf-8")
    # Eight C-order planes span two sample blocks. The ninth is a short final block.
    labels = np.zeros((9, 512, 512), dtype=np.uint8)
    first, boundary, tail = (0, 1, 2), (4, 0, 0), (8, 511, 511)
    labels[first] = labels[tail] = 1
    labels[boundary] = 32
    if dense_tail:
        labels[4, 0, 4:33] = np.arange(3, 32, dtype=np.uint8)
    labels[8, 0, 0] = 33
    # Store nibabel's x,y,z axes so the reader sees the tested z,y,x order.
    nibabel = import_module("nibabel")
    voxels = labels.transpose(2, 1, 0)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    nibabel.save(Nifti1Image(voxels.astype(np.float32) + 0.25, affine),
                 raw / "imagesTr" / "specimen_0000.nii")
    nibabel.save(Nifti1Image(voxels, affine), raw / "labelsTr" / "specimen.nii")
    prepared = prepare_training_data(
        raw, tmp_path / "prepared", configuration="3d_fullres", patch_size=(8, 16, 16),
        fold="all",
    )
    archive = prepared.folder / "cases" / "specimen" / "foreground.npz"
    with np.load(archive, allow_pickle=False) as saved:
        assert len(saved.files) == 32
        np.testing.assert_array_equal(saved["arr_0"], np.array([first, tail], dtype=np.int32))
        assert saved["arr_1"].shape == (0, 3)
        np.testing.assert_array_equal(saved["arr_31"], np.array([boundary], dtype=np.int32))
