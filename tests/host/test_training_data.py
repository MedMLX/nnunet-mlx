"""Training data preparation and patch sampling contracts."""

from __future__ import annotations

import json
import shutil
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nibabel.nifti1 import Nifti1Image
from nnunet_reference.oracle.fixtures import raw_inference_fixture

from nnunet_mlx.errors import ContractError
from nnunet_mlx.training.data import PatchSampler, prepare_training_data

pytestmark = pytest.mark.host


def _write_dataset_layout(
    tmp_path: Path, channel_names: dict[str, str], *, ignore: bool = True,
) -> tuple[Path, Path]:
    images = tmp_path / "imagesTr"
    images.mkdir()
    labels = tmp_path / "labelsTr"
    labels.mkdir()
    (tmp_path / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": channel_names,
                "labels": {"background": 0, "lesion": 1, **({"ignore": 2} if ignore else {})},
                "file_ending": ".nii",
            }
        ),
        encoding="utf-8",
    )
    return images, labels


@settings(max_examples=4, deadline=None, derandomize=True)
@given(base=st.integers(-800, 200), spread=st.integers(1, 900),
       first_width=st.integers(1, 8), second_width=st.integers(1, 8))
@example(base=100, spread=200, first_width=3, second_width=8)
def test_native_ct_plan_fits_training_foreground_only(
    base: int, spread: int, first_width: int, second_width: int,
) -> None:
    """Pool equal foreground samples per training scan and reuse the fit for validation."""
    with TemporaryDirectory() as directory:
        _check_ct_fit(Path(directory), base, spread, first_width, second_width)


def _check_ct_fit(
    tmp_path: Path, base: int, spread: int, first_width: int, second_width: int,
) -> None:
    images, labels = _write_dataset_layout(tmp_path, {"1": "MRI", "0": "cT"})
    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps([{"train": ["first", "negative", "second"], "val": ["validation"]}]),
        encoding="utf-8",
    )
    affine = np.eye(4)
    shape = (16, 16, 16)
    mri = np.indices(shape, dtype=np.float32)[0] + 1
    nibabel = import_module("nibabel")
    for case, intensity, width in (
        ("first", base, first_width), ("negative", -900, 0),
        ("second", base + spread, second_width), ("validation", 1800, 6),
    ):
        image = np.full(shape, -1000, np.float32)
        target = np.zeros(shape, dtype=np.uint8)
        image[4 : 4 + width] = intensity
        target[4 : 4 + width] = 1
        target[1, 1, 1] = 2
        image[1, 1, 1] = 1800
        nibabel.save(Nifti1Image(image, affine), images / f"{case}_0000.nii")
        nibabel.save(Nifti1Image(mri, affine), images / f"{case}_0001.nii")
        nibabel.save(Nifti1Image(target, affine), labels / f"{case}.nii")

    data = prepare_training_data(tmp_path, tmp_path / "prepared", splits_file=split_path)
    assert data.plans.configuration.normalization_schemes == (
        "CTNormalization", "ZScoreNormalization",
    )
    assert data.plans.configuration.use_mask_for_norm == (False, True)
    assert data.plans.intensity_properties == {
        "0": {"mean": base + spread / 2, "std": spread / 2,
              "percentile_00_5": float(base), "percentile_99_5": float(base + spread)}
    }
    for case, expected in (("first", -1), ("second", 1), ("validation", 1)):
        image, target = data.arrays(case)
        np.testing.assert_array_equal(image[..., 0][target == 1], expected)


@pytest.mark.parametrize("ignored", (False, True))
def test_ct_fit_preserves_ordered_foreground_draws(ignored: bool) -> None:
    """Fit all CT statistics to the same draws from a heterogeneous foreground."""
    rng = np.random.default_rng(961)
    shape = (6, 7, 8)
    voxels = rng.integers(1, 1000, size=shape, dtype=np.int16)
    labels = rng.integers(0, 3 if ignored else 2, size=shape, dtype=np.uint8)
    labels[0, 0, 0] = 1
    population = voxels.T[labels.T == 1]
    draws = np.random.RandomState(1234).randint(population.size, size=10_000, dtype=np.intp)
    sampled = population[draws].astype(np.float64)
    lower, upper = np.percentile(sampled, (0.5, 99.5))
    expected = {
        "mean": float(sampled.mean()), "std": max(float(sampled.std()), 1e-8),
        "percentile_00_5": float(lower), "percentile_99_5": float(upper),
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        images, targets = _write_dataset_layout(root, {"0": "CT"}, ignore=ignored)
        nibabel = import_module("nibabel")
        nibabel.save(Nifti1Image(voxels, np.eye(4)), images / "case_0000.nii")
        nibabel.save(Nifti1Image(labels, np.eye(4)), targets / "case.nii")
        prepared = prepare_training_data(root, root / "prepared", fold="all")
        assert prepared.plans.intensity_properties["0"] == expected


@pytest.mark.parametrize(
    ("axis", "high", "label", "uncropped", "order"),
    [
        (0, False, 1, False, [2, 0, 1]),
        (2, True, 1, False, [1, 2, 0]),
        (1, False, 2, False, [2, 1, 0]),
        (2, True, 2, False, [1, 2, 0]),
        (0, True, 0, False, [0, 2, 1]),
        (1, True, 1, True, [2, 0, 1]),
    ],
)
def test_training_crop_preserves_foreground_on_permuted_grids(
    tmp_path: Path, axis: int, high: bool, label: int, uncropped: bool, order: list[int],
) -> None:
    """Reject a crop dropping foreground while allowing its exterior ignore voxels."""
    shape = (5, 6, 7)
    inner = tuple(slice(None) if uncropped else slice(1, -1) for _ in shape)
    image = np.zeros(shape, np.float32)
    image[inner] = 1
    target = np.zeros(shape, np.uint8)
    target[2, 2, 2] = 1
    edge = [2, 2, 2]
    edge[axis] = shape[axis] - 1 if high else 0
    target[tuple(edge)] = label

    plans, _ = raw_inference_fixture()
    plans["image_reader_writer"] = "NibabelIO"
    plans["transpose_forward"] = order
    plans["transpose_backward"] = [order.index(index) for index in range(3)]
    images, targets = _write_dataset_layout(tmp_path, {"0": "MRI"})
    nibabel = import_module("nibabel")
    nibabel.save(Nifti1Image(image, np.eye(4)), images / "case_0000.nii")
    nibabel.save(Nifti1Image(target, np.eye(4)), targets / "case.nii")
    plan_file = tmp_path / "plans.json"
    plan_file.write_text(json.dumps(plans), encoding="utf-8")
    destination = tmp_path / "prepared"
    if not uncropped and label == 1:
        with pytest.raises(ContractError, match="the image crop excludes a foreground label"):
            prepare_training_data(tmp_path, destination, plans_file=plan_file, fold="all")
        assert not destination.exists()
    else:
        prepared = prepare_training_data(tmp_path, destination, plans_file=plan_file, fold="all")
        actual_image, actual_target = prepared.arrays("case")
        wanted = target[inner].T.transpose(order)
        np.testing.assert_array_equal(actual_target, wanted, strict=True)
        np.testing.assert_array_equal(actual_image[..., 0], np.ones(wanted.shape, np.float32))


@pytest.mark.parametrize("spatial_augment", (False, True))
@settings(max_examples=4, deadline=None, derandomize=True)
@given(annotation=st.tuples(st.integers(0, 31), st.integers(0, 31), st.integers(0, 23)))
@example(annotation=(0, 0, 12))
def test_sparse_annotation_sampling_selects_annotated_slices(
    spatial_augment: bool, annotation: tuple[int, int, int],
) -> None:
    """Sample only annotated slices, retaining cases with annotated background only."""
    with TemporaryDirectory() as directory:
        _check_sparse_sampling(Path(directory), spatial_augment, annotation, 21)


def _check_sparse_sampling(
    tmp_path: Path, spatial_augment: bool, annotation: tuple[int, int, int], seed: int,
) -> None:
    images, labels = _write_dataset_layout(tmp_path, {"0": "MRI"})
    shape = (32, 32, 24)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    image = np.indices(shape, dtype=np.float32)[0] + 1
    nibabel = import_module("nibabel")
    for case, annotated in (("background", 0), ("lesion", 1), ("unannotated", None)):
        target = np.full(shape, 2, dtype=np.uint8)
        if annotated is not None:
            target[annotation] = annotated
        nibabel.save(Nifti1Image(image, affine), images / f"{case}_0000.nii")
        nibabel.save(Nifti1Image(target, affine), labels / f"{case}.nii")

    data = prepare_training_data(
        tmp_path,
        tmp_path / "prepared",
        configuration="2d",
        patch_size=(16, 16),
        fold="all",
    )
    sampler = PatchSampler(
        data, batch_size=1, augment=spatial_augment, spatial_augment=spatial_augment
    )
    seen: set[int] = set()
    for _, target in sampler.batches(seed=seed, epoch=1, steps=64):
        annotations = target[target >= 0]
        assert annotations.size > 0
        seen.add(int(annotations[0]))
    assert seen == {0, 1}


def test_prepare_training_data_refits_ct_intensities_with_shared_topology(tmp_path: Path) -> None:
    """Shared multi-fold topology must still refit CT statistics per fold's training split."""
    images, labels = _write_dataset_layout(tmp_path, {"0": "CT"}, ignore=False)
    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps([
            {"train": ["a", "b"], "val": ["c", "d"]},
            {"train": ["c", "d"], "val": ["a", "b"]},
        ]),
        encoding="utf-8",
    )
    affine = np.eye(4)
    shape = (16, 16, 16)
    nibabel = import_module("nibabel")
    for case, intensity in (("a", 100.0), ("b", 200.0), ("c", 600.0), ("d", 800.0)):
        image = np.full(shape, -1000.0, np.float32)
        target = np.zeros(shape, dtype=np.uint8)
        image[4:10] = intensity
        target[4:10] = 1
        nibabel.save(Nifti1Image(image, affine), images / f"{case}_0000.nii")
        nibabel.save(Nifti1Image(target, affine), labels / f"{case}.nii")

    fold0 = prepare_training_data(
        tmp_path, tmp_path / "fold0", splits_file=split_path, fold=0
    )
    fold1_preserved = prepare_training_data(
        tmp_path,
        tmp_path / "fold1_preserved",
        plans_file=fold0.folder / "plans.json",
        splits_file=split_path,
        fold=1,
        refit_ct_intensities=False,
    )
    assert fold1_preserved.plans.intensity_properties == fold0.plans.intensity_properties

    fold1_refit = prepare_training_data(
        tmp_path,
        tmp_path / "fold1_refit",
        plans_file=fold0.folder / "plans.json",
        splits_file=split_path,
        fold=1,
        refit_ct_intensities=True,
    )
    assert fold1_refit.plans.configuration.raw == fold0.plans.configuration.raw
    assert fold1_refit.plans.intensity_properties == {
        "0": {
            "mean": 700.0,
            "std": 100.0,
            "percentile_00_5": 600.0,
            "percentile_99_5": 800.0,
        }
    }
    image_c, target_c = fold1_refit.arrays("c")
    np.testing.assert_array_equal(image_c[..., 0][target_c == 1], -1.0)


@pytest.mark.parametrize(
    ("reader", "kind"),
    [
        ("NibabelIO", "corrupt"),
        ("NibabelIO", "nan_spacing"),
        ("SimpleITKIO", "corrupt"),
        ("SimpleITKIO", "zero_spacing"),
        ("SimpleITKIO", "zero_shape"),
    ],
)
def test_prepare_training_data_rejects_corrupt_header_and_invalid_geometry(
    tmp_path: Path, reader: str, kind: str,
) -> None:
    """Wrap NiBabel/SimpleITK header errors and invalid dims or spacings in ContractError."""
    raw = tmp_path / "raw"
    images = raw / "imagesTr"
    labels = raw / "labelsTr"
    images.mkdir(parents=True)
    labels.mkdir()
    suffix = ".nii" if reader == "NibabelIO" else ".mha"
    (raw / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "MRI"},
                "labels": {"background": 0, "lesion": 1},
                "file_ending": suffix,
                "overwrite_image_reader_writer": reader,
            }
        ),
        encoding="utf-8",
    )
    target = images / f"case0_0000{suffix}"
    label_path = labels / f"case0{suffix}"
    nibabel = import_module("nibabel")
    valid_mask = np.zeros((4, 4, 4), dtype=np.uint8)
    valid_mask[1:3, 1:3, 1:3] = 1
    if reader == "NibabelIO":
        nibabel.save(Nifti1Image(valid_mask, np.eye(4)), label_path)
    else:
        label_path.write_bytes(b"placeholder")

    if kind == "corrupt":
        target.write_bytes(b"not a medical image")
    elif kind == "nan_spacing":
        image = Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), np.eye(4))
        image.header["pixdim"][1] = float("nan")
        nibabel.save(image, target)
    elif kind == "zero_spacing":
        header = (
            "ObjectType = Image\nNDims = 3\nDimSize = 4 4 4\n"
            "ElementSpacing = 1 0 1\nElementType = MET_FLOAT\nElementDataFile = LOCAL\n"
        ).encode("ascii")
        target.write_bytes(header + b"\x00" * (4 * 4 * 4 * 4))
    else:
        header = (
            "ObjectType = Image\nNDims = 3\nDimSize = 4 0 4\n"
            "ElementSpacing = 1 1 1\nElementType = MET_FLOAT\nElementDataFile = LOCAL\n"
        ).encode("ascii")
        target.write_bytes(header)

    with pytest.raises(ContractError):
        prepare_training_data(raw, tmp_path / "prepared", fold="all")


def test_prepare_training_data_resolves_label_suffix_case_and_rejects_collisions(
    tmp_path: Path, case_sensitive_volume: Path,
) -> None:
    """Resolve labelsTr case-insensitively on file_ending and reject case collisions."""
    raw = case_sensitive_volume / "raw"
    raw.mkdir()
    images, labels = _write_dataset_layout(raw, {"0": "MRI"}, ignore=False)
    (raw / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "MRI"},
                "labels": {"background": 0, "lesion": 1},
                "file_ending": ".nii.gz",
            }
        ),
        encoding="utf-8",
    )
    nibabel = import_module("nibabel")
    shape = (16, 16, 16)
    signal = np.random.default_rng(0).normal(1.0, 0.2, shape).astype(np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[4:10, 4:10, 4:10] = 1
    nibabel.save(Nifti1Image(signal, np.eye(4)), images / "case0_0000.nii.gz")
    nibabel.save(Nifti1Image(mask, np.eye(4)), labels / "case0.NII.GZ")

    prepared = prepare_training_data(raw, tmp_path / "prepared", fold="all")
    _, loaded_labels = prepared.arrays("case0")
    assert int(loaded_labels.max()) == 1

    nibabel.save(Nifti1Image(mask, np.eye(4)), labels / "case0.nii.gz")
    with pytest.raises(ContractError, match="multiple training labels"):
        prepare_training_data(raw, tmp_path / "colliding", fold="all")

    # The default macOS volume opens a label whose case ID is capitalized differently.
    plain = tmp_path / "raw"
    shutil.copytree(raw, plain, ignore=shutil.ignore_patterns("case0.NII.GZ"))
    (plain / "labelsTr" / "case0.nii.gz").rename(plain / "labelsTr" / "Case0.nii.gz")
    if (plain / "labelsTr" / "case0.nii.gz").exists():
        prepare_training_data(plain, tmp_path / "recased", fold="all")
    else:
        with pytest.raises(ContractError, match="missing training label"):
            prepare_training_data(plain, tmp_path / "recased", fold="all")


def test_prepared_arrays_reject_malformed_numpy_cache(tmp_path: Path) -> None:
    """Reject corrupt, archive-shaped, truncated, or empty prepared NumPy caches."""
    raw = tmp_path / "raw"
    raw.mkdir()
    images, labels = _write_dataset_layout(raw, {"0": "MRI"}, ignore=False)
    nibabel = import_module("nibabel")
    shape = (16, 16, 16)
    signal = np.random.default_rng(0).normal(1.0, 0.2, shape).astype(np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[4:10, 4:10, 4:10] = 1
    nibabel.save(Nifti1Image(signal, np.eye(4)), images / "case0_0000.nii")
    nibabel.save(Nifti1Image(mask, np.eye(4)), labels / "case0.nii")
    data = prepare_training_data(raw, tmp_path / "prepared", fold="all")
    case = data.split.train[0]
    folder = data.folder / "cases" / case
    image, target = data.arrays(case)
    image_path = folder / "image.npy"
    saved_image = image_path.read_bytes()
    saved_labels = (folder / "labels.npy").read_bytes()

    for malformed in ("text", "archive", "truncated_archive", "empty_spatial"):
        image_path.write_bytes(saved_image)
        (folder / "labels.npy").write_bytes(saved_labels)
        if malformed == "text":
            image_path.write_bytes(b"not a NumPy file")
        elif malformed == "archive":
            with image_path.open("wb") as output:
                np.savez(output, arrays=np.zeros(1, dtype=np.float32), allow_pickle=False)
        elif malformed == "truncated_archive":
            image_path.write_bytes(b"PK\x03\x04truncated zip")
        else:
            np.save(image_path, np.empty((0, *image.shape[1:]), dtype=np.float32))
            np.save(folder / "labels.npy", np.empty((0, *target.shape[1:]), dtype=np.uint8))
        with pytest.raises(ContractError, match=f"prepared .*{case}"):
            data.arrays(case)
