"""Regression checks for model metadata, cascade ownership and output generations."""

from __future__ import annotations

import io
import json
import os
import pickle
from collections.abc import Callable, Mapping
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from weakref import ReferenceType, ref
from zipfile import ZipFile

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from nnunet_reference.oracle.fixtures import raw_inference_fixture

from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.data.preprocessing import preprocess_raw_case
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.folder import CheckpointProvenance, ModelBundle
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec
from nnunet_mlx.named_models import siam
from nnunet_mlx.plans import PlansContract, ResamplingContract
from nnunet_mlx.prediction.ensembling import (
    average_probability_files,
    merge_probability_files,
    validate_ensemble_properties,
)
from nnunet_mlx.prediction.export import (
    ExportedFiles,
    RestoredPrediction,
    export_prediction,
    prediction_is_complete,
)
from nnunet_mlx.storage.filesystem import publish_files

if TYPE_CHECKING:
    from mlx.core import array
    from nibabel.nifti1 import Nifti1Image

    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

pytestmark = pytest.mark.host


@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    values=st.lists(st.floats(0, 1, width=32), min_size=3, max_size=5),
    width=st.integers(1, 7),
)
@example(values=[1.0, 2.0**-24, 2.0**-24], width=3)
def test_ensemble_releases_each_temporary_before_reading_the_next(
    values: list[float], width: int,
) -> None:
    """Keep only the accumulator between file reads and preserve float32 addition order."""
    references: list[ReferenceType[npt.NDArray[np.float32]]] = []
    copy_contiguous = np.ascontiguousarray

    def observe(
        array: npt.NDArray[np.generic], dtype: npt.DTypeLike | None = None,
    ) -> npt.NDArray[np.float32]:
        if len(references) > 1:
            assert references[-1]() is None
        volume = cast("npt.NDArray[np.float32]", copy_contiguous(array, dtype=dtype))
        references.append(ref(volume))
        return volume

    shape = (2, 3, width)
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        paths = [Path(directory) / f"input-{index}.npz" for index in range(len(values))]
        for path, value in zip(paths, values, strict=True):
            np.savez_compressed(path, probabilities=np.full(shape, value, dtype=np.float32))
        patch.setattr(np, "ascontiguousarray", observe)
        result = average_probability_files(paths)

    expected = np.float32(values[0])
    for value in values[1:]:
        expected += np.float32(value)
    expected /= np.float32(len(values))
    np.testing.assert_array_equal(
        result.view(np.uint32), np.full(shape, expected).view(np.uint32), strict=True,
    )
    assert len(references) == len(paths)


@pytest.mark.parametrize(
    ("alias", "voxel_size"),
    [
        ("same-path", None),
        ("symlink", 1.4),
        ("hardlink", 1.4),
        ("linked-directory", None),
    ],
)
def test_siam_rejects_output_aliases_without_changing_input(
    alias: str, voxel_size: float | None,
) -> None:
    """Reject aliases before reorienting the scan or starting inference."""
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        source = folder / "mask.nii.gz"
        affine = np.diag((-1, -1, 1, 1)) if voxel_size is None else np.eye(4)
        nibabel = import_module("nibabel")
        nibabel.save(nibabel.Nifti1Image(np.ones((2, 3, 4), dtype=np.float32), affine), source)
        before = source.read_bytes()
        output = folder if alias == "same-path" else folder / "out"
        if alias == "linked-directory":
            output.symlink_to(folder, target_is_directory=True)
        elif alias != "same-path":
            output.mkdir()
            target = output / source.name
            if alias == "symlink":
                target.symlink_to(source)
            else:
                target.hardlink_to(source)
        weights = folder / "weights"
        weights.mkdir()
        with pytest.raises(InvalidInputError, match="must differ"):
            siam.run(
                image_path=source, output_dir=output, weights_path=weights,
                voxel_size=voxel_size, overwrite=True,
            )
        assert source.read_bytes() == before


@pytest.mark.parametrize(("identity", "invalid"), [
    ({"labels": {"background": 0, "vessel": 1, "ignore": 2}}, 2),
    ({"labels": {"background": 0, "organ": [1, 2, 3], "lesion": 3},
      "regions_class_order": [1, 3]}, 2),
])
def test_unmapped_decoded_values_never_replace_a_mask(
    tmp_path: Path, identity: dict[str, object], invalid: int,
) -> None:
    """Ignore IDs and region membership alone cannot authorize an exported voxel."""
    prefix = tmp_path / "case"
    mask = tmp_path / "case.nii.gz"
    mask.write_bytes(b"previous")
    labels = np.zeros((2, 3, 4), dtype=np.uint16)
    labels[0, 0, 0] = invalid
    with pytest.raises(ContractError, match=r"Unmapped output label.*2"):
        export_prediction(
            RestoredPrediction(labels, None),
            {"spacing": (1, 1, 1), "nibabel_stuff": {"original_affine": np.eye(4)}},
            prefix, file_ending=".nii.gz", image_reader_writer="NibabelIO", overwrite=True,
            completion_identity=identity,
        )
    assert mask.read_bytes() == b"previous"
    assert not prefix.with_suffix(".complete.json").exists()


def test_completion_check_tolerates_output_removed_during_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An output that disappears between the existence and stat checks is incomplete."""
    from nnunet_mlx.prediction import export

    prefix = tmp_path / "case"
    files = export_prediction(
        RestoredPrediction(np.zeros((2, 3, 4), dtype=np.uint16), None),
        {"spacing": (1, 1, 1), "nibabel_stuff": {"original_affine": np.eye(4)}},
        prefix, file_ending=".nii.gz", image_reader_writer="NibabelIO", overwrite=False,
    )
    assert export.prediction_is_complete(prefix, files, {})
    stat = export.file_signature

    def remove_before_stat(path: Path) -> list[int]:
        path.unlink()
        return stat(path)

    monkeypatch.setattr(export, "file_signature", remove_before_stat)
    assert not export.prediction_is_complete(prefix, files, {})


def test_cascade_normalization_preserves_foreground_and_caller_array() -> None:
    """Normalize over crop labels >= 0, including foreground outside image support."""
    size, column = 4, 2
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    plans = replace(plans, transpose_forward=(0, 1, 2), transpose_backward=(0, 1, 2),
                    configuration=replace(
        plans.configuration, normalization_schemes=("ZScoreNormalization",),
        use_mask_for_norm=(True,),
    ))
    outside = (0, 0, 0, column)
    image = np.arange(size**3, dtype=np.float32).reshape(1, size, size, size)
    image[outside] = 0
    previous = np.ones(image.shape, dtype=np.int32)
    previous[outside] = 0
    before = previous.copy()
    population = image[previous > 0]
    expected = np.zeros_like(image)
    expected[previous > 0] = (population - population.mean()) / population.std()
    for _ in range(2):
        actual = preprocess_raw_case(
            image, {"spacing": (1, 1, 1)}, plans, segmentation_previous_stage=previous,
        )
        np.testing.assert_allclose(
            actual.data, expected, rtol=1e-6, atol=1e-7,
        )
        np.testing.assert_array_equal(previous, before)


@pytest.mark.parametrize(
    ("shape", "order", "padded", "masked", "strided", "connected"),
    [
        ((3, 4, 5), (0, 1, 2), False, False, False, False),
        ((5, 3, 6), (1, 2, 0), True, True, True, True),
        ((3, 4, 5), (2, 0, 1), True, False, True, False),
        ((5, 3, 6), (2, 1, 0), False, True, False, True),
    ],
)
def test_raw_normalization_preserves_crop_and_input_ownership(
    shape: tuple[int, int, int], order: tuple[int, int, int], padded: bool, masked: bool,
    strided: bool, connected: bool,
) -> None:
    """Use the configured normalization population and keep borrowed voxels intact."""
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    forward = (order[0], order[1], order[2])
    plans = replace(
        plans, transpose_forward=forward,
        transpose_backward=(forward.index(0), forward.index(1), forward.index(2)),
        configuration=replace(
            plans.configuration, normalization_schemes=("ZScoreNormalization",) * 2,
            use_mask_for_norm=(masked, False),
        ),
    )
    ramp = np.arange(1, np.prod(shape) + 1, dtype=np.float32).reshape(shape)
    cropped = np.stack((ramp, ramp * 2))
    cropped[:, 0, 1, 0] = 0
    cropped[:, 1, 1, 1] = 0
    if connected:
        cropped[:, 1, 1, 0] = 0
    cropped[0, 0, 0, 0] = 0
    cropped[1, -1, -1, -1] = 0
    offset = int(padded)
    data = np.pad(cropped, ((0, 0), (offset, offset), (0, offset), (offset, 0)))
    if strided:
        data = data[..., ::-1].copy()[..., ::-1]
        data.setflags(write=False)
    before = data.copy()

    expected = np.ascontiguousarray(cropped.transpose((0, *(index + 1 for index in forward))))
    populated = np.ones(shape, dtype=bool)
    populated[0, 1, 0] = False
    if connected:
        populated[1, 1, :2] = False
    filled_mask = populated.transpose(forward)
    for channel, use_mask in enumerate((masked, False)):
        image = expected[channel]
        values = image[filled_mask] if use_mask else image.reshape(-1)
        mean, deviation = float(values.mean()), float(values.std())
        values -= mean
        values /= max(deviation, 1e-8)
        if use_mask:
            image[filled_mask] = values
    actual = preprocess_raw_case(data, {"spacing": (1, 1, 1)}, plans)
    raw_box = tuple((start, start + size) for start, size in zip(
        (offset, 0, offset), shape, strict=True,
    ))
    assert actual.geometry.bounding_box == tuple(raw_box[axis] for axis in forward)
    np.testing.assert_array_equal(actual.data.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(data.view(np.uint32), before.view(np.uint32))
    assert not np.shares_memory(actual.data, data)


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    label=st.one_of(st.integers(0, (1 << 31) - 1), st.integers(1 << 31, (1 << 64) - 1)),
    shape=st.tuples(*(st.integers(2, 5) for _ in range(3))),
)
@example(label=(1 << 24) + 1, shape=(2, 3, 4))
@example(label=(1 << 31) - 1, shape=(3, 2, 5))
@example(label=1 << 31, shape=(2, 3, 4))
def test_cascade_admits_uint64_labels_only_within_int32_range(
    label: int, shape: tuple[int, int, int],
) -> None:
    """Keep exact cascade labels through the forward transpose and int32 conversion."""
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    data = np.ones((1, *shape), dtype=np.float32)
    previous = np.zeros(data.shape, dtype=np.uint64)
    previous[0, 0, 0, -1] = label
    properties = {"spacing": (1, 1, 1)}
    if label > np.iinfo(np.int32).max:
        with pytest.raises(ContractError, match="fit in int32"):
            preprocess_raw_case(data, properties, plans, segmentation_previous_stage=previous)
    else:
        result = preprocess_raw_case(data, properties, plans, segmentation_previous_stage=previous)
        assert result.previous_stage is not None
        np.testing.assert_array_equal(
            result.previous_stage, np.moveaxis(previous, -1, 1).astype(np.int32), strict=True,
        )


@pytest.mark.parametrize("spec_name", ["plain", "residual"])
def test_unqualified_topologies_are_rejected(
    tiny_spec: PlainConvUNetSpec, tiny_residual_spec: ResidualEncoderUNetSpec,
    spec_name: str,
) -> None:
    """Reject settings whose fused/padded implementation differs from upstream."""
    spec = tiny_spec if spec_name == "plain" else tiny_residual_spec
    with pytest.raises(ContractError, match="positive odd convolution kernels"):
        replace(spec, kernel_sizes=((2, 3, 3), *spec.kernel_sizes[1:]))
    for slope in (-0.01, 1.01):
        with pytest.raises(ContractError, match="negative_slope"):
            replace(spec, leaky_slope=slope)


def test_unknown_spline_option_is_rejected() -> None:
    """A misspelled interpolation option must not silently select another algorithm."""
    with pytest.raises(ContractError, match="unsupported spline kwargs"):
        ResamplingContract.from_configuration(
            {"resampling_fn_data": "resample_data_or_seg_to_shape",
             "resampling_fn_data_kwargs": {"is_seg": False, "order": 1, "order_z": 0,
                                           "force_separate_z_typo": True}},
            field="resampling_fn_data", expected_is_seg=False,
        )


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_ensemble_rejects_different_probability_orientations(axis: int) -> None:
    """Reject different reader grids even when the contributing images have one affine."""
    with TemporaryDirectory() as directory:
        _check_ensemble_reader_geometry(Path(directory), axis, 2.0)


def _check_ensemble_reader_geometry(tmp_path: Path, axis: int, spacing: float) -> None:
    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.storage.imageio import read_images

    nib = import_module("nibabel")
    original = np.eye(4)
    original[axis, axis] = -spacing
    image = np.zeros((4, 2, 2), dtype=np.float32)
    image[0] = 1
    source = tmp_path / "input.nii.gz"
    nib.save(nib.Nifti1Image(image, original), source)
    files: list[Path] = []
    for reader in ("NibabelIO", "NibabelIOWithReorient"):
        data, properties = read_images(reader, [source])
        foreground = data[0] > 0
        result = export_prediction(
            RestoredPrediction(foreground.astype(np.uint16),
                               np.stack((~foreground, foreground)).astype(np.float32)),
            properties, tmp_path / reader, file_ending=".nii.gz", image_reader_writer=reader,
            overwrite=False,
        )
        assert result.probabilities is not None
        files.append(result.probabilities)
    with pytest.raises(ContractError, match="different original grid reader_affine"):
        merge_probability_files(
            files, tmp_path / "merged", file_ending=".nii.gz", image_reader_writer="NibabelIO",
            semantics=parse_dataset_label_semantics({"labels": {"background": 0, "lesion": 1}}),
            overwrite=False, save_probabilities=False,
        )
    assert not (tmp_path / "merged.nii.gz").exists()


@pytest.mark.parametrize("suffix", (".nii.gz", ".npz", ".pkl", ".complete.json"))
def test_publication_race_preserves_competitor_and_rolls_back_owned_files(
    suffix: str,
) -> None:
    """A no-clobber failure partway through a generation removes only our own links."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        _check_competing_publication(
            Path(directory), monkeypatch, suffix, b"competing probabilities",
        )


def test_export_without_hard_links_keeps_outputs_and_receipts(exfat_volume: Path) -> None:
    """exFAT publication still refuses existing files, rolls back and records a valid receipt."""
    prediction = RestoredPrediction(
        np.ones((2, 3, 4), dtype=np.uint16), np.ones((1, 2, 3, 4), dtype=np.float32),
    )
    prefix = exfat_volume / "case"

    def export(*, overwrite: bool) -> ExportedFiles:
        return export_prediction(
            prediction,
            {"spacing": (1, 1, 1), "nibabel_stuff": {"original_affine": np.eye(4)}},
            prefix, file_ending=".nii.gz", image_reader_writer="NibabelIO",
            overwrite=overwrite, completion_identity={"case": 1},
        )

    files = export(overwrite=False)
    assert prediction_is_complete(prefix, files, {"case": 1})
    with pytest.raises(ContractError, match="already exist"):
        export(overwrite=False)

    staged = exfat_volume / "staged"
    staged.mkdir()
    pairs: list[tuple[Path, Path]] = []
    for name in ("first", "second"):
        (staged / name).write_bytes(b"new")
        pairs.append((staged / name, exfat_volume / name))
    pairs[1][1].write_bytes(b"competitor")
    with pytest.raises(ContractError, match="cannot publish output"):
        publish_files(pairs, overwrite=False, name="output")
    assert not pairs[0][1].exists()
    assert pairs[1][1].read_bytes() == b"competitor"


def _check_competing_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, contents: bytes,
) -> None:
    import os

    target = tmp_path / f"case{suffix}"
    link = os.link

    def competing_link(source: Path, destination: Path, *, follow_symlinks: bool = True) -> None:
        if destination == target:
            target.write_bytes(contents)
        link(source, destination, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(ContractError):
        export_prediction(
            RestoredPrediction(np.zeros((2, 3, 4), dtype=np.uint16),
                               np.ones((1, 2, 3, 4), dtype=np.float32)),
            {"spacing": (1, 1, 1), "nibabel_stuff": {"original_affine": np.eye(4)}},
            tmp_path / "case", file_ending=".nii.gz", image_reader_writer="NibabelIO",
            overwrite=False,
        )
    assert target.read_bytes() == contents
    assert list(tmp_path.iterdir()) == [target]


def test_label_only_export_preserves_existing_sidecars_without_overwrite(tmp_path: Path) -> None:
    """Every member of an existing generation is protected by overwrite=False."""
    for suffix in (".npz", ".pkl"):
        (tmp_path / f"case{suffix}").write_bytes(b"previous generation")
    with pytest.raises(ContractError):
        export_prediction(
            RestoredPrediction(np.zeros((2, 3, 4), dtype=np.uint16), None),
            {"spacing": (1, 1, 1), "nibabel_stuff": {"original_affine": np.eye(4)}},
            tmp_path / "case", file_ending=".nii.gz", image_reader_writer="NibabelIO",
            overwrite=False,
        )
    assert not (tmp_path / "case.nii.gz").exists()
    for suffix in (".npz", ".pkl"):
        assert (tmp_path / f"case{suffix}").read_bytes() == b"previous generation"


@pytest.mark.parametrize("label", [2, 2**100], ids=["gap", "huge"])
def test_sparse_label_metadata_is_rejected_without_expanding_its_range(label: int) -> None:
    """Malformed dataset labels must be rejected without label-value-sized allocations."""
    from nnunet_mlx.data.labels import parse_dataset_label_semantics

    with pytest.raises(ContractError, match="consecutive"):
        parse_dataset_label_semantics({"labels": {"background": 0, "foreground": label}})


def test_load_probabilities_rejects_corrupt_truncated_and_malformed_archives(
    tmp_path: Path,
) -> None:
    """Reject corrupt archives, missing payloads, unsupported dtypes, and empty shapes."""
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a zip archive")
    with pytest.raises(ContractError, match="unreadable"):
        average_probability_files((corrupt,))

    missing = tmp_path / "missing.npz"
    np.savez_compressed(missing, other=np.ones((2, 2, 2), dtype=np.float32))
    with pytest.raises(ContractError, match="lacks 'probabilities'"):
        average_probability_files((missing,))

    truncated = tmp_path / "truncated.npz"
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f4", "fortran_order": False, "shape": (2, 2000, 2000, 2000)},
    )
    with ZipFile(truncated, "w") as archive:
        archive.writestr("probabilities.npy", header.getvalue())
    with pytest.raises(ContractError, match="payload length"):
        average_probability_files((truncated,))

    for name, payload in (
        ("complex", np.ones((2, 2, 2), dtype=np.complex64)),
        ("rank2", np.ones((2, 4), dtype=np.float32)),
        ("rank5", np.ones((1, 2, 2, 2, 2), dtype=np.float32)),
        ("empty", np.ones((2, 0, 4), dtype=np.float32)),
    ):
        bad = tmp_path / f"{name}.npz"
        np.savez_compressed(bad, probabilities=payload)
        with pytest.raises(ContractError):
            average_probability_files((bad,))

    obj_path = tmp_path / "object.npz"
    obj_header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        obj_header, {"descr": "|O", "fortran_order": False, "shape": (2, 2, 2)},
    )
    with ZipFile(obj_path, "w") as archive:
        archive.writestr("probabilities.npy", obj_header.getvalue() + b"payload")
    with pytest.raises(ContractError, match="unsupported dtype"):
        average_probability_files((obj_path,))

    truncated = tmp_path / "truncated.npz"
    arr = np.ones((2, 2, 2), dtype=np.float32)
    npy_bytes = io.BytesIO()
    np.save(npy_bytes, arr, allow_pickle=False)
    with ZipFile(truncated, "w") as archive:
        archive.writestr("probabilities.npy", npy_bytes.getvalue()[:-4])
    with pytest.raises(ContractError, match="length does not match"):
        average_probability_files((truncated,))


@pytest.mark.parametrize("receipt_name", ["", ".", "..", "/", "\\", "../escape.json", "a/b.json"])
def test_probability_receipt_rejects_non_filename_paths(
    tmp_path: Path, receipt_name: str,
) -> None:
    """Reject traversal, empty, or separator strings in properties['completion_receipt']."""
    probs = tmp_path / "case.npz"
    np.savez_compressed(probs, probabilities=np.full((2, 2, 2), 0.5, dtype=np.float32))
    with probs.with_suffix(".pkl").open("wb") as handle:
        pickle.dump(
            {
                "spacing": (1.0, 1.0, 1.0),
                "nibabel_stuff": {"original_affine": np.eye(4)},
                "completion_receipt": receipt_name,
            },
            handle,
        )
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "lesion": 1}})
    with pytest.raises(ContractError, match="must be a file name"):
        merge_probability_files(
            (probs,),
            tmp_path / "merged",
            file_ending=".nii.gz",
            image_reader_writer="NibabelIO",
            semantics=semantics,
            overwrite=False,
            save_probabilities=False,
        )


def test_validate_ensemble_properties_checks_sitk_original_orientation() -> None:
    """Reject mismatched or partially missing SimpleITK original_orientation metadata."""
    base_sitk: dict[str, object] = {
        "spacing": (1.0, 1.0, 1.0),
        "origin": (0.0, 0.0, 0.0),
        "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    }
    first: dict[str, object] = {"sitk_stuff": {**base_sitk, "original_orientation": "LPS"}}
    second: dict[str, object] = {"sitk_stuff": {**base_sitk, "original_orientation": "RAS"}}
    missing: dict[str, object] = {"sitk_stuff": dict(base_sitk)}
    with pytest.raises(ContractError, match="different original_orientation"):
        validate_ensemble_properties((first, second))
    with pytest.raises(ContractError, match="different original_orientation"):
        validate_ensemble_properties((first, missing))
    validate_ensemble_properties((first, dict(first)))


def test_combine_fold_logits_validates_contract_and_preserves_caller_first_fold() -> None:
    """Validate accumulation and fold counts and avoid mutating float32 first-fold inputs."""
    from nnunet_mlx.prediction.inference import combine_fold_logits

    with pytest.raises(ContractError, match="unsupported sliding-window accumulation"):
        combine_fold_logits((np.ones((2, 2, 2), dtype=np.float32),), count=1, accumulation="bad")
    with pytest.raises(ContractError, match="fewer folds"):
        combine_fold_logits((), count=1)
    with pytest.raises(ContractError, match="more folds"):
        combine_fold_logits(
            (np.ones((2, 2, 2), dtype=np.float32), np.ones((2, 2, 2), dtype=np.float32)),
            count=1,
        )
    with pytest.raises(ContractError, match="fewer folds"):
        combine_fold_logits((np.ones((2, 2, 2), dtype=np.float32),), count=2)
    with pytest.raises(ContractError, match="more folds"):
        combine_fold_logits((np.ones((2, 2, 2), dtype=np.float32) for _ in range(3)), count=2)

    first = np.ones((2, 2, 2), dtype=np.float32)
    first.setflags(write=False)
    second = np.full((2, 2, 2), 3.0, dtype=np.float32)
    averaged = combine_fold_logits((first, second), count=2, accumulation="float32")
    np.testing.assert_array_equal(first, np.ones((2, 2, 2), dtype=np.float32))
    np.testing.assert_array_equal(averaged, np.full((2, 2, 2), 2.0, dtype=np.float32))


def test_host_score_decoders_and_restorer_reject_complex_and_zero_axis_arrays() -> None:
    """Reject complex dtypes and zero-sized axes before reductions or resampling."""
    from nnunet_mlx.prediction.inference import (
        logits_to_probabilities,
        probabilities_to_segmentation,
    )
    from nnunet_mlx.prediction.restore import (
        resample_class_logits_argmax_parallel,
        separate_plane_argmax,
    )

    contract = ResamplingContract("resample_data_or_seg_to_shape", 1, 0, False)
    for bad in (
        np.ones((2, 2, 2), dtype=np.complex64),
        np.ones((2, 0, 2), dtype=np.float32),
        np.ones((0, 2, 2), dtype=np.float32),
    ):
        with pytest.raises(ContractError):
            logits_to_probabilities(bad, has_regions=False)
        with pytest.raises(ContractError):
            probabilities_to_segmentation(bad, regions_class_order=None)
    for bad_4d in (
        np.ones((2, 2, 2, 2), dtype=np.complex64),
        np.ones((2, 0, 2, 2), dtype=np.float32),
    ):
        with pytest.raises(ContractError):
            resample_class_logits_argmax_parallel(
                bad_4d, (2, 2, 2), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), contract,
            )
        with pytest.raises(ContractError):
            separate_plane_argmax(bad_4d, (2, 2, 2), 0, order=1)


def test_postprocessing_rejects_aliases_dirs_and_stages_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protect inputs, TIFF sidecars, dirs, same-dir folder calls, and concurrent writers."""
    from nnunet_mlx.prediction.postprocessing import (
        PostprocessingStep,
        apply_postprocessing_to_file,
        apply_postprocessing_to_folder,
    )
    from nnunet_mlx.storage.imageio import read_exported_segmentation, write_segmentation

    steps = (PostprocessingStep((1,), 0),)
    labels = np.zeros((2, 3, 4), dtype=np.uint16)
    labels[0, 0, :2] = 1
    labels[1, 2, 3] = 1

    # Folder checks: same dir (direct + symlink), file at destination, case-folded file_ending.
    in_dir = tmp_path / "in-dir"
    in_dir.mkdir()
    write_segmentation(
        "NibabelIO",
        labels,
        in_dir / "case_0.NII.GZ",
        {"spacing": (1.0, 1.0, 1.0), "nibabel_stuff": {"original_affine": np.eye(4)}},
        overwrite=False,
    )
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(in_dir, target_is_directory=True)
    for same_dir in (in_dir, sym_dir):
        with pytest.raises(ContractError, match="in place requires overwrite"):
            apply_postprocessing_to_folder(
                "NibabelIO", in_dir, same_dir, steps, file_ending=".nii.gz",
            )
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("file")
    with pytest.raises(ContractError, match="not a directory"):
        apply_postprocessing_to_folder(
            "NibabelIO", in_dir, not_a_dir, steps, file_ending=".nii.gz",
        )
    out_dir = tmp_path / "out-dir"
    written = apply_postprocessing_to_folder(
        "NibabelIO", in_dir, out_dir, steps, file_ending=".nii.gz",
    )
    assert [path.name for path in written] == ["case_0.NII.GZ"]
    separate = read_exported_segmentation("NibabelIO", written[0])[0]
    assert np.count_nonzero(separate) == 2
    apply_postprocessing_to_folder(
        "NibabelIO", in_dir, in_dir, steps, file_ending=".nii.gz", overwrite=True,
    )
    in_place = read_exported_segmentation("NibabelIO", in_dir / "case_0.NII.GZ")[0]
    np.testing.assert_array_equal(in_place, separate)

    # File checks: TIFF input/sidecar aliases, existing dirs, and atomic staging/rollback.
    tiff_dir = tmp_path / "tiff"
    tiff_dir.mkdir()
    tiff_in = tiff_dir / "scan.tif"
    write_segmentation(
        "Tiff3DIO", labels, tiff_in, {"spacing": (1.0, 2.0, 3.0)}, overwrite=False,
    )
    tiff_sidecar = tiff_in.with_suffix(".json")
    with pytest.raises(ContractError, match="must differ"):
        apply_postprocessing_to_file("Tiff3DIO", tiff_in, tiff_in, steps)
    for alias in (tiff_dir / "scan.tiff", tiff_sidecar):
        with pytest.raises(ContractError, match="must differ"):
            apply_postprocessing_to_file("Tiff3DIO", tiff_in, alias, steps, overwrite=True)
    hardlink = tiff_dir / "hardlink.tif"
    hardlink.hardlink_to(tiff_in)
    with pytest.raises(ContractError, match="must differ"):
        apply_postprocessing_to_file("Tiff3DIO", tiff_in, hardlink, steps, overwrite=True)
    sidecar_link = tiff_dir / "linked.json"
    sidecar_link.symlink_to(tiff_sidecar)
    with pytest.raises(ContractError, match="must differ"):
        apply_postprocessing_to_file(
            "Tiff3DIO", tiff_in, tiff_dir / "linked.tif", steps, overwrite=True,
        )

    out_is_dir = tmp_path / "dir_seg.tif"
    out_is_dir.mkdir()
    with pytest.raises(ContractError, match="cannot replace directories"):
        apply_postprocessing_to_file("Tiff3DIO", tiff_in, out_is_dir, steps, overwrite=True)
    sidecar_is_dir = tmp_path / "sidecar_dir.json"
    sidecar_is_dir.mkdir()
    with pytest.raises(ContractError, match="cannot replace directories"):
        apply_postprocessing_to_file(
            "Tiff3DIO", tiff_in, tmp_path / "sidecar_dir.tif", steps, overwrite=True,
        )

    # Concurrent writer during overwrite=False rolls back staged TIFF + leaves competitor intact.
    raced_out = tmp_path / "raced.tif"
    raced_json = raced_out.with_suffix(".json")
    real_link = os.link

    def competing_link(src: Path, dst: Path, *, follow_symlinks: bool = True) -> None:
        if dst == raced_json:
            raced_json.write_bytes(b"competitor")
        real_link(src, dst, follow_symlinks=follow_symlinks)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "link", competing_link)
        with pytest.raises(ContractError, match="cannot publish"):
            apply_postprocessing_to_file("Tiff3DIO", tiff_in, raced_out, steps, overwrite=False)
    assert not raced_out.exists()
    assert raced_json.read_bytes() == b"competitor"

    # overwrite=True atomically replaces both TIFF and JSON via sibling staging.
    apply_postprocessing_to_file("Tiff3DIO", tiff_in, raced_out, steps, overwrite=True)
    assert raced_out.is_file() and raced_json.is_file()
    assert list(tmp_path.glob(".raced.tif.*")) == []


class _StubModel:
    """Host-only PredictionModel stub for pipeline preflight contract tests."""

    def __init__(self, spec: PlainConvUNetSpec) -> None:
        self.spec = spec
        self.training = False

    def __call__(self, values: array) -> array:
        raise AssertionError("pipeline preflight tests must not execute inference")


def test_predictor_rejects_misaligned_tiles(tiny_spec: PlainConvUNetSpec) -> None:
    from nnunet_mlx.prediction.inference import ArrayPredictor

    spec = replace(
        tiny_spec, features=(4, 8, 16), kernel_sizes=((3, 3, 3),) * 3,
        strides=((1, 1, 1), (1, 2, 2), (2, 2, 2)), encoder_convs=(2, 2, 2), decoder_convs=(2, 2),
    )
    model = _StubModel(spec)
    with pytest.raises(ContractError, match="divisible"):
        ArrayPredictor([model], patch_size=(10, 18, 14), num_outputs=3)
    predictor = ArrayPredictor([model], patch_size=(10, 16, 12), num_outputs=3)
    assert predictor.patch_size == (10, 16, 12)


def test_all_zero_case_preserves_the_full_grid_with_masked_normalization() -> None:
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    plans = replace(plans, configuration=replace(
        plans.configuration, normalization_schemes=("ZScoreNormalization",),
        use_mask_for_norm=(True,),
    ))
    data = np.zeros((1, 3, 4, 5), dtype=np.float32)
    case = preprocess_raw_case(data, {"spacing": (1, 1, 1)}, plans)
    assert case.geometry.bounding_box == ((0, 5), (0, 3), (0, 4))
    np.testing.assert_array_equal(case.data, np.zeros((1, 5, 3, 4), dtype=np.float32))


def _tiff_cascade_predictor(folder: Path, spec: PlainConvUNetSpec) -> ModelFolderPredictor:
    """Build a cascade predictor over TIFF files whose model must never run."""
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    plans = replace(
        plans,
        image_reader_writer="Tiff3DIO",
        configuration=replace(plans.configuration, previous_stage_name="3d_lowres"),
    )
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "lesion": 1}})
    bundle = ModelBundle(
        folder=folder,
        plans=plans,
        dataset_json={"labels": {"background": 0, "lesion": 1}, "file_ending": ".tif"},
        semantics=semantics,
        models=(_StubModel(spec),),
        folds=(0,),
        checkpoints=(CheckpointProvenance(0, "checkpoint_final", [1, 1]),),
        mirroring_axes=(),
        file_ending=".tif",
        image_channels=1,
        input_channels=1,
        image_reader_writer="Tiff3DIO",
    )
    return ModelFolderPredictor(bundle, compile_models=False)


def test_folder_prediction_rejects_colliding_outputs(
    tmp_path: Path, tiny_spec: PlainConvUNetSpec, case_sensitive_volume: Path,
) -> None:
    """Two cases cannot share an output, and no case can replace another case's image."""
    predictor = _tiff_cascade_predictor(tmp_path, tiny_spec)
    cased = case_sensitive_volume / "cased-inputs"
    cased.mkdir()
    for name in ("Case_0000.tif", "case_0000.tif"):
        (cased / name).write_bytes(b"image")
    for part in (0, 1):
        with pytest.raises(ContractError, match="'Case' and 'case' would write the same file"):
            predictor.predict_folder(cased, tmp_path / "out", num_parts=2, part_id=part)

    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.mkdir()
    outputs.mkdir()
    for name in ("scan_0000.tif", "scan_0000_0000.tif"):
        (inputs / name).write_bytes(b"image")
    (outputs / "scan_0000.tif").hardlink_to(inputs / "scan_0000.tif")
    with pytest.raises(ContractError, match="would replace an input image"):
        predictor.predict_folder(inputs, outputs, overwrite=True)


def test_pipeline_protects_tiff_sidecars_logits_dirs_and_previous_stage_casing(
    tmp_path: Path, tiny_spec: PlainConvUNetSpec, monkeypatch: pytest.MonkeyPatch,
    case_sensitive_volume: Path,
) -> None:
    """Protect TIFF sidecars, reject logits dirs, and match cascade files by exact case name."""
    from nnunet_mlx.prediction import pipeline as pipeline_module

    predictor = _tiff_cascade_predictor(tmp_path, tiny_spec)
    image = tmp_path / "scan_0000.tif"
    image_sidecar = tmp_path / "scan.json"
    previous = tmp_path / "prev.tif"
    previous_sidecar = tmp_path / "prev.json"
    for path in (image, image_sidecar, previous, previous_sidecar):
        path.write_bytes(b"source")

    # Tiff3DIO output sidecar (scan.json / prev.json) must not overwrite input/cascade sidecar.
    for prefix in (tmp_path / "scan", tmp_path / "prev"):
        with pytest.raises(ContractError, match="must differ from every input"):
            predictor.predict_case(
                [image], prefix, previous_stage_file=previous, overwrite=True,
            )

    # logits_file overlapping a sidecar or pointing to a directory must fail before inference.
    for logits_target in (image_sidecar, previous_sidecar):
        with pytest.raises(ContractError, match="overlaps"):
            predictor.predict_case(
                [image],
                tmp_path / "safe_out",
                previous_stage_file=previous,
                logits_file=logits_target,
                overwrite=True,
            )
    logits_dir = tmp_path / "logits_dir"
    logits_dir.mkdir()
    with pytest.raises(ContractError, match="is a directory"):
        predictor.predict_case(
            [image],
            tmp_path / "safe_out",
            previous_stage_file=previous,
            logits_file=logits_dir,
            overwrite=True,
        )

    # The previous-stage case name must match exactly; its file ending can be upper case.
    in_folder = tmp_path / "folder-in"
    out_folder = tmp_path / "folder-out"
    prev_folder = tmp_path / "folder-prev"
    in_folder.mkdir()
    prev_folder.mkdir()
    (in_folder / "case_01_0000.tif").write_bytes(b"img")
    other_patient = prev_folder / "CASE_01.tif"
    other_patient.write_bytes(b"prev")
    with pytest.raises(ContractError, match=r"case_01\.tif is missing"):
        predictor.predict_folder(in_folder, out_folder, previous_stage_folder=prev_folder)
    other_patient.unlink()
    upper_prev = prev_folder / "case_01.TIF"
    upper_prev.write_bytes(b"prev")

    seen_previous: list[Path | None] = []

    class _StopAfterPrepare(RuntimeError):
        pass

    def capture_prepare(
        image_files: object,
        *,
        previous_stage_file: Path | None,
        **_kwargs: object,
    ) -> object:
        seen_previous.append(previous_stage_file)
        raise _StopAfterPrepare()

    monkeypatch.setattr(pipeline_module, "prepare_prediction_input", capture_prepare)
    with pytest.raises(_StopAfterPrepare):
        predictor.predict_folder(in_folder, out_folder, previous_stage_folder=prev_folder)
    assert seen_previous == [upper_prev]

    both_endings = case_sensitive_volume / "previous-stage"
    both_endings.mkdir()
    for name in ("case_01.tif", "case_01.TIF"):
        (both_endings / name).write_bytes(b"prev")
    with pytest.raises(ContractError, match="ambiguous previous-stage file"):
        predictor.predict_folder(in_folder, out_folder, previous_stage_folder=both_endings)


def test_checked_case_publishes_only_after_validation(
    tmp_path: Path, tiny_spec: PlainConvUNetSpec, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the NIfTI path and generation receipt without a GPU."""
    from nnunet_mlx.prediction import nifti
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

    nib = import_module("nibabel")
    plans, dataset = raw_inference_fixture()
    bundle = ModelBundle(
        folder=tmp_path, plans=PlansContract.from_payload(plans, configuration="3d_fullres"),
        dataset_json=dataset, semantics=parse_dataset_label_semantics(dataset),
        models=(_StubModel(tiny_spec),), folds=(0,), checkpoints=(), mirroring_axes=(),
        file_ending=".nii.gz", image_channels=1, input_channels=1,
        image_reader_writer="SimpleITKIO",
    )
    runner = ModelFolderPredictor(bundle)
    source, prefix = tmp_path / "ct.nii.gz", tmp_path / "mask"
    generation = ExportedFiles(tmp_path / "mask.nii.gz")
    nib.save(nib.Nifti1Image(np.ones((3, 4, 5), dtype=np.float32), np.eye(4)), source)
    calls = 0

    def infer(*args: object, **kwargs: object) -> tuple[RestoredPrediction, float]:
        nonlocal calls
        calls += 1
        return RestoredPrediction(np.ones((5, 4, 3), dtype=np.uint16), None), 0.0

    monkeypatch.setattr(nifti, "infer_prediction", infer)

    class Adapter:
        __name__ = "checked_example"
        TENSORS: Mapping[str, object] = {}
        reject = False
        repeat = False

        def predict_case(
            self, path: Path, staged: Path, predict: Callable[[Nifti1Image], Nifti1Image],
        ) -> tuple[tuple[int, ...], str]:
            labels = predict(nib.load(path))
            if self.repeat:
                predict(nib.load(path))
            nib.save(labels, staged)
            if self.reject:
                raise ContractError("invalid labels")
            return tuple(labels.shape), np.dtype(labels.get_data_dtype()).name

    adapter = Adapter()
    result, shape, dtype = runner.predict_checked_case(
        source, prefix, generation, adapter, overwrite=False,
    )
    assert calls == 1 and shape == (3, 4, 5) and dtype == "uint8"
    assert result.metrics is not None and result.metrics.tile_count == 1
    paths = (generation.segmentation, tmp_path / "mask.complete.json")
    before = [path.read_bytes() for path in paths]

    adapter.reject = True
    with pytest.raises(ContractError, match="invalid labels"):
        runner.predict_checked_case(source, prefix, generation, adapter, overwrite=True)
    assert [path.read_bytes() for path in paths] == before
    assert not list(tmp_path.glob(".mask.*"))
    adapter.repeat = True
    with pytest.raises(ContractError, match="only once"):
        runner.predict_checked_case(source, prefix, generation, adapter, overwrite=True)
    assert calls == 3 and [path.read_bytes() for path in paths] == before

    def fail_restoration(*args: object, **kwargs: object) -> None:
        raise ValueError("restoration failed")

    class FallbackAdapter(Adapter):
        def predict_case(
            self, path: Path, staged: Path, predict: Callable[[Nifti1Image], Nifti1Image],
        ) -> tuple[tuple[int, ...], str]:
            with pytest.raises(ValueError, match="restoration failed"):
                predict(nib.load(path))
            nib.save(nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.uint8), np.eye(4)), staged)
            return (3, 4, 5), "uint8"

    monkeypatch.setattr(nifti, "restore_inference", fail_restoration)
    with pytest.raises(ContractError, match="did not produce a prediction"):
        runner.predict_checked_case(source, prefix, generation, FallbackAdapter(), overwrite=True)
    assert calls == 4 and [path.read_bytes() for path in paths] == before
    assert not list(tmp_path.glob(".mask.*"))


def test_checkpoint_metadata_loads_with_and_without_older_fields(tmp_path: Path) -> None:
    """Published checkpoints carry a schema tag; older full ones also hold optimizer state."""
    from nnunet_mlx.storage.checkpoint import (
        CheckpointIdentity,
        InferenceCheckpointState,
        read_inference_checkpoint_state,
    )

    state = InferenceCheckpointState(
        CheckpointIdentity("nnUNetTrainer", "3d_fullres", 0), 7, 3, (0, 2), ("source_key",),
    )
    payload = state.to_payload()
    for name in ("weights.safetensors", "state.json"):
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    assert read_inference_checkpoint_state(tmp_path) == state
    payload["schema_version"] = "nnunet-mlx.inference-checkpoint.v2"
    (tmp_path / "state.json").write_text(json.dumps(payload), encoding="utf-8")
    assert read_inference_checkpoint_state(tmp_path) == state

    for name in ("optimizer.safetensors", "rng.safetensors"):
        (tmp_path / name).touch()
    with pytest.raises(ContractError, match="file set mismatch"):
        read_inference_checkpoint_state(tmp_path)

    del payload["dropped_source_keys"]
    payload |= {"schema_version": "nnunet-mlx.checkpoint.v2", "optimizer_config": {}}
    (tmp_path / "state.json").write_text(json.dumps(payload), encoding="utf-8")
    full = read_inference_checkpoint_state(tmp_path)
    assert full.identity == state.identity
    assert full.current_epoch == 7
    assert full.inference_allowed_mirroring_axes == (0, 2)
