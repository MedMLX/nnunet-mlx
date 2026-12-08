"""Regression checks for model metadata, cascade ownership and output generations."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from weakref import ReferenceType, ref

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from nnunet_reference.oracle.fixtures import raw_inference_fixture
from numpy.lib.npyio import NpzFile

from nnunet_mlx.data.preprocessing import preprocess_raw_case
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec
from nnunet_mlx.named_models import siam
from nnunet_mlx.plans import PlansContract, ResamplingContract
from nnunet_mlx.prediction.ensembling import average_probability_files, merge_probability_files
from nnunet_mlx.prediction.export import RestoredPrediction, export_prediction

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
    read = NpzFile.__getitem__

    def observe(archive: NpzFile, key: str) -> npt.NDArray[np.float32]:
        if len(references) > 1:
            assert references[-1]() is None
        volume = cast("npt.NDArray[np.float32]", read(archive, key))
        references.append(ref(volume))
        return volume

    shape = (2, 3, width)
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        paths = [Path(directory) / f"input-{index}.npz" for index in range(len(values))]
        for path, value in zip(paths, values, strict=True):
            np.savez_compressed(path, probabilities=np.full(shape, value, dtype=np.float32))
        patch.setattr(NpzFile, "__getitem__", observe)
        result = average_probability_files(paths)

    expected = np.float32(values[0])
    for value in values[1:]:
        expected += np.float32(value)
    expected /= np.float32(len(values))
    np.testing.assert_array_equal(
        result.view(np.uint32), np.full(shape, expected).view(np.uint32), strict=True,
    )
    assert len(references) == len(paths)


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    alias=st.sampled_from(("same-path", "symlink", "hardlink", "linked-directory")),
    voxel_size=st.one_of(st.none(), st.floats(0.1, 9.9)),
)
@example(alias="linked-directory", voxel_size=None)
@example(alias="hardlink", voxel_size=1.4)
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


@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    shape=st.tuples(st.integers(1, 4), st.integers(2, 6), st.integers(2, 6)),
    classes=st.integers(2, 5), save_probabilities=st.booleans(),
)
@example(shape=(2, 3, 4), classes=3, save_probabilities=True)
def test_host_export_without_mlx_distribution_records_absent_version(
    shape: tuple[int, int, int], classes: int, save_probabilities: bool,
) -> None:
    """Host-only publication works when the optional Metal runtime is not installed."""
    import json
    from importlib import metadata

    from nnunet_mlx.prediction.export import prediction_is_complete

    installed = metadata.distribution

    def without_mlx(package: str) -> metadata.Distribution:
        if package == "mlx":
            raise metadata.PackageNotFoundError(package)
        return installed(package)

    labels = np.resize(np.arange(classes, dtype=np.uint16), shape)[..., ::-1]
    probabilities = (np.arange(classes)[:, None, None, None] == labels).astype(np.float32)
    with pytest.MonkeyPatch.context() as monkeypatch, TemporaryDirectory() as directory:
        monkeypatch.setattr(metadata, "distribution", without_mlx)
        output = Path(directory) / "case"
        files = export_prediction(
            RestoredPrediction(labels, probabilities if save_probabilities else None),
            {"spacing": (1, 1, 1), "nibabel_stuff": {"original_affine": np.eye(4)}},
            output, file_ending=".nii.gz", image_reader_writer="NibabelIO", overwrite=False,
        )
        assert prediction_is_complete(output, files, {})
        receipt = json.loads(output.with_suffix(".complete.json").read_text())
        assert receipt["execution_provenance"]["mlx_distribution_version"] is None
        nibabel = import_module("nibabel")
        np.testing.assert_array_equal(nibabel.load(files.segmentation).dataobj, labels.T)
        if save_probabilities:
            assert files.probabilities is not None
            with np.load(files.probabilities, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["probabilities"], probabilities)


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


@settings(deadline=None)
@given(size=st.integers(3, 9), column=st.integers(1, 8))
def test_cascade_normalization_preserves_foreground_and_caller_array(
    size: int, column: int,
) -> None:
    """Normalize over crop labels >= 0, including foreground outside image support."""
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    plans = replace(plans, transpose_forward=(0, 1, 2), transpose_backward=(0, 1, 2),
                    configuration=replace(
        plans.configuration, normalization_schemes=("ZScoreNormalization",),
        use_mask_for_norm=(True,),
    ))
    outside = (0, 0, 0, min(column, size - 1))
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


@settings(deadline=None)
@given(
    shape=st.tuples(*(st.integers(3, 6) for _ in range(3))),
    order=st.permutations((0, 1, 2)),
    padded=st.booleans(), masked=st.booleans(), strided=st.booleans(), connected=st.booleans(),
)
def test_raw_normalization_preserves_crop_and_input_ownership(
    shape: tuple[int, int, int], order: list[int], padded: bool, masked: bool, strided: bool,
    connected: bool,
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
@given(
    kernel=st.integers(1, 8).map(lambda width: 2 * width),
    slope=st.one_of(st.floats(-2.0, -0.01), st.floats(1.01, 3.0)),
)
def test_unqualified_topologies_are_rejected(
    tiny_spec: PlainConvUNetSpec, tiny_residual_spec: ResidualEncoderUNetSpec,
    spec_name: str, kernel: int, slope: float,
) -> None:
    """Reject settings whose fused/padded implementation differs from upstream."""
    spec = tiny_spec if spec_name == "plain" else tiny_residual_spec
    with pytest.raises(ContractError, match="positive odd convolution kernels"):
        replace(spec, kernel_sizes=((kernel, 3, 3), *spec.kernel_sizes[1:]))
    with pytest.raises(ContractError, match="negative_slope"):
        replace(spec, leaky_slope=slope)


@given(suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=6))
def test_unknown_spline_option_is_rejected(suffix: str) -> None:
    """A misspelled interpolation option must not silently select another algorithm."""
    with pytest.raises(ContractError, match="unsupported spline kwargs"):
        ResamplingContract.from_configuration(
            {"resampling_fn_data": "resample_data_or_seg_to_shape",
             "resampling_fn_data_kwargs": {"is_seg": False, "order": 1, "order_z": 0,
                                           f"force_separate_z{suffix}": True}},
            field="resampling_fn_data", expected_is_seg=False,
        )


@settings(max_examples=9, deadline=None)
@given(axis=st.integers(0, 2), spacing=st.sampled_from((0.5, 1.0, 2.0)))
def test_ensemble_rejects_different_probability_orientations(axis: int, spacing: float) -> None:
    """Reject different reader grids even when the contributing images have one affine."""
    with TemporaryDirectory() as directory:
        _check_ensemble_reader_geometry(Path(directory), axis, spacing)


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


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    suffix=st.sampled_from((".nii.gz", ".npz", ".pkl", ".complete.json")),
    contents=st.binary(min_size=1, max_size=32),
)
@example(suffix=".npz", contents=b"competing probabilities")
def test_publication_race_preserves_competitor_and_rolls_back_owned_files(
    suffix: str, contents: bytes,
) -> None:
    """A no-clobber failure partway through a generation removes only our own links."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        _check_competing_publication(Path(directory), monkeypatch, suffix, contents)


def _check_competing_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, contents: bytes,
) -> None:
    import os

    target = tmp_path / f"case{suffix}"
    link = os.link

    def competing_link(source: Path, destination: Path) -> None:
        if destination == target:
            target.write_bytes(contents)
        link(source, destination)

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


@given(label=st.integers(min_value=2, max_value=2**128))
@example(label=2**63)
@example(label=2**100)
def test_sparse_label_metadata_is_rejected_without_expanding_its_range(label: int) -> None:
    """Malformed dataset labels must be rejected without label-value-sized allocations."""
    from nnunet_mlx.data.labels import parse_dataset_label_semantics

    with pytest.raises(ContractError, match="consecutive"):
        parse_dataset_label_semantics({"labels": {"background": 0, "foreground": label}})
