"""Image readers and segmentation writers compared with the pinned upstream I/O."""

from __future__ import annotations

import gzip
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.arrays import NumericArray

from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.export import RestoredPrediction, export_prediction
from nnunet_mlx.storage import imageio
from nnunet_mlx.storage.imageio import (
    image_reader_output_sidecar,
    read_exported_segmentation,
    read_images,
    write_segmentation,
)


@pytest.fixture(scope="module")
def real_ct() -> np.ndarray[tuple[int, ...], np.dtype[np.int16]]:
    """Read an HCC-TACE-Seg contrast CT crop; the input remains outside Git."""
    from nnunet_reference.real_cases import resolve_test_asset

    path = resolve_test_asset("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz")
    nibabel = import_module("nibabel")
    image = nibabel.load(path)
    return np.asarray(image.dataobj[200:206, 200:207, 40:48], dtype=np.int16)


def _write_image(
    path: Path,
    array: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    *,
    origin: tuple[float, float, float] = (7.0, 8.0, 9.0),
) -> None:
    """Write a real-image crop with controlled spatial geometry."""
    sitk = import_module("SimpleITK")
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.7, 0.8, 2.5))
    image.SetOrigin(origin)
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0))
    sitk.WriteImage(image, str(path))


def _write_compound_image(path: Path, array: NumericArray) -> None:
    """Write real-image crops as a multi-component image with spatial geometry."""
    sitk = import_module("SimpleITK")
    image = sitk.GetImageFromArray(array, isVector=False)
    image.SetSpacing((0.7, 0.8, 2.5, 4.0))
    image.SetOrigin((7.0, 8.0, 9.0, 0.0))
    image.SetDirection(tuple(np.eye(4, dtype=np.float64).ravel()))
    sitk.WriteImage(image, str(path))


@pytest.mark.oracle
def test_simpleitk_reader_matches_pinned_oracle(tmp_path: Path, real_ct: np.ndarray) -> None:
    """Compare SimpleITK image loading against the pinned source reader."""
    source = tmp_path / "case_0000.nii.gz"
    raw = real_ct[:5, :4, :3].transpose(2, 1, 0).astype(np.float32)
    _write_image(source, raw)
    source_reader = pytest.importorskip(
        "nnunetv2.imageio.simpleitk_reader_writer",
        reason="requires the optional 'oracle' extra",
        exc_type=ModuleNotFoundError,
    ).SimpleITKIO()

    expected, expected_properties = source_reader.read_images((str(source),))
    actual, properties = read_images("SimpleITKIO", (source,))

    assert np.array_equal(actual, expected)
    assert np.allclose(
        np.asarray(properties["spacing"]),
        np.asarray(expected_properties["spacing"]),
    )
    actual_geometry = cast(dict[str, object], properties["sitk_stuff"])
    expected_geometry = cast(dict[str, object], expected_properties["sitk_stuff"])
    assert actual_geometry.keys() == expected_geometry.keys()
    for key in actual_geometry:
        assert np.allclose(np.asarray(actual_geometry[key]), np.asarray(expected_geometry[key]))


@pytest.mark.oracle
def test_simpleitk_compound_reader_matches_oracle_and_exports_spatial_geometry(
    tmp_path: Path, real_ct: np.ndarray,
) -> None:
    """Match compound image reading and preserve spatial output geometry."""
    source = tmp_path / "compound.nii.gz"
    raw = np.stack([real_ct[:5, :4, i:i + 3].transpose(2, 1, 0)
                    for i in (0, 3)]).astype(np.float32)
    _write_compound_image(source, raw)
    source_reader = pytest.importorskip(
        "nnunetv2.imageio.simpleitk_reader_writer",
        reason="requires the optional 'oracle' extra",
        exc_type=ModuleNotFoundError,
    ).SimpleITKIO()

    expected, expected_properties = source_reader.read_images((str(source),))
    actual, properties = read_images("SimpleITKIO", (source,))
    output = tmp_path / "prediction.nii.gz"
    write_segmentation(
        "SimpleITKIO",
        np.asarray(raw[0] > 30, dtype=np.uint16),
        output,
        properties,
        overwrite=False,
    )

    assert actual.shape == (2, 3, 4, 5)
    assert np.array_equal(actual, expected)
    assert np.allclose(
        np.asarray(properties["spacing"]),
        np.asarray(expected_properties["spacing"]),
    )
    sitk = import_module("SimpleITK")
    result = sitk.ReadImage(str(output))
    assert result.GetDimension() == 3
    assert np.allclose(result.GetSpacing(), (0.7, 0.8, 2.5))
    assert np.allclose(result.GetOrigin(), (7.0, 8.0, 9.0))
    assert np.allclose(result.GetDirection(), tuple(np.eye(3).ravel()))


@pytest.mark.oracle
def test_natural_rgb_reader_and_writer_match_upstream_layout(tmp_path: Path) -> None:
    """Match upstream RGB channel layout through natural image I/O."""
    image_io = import_module("skimage.io")
    from nnunet_reference.real_cases import resolve_test_asset

    source = tmp_path / "case_0000.png"
    xray = resolve_test_asset("MEDMLX_TEST_XRAY", "chest_xray.jpg")
    rgb = image_io.imread(xray)[100:132, 150:190]
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    image_io.imsave(str(source), rgb, check_contrast=False)

    data, properties = read_images("NaturalImage2DIO", (source,))
    oracle_reader = pytest.importorskip(
        "nnunetv2.imageio.natural_image_reader_writer",
        reason="requires the optional 'oracle' extra",
        exc_type=ModuleNotFoundError,
    ).NaturalImage2DIO()
    expected, expected_properties = oracle_reader.read_images((str(source),))
    labels = np.asarray(data[0] > 20, dtype=np.uint8)
    output = tmp_path / "prediction.png"
    sidecar = write_segmentation("NaturalImage2DIO", labels, output, properties, overwrite=False)

    assert data.shape == (3, 1, 32, 40)
    assert np.array_equal(data, expected)
    assert np.array_equal(data[:, 0], rgb.transpose(2, 0, 1))
    assert properties == expected_properties == {"spacing": (999.0, 1.0, 1.0)}
    assert sidecar is None
    assert np.array_equal(image_io.imread(str(output)), labels[0])
    with pytest.raises(ContractError, match="already exists"):
        write_segmentation("NaturalImage2DIO", labels, output, properties, overwrite=False)


@pytest.mark.oracle
def test_tiff_reader_writer_preserves_spacing_sidecar(tmp_path: Path, real_ct: np.ndarray) -> None:
    """Preserve volumetric TIFF spacing through the JSON sidecar."""
    tifffile = import_module("tifffile")
    source = tmp_path / "case_0000.tif"
    raw = real_ct[:5, :4, :3].transpose(2, 1, 0).astype(np.uint16)
    tifffile.imwrite(str(source), raw, photometric="minisblack")
    (tmp_path / "case.json").write_text('{"spacing": [2.5, 0.8, 0.7]}\n', encoding="utf-8")

    data, properties = read_images("Tiff3DIO", (source,))
    oracle_reader = pytest.importorskip(
        "nnunetv2.imageio.tif_reader_writer",
        reason="requires the optional 'oracle' extra",
        exc_type=ModuleNotFoundError,
    ).Tiff3DIO()
    expected, expected_properties = oracle_reader.read_images((str(source),))
    output = tmp_path / "prediction.tif"
    labels = np.asarray(data[0] > 20, dtype=np.uint16)
    sidecar = write_segmentation("Tiff3DIO", labels, output, properties, overwrite=False)

    assert data.shape == (1, 3, 4, 5)
    assert np.array_equal(data, expected)
    assert np.array_equal(data[0], raw)
    assert properties == {"spacing": (2.5, 0.8, 0.7)}
    assert np.allclose(
        np.asarray(properties["spacing"]),
        np.asarray(expected_properties["spacing"]),
    )
    assert sidecar == tmp_path / "prediction.json"
    assert image_reader_output_sidecar("Tiff3DIO", output) == sidecar
    assert np.array_equal(tifffile.imread(str(output)), labels)
    with tifffile.TiffFile(output) as image:
        assert image.pages[0].compression == tifffile.COMPRESSION.ADOBE_DEFLATE
    assert sidecar is not None
    assert sidecar.read_text(encoding="utf-8") == (
        '{\n  "spacing": [\n    2.5,\n    0.8,\n    0.7\n  ]\n}\n'
    )


@pytest.mark.oracle
@pytest.mark.parametrize("reorient", [False, True])
def test_nibabel_reader_writer_matches_pinned_oracle(
    tmp_path: Path, reorient: bool, real_ct: np.ndarray,
) -> None:
    """Compare Nibabel input and output behavior with the pinned source."""
    nibabel = import_module("nibabel")
    source_module = pytest.importorskip(
        "nnunetv2.imageio.nibabel_reader_writer",
        reason="requires the optional 'oracle' extra",
        exc_type=ModuleNotFoundError,
    )
    source = tmp_path / "case_0000.nii.gz"
    raw = real_ct[:4, :5, :6]
    affine = np.asarray(
        [[-0.7, 0, 0, 11], [0, 0.8, 0, -3], [0, 0, 2.5, 7], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    nibabel.save(nibabel.Nifti1Image(raw, affine), str(source))
    reader = "NibabelIOWithReorient" if reorient else "NibabelIO"
    oracle_reader = getattr(source_module, reader)()

    expected, expected_properties = oracle_reader.read_images((str(source),))
    actual, properties = read_images(reader, (source,))
    labels = np.asarray(actual[0] % 3, dtype=np.int16)
    output = tmp_path / "prediction.nii.gz"
    write_segmentation(reader, labels, output, properties, overwrite=False)

    assert np.array_equal(actual, expected)
    assert np.allclose(
        np.asarray(properties["spacing"]),
        np.asarray(expected_properties["spacing"]),
    )
    expected_geometry = cast(dict[str, object], expected_properties["nibabel_stuff"])
    actual_geometry = cast(dict[str, object], properties["nibabel_stuff"])
    assert actual_geometry.keys() == expected_geometry.keys()
    for key in actual_geometry:
        assert np.allclose(np.asarray(actual_geometry[key]), np.asarray(expected_geometry[key]))
    assert np.array_equal(np.asarray(nibabel.load(str(output)).dataobj), raw % 3)


@pytest.mark.host
@pytest.mark.parametrize(
    ("dtype", "scale", "offset", "reorient", "container", "nifti2"),
    [
        ("int16", 1.0, 0.0, True, "padded", False),
        ("int32", 1.0, 0.0, False, "single", False),
        ("float32", 1.0, 0.0, False, "two-members", True),
        ("uint32", 3.25, 0.125, False, "single", True),
        ("int64", -0.5, -23.0, True, "single", False),
        ("float64", 0.25, -23.0, True, "padded", True),
    ],
)
def test_nifti_reader_retains_scaling_and_geometry(
    dtype: str, scale: float, offset: float, reorient: bool, container: str, nifti2: bool,
) -> None:
    """Preserve float64 scaling semantics and voxel placement across stored dtypes."""
    nibabel = import_module("nibabel")
    raw = np.arange(60, dtype=np.int64).reshape(3, 4, 5) - 19
    if dtype in ("uint32", "int64"):
        raw += 1 << 28
    stored = raw.astype(dtype)
    if stored.dtype.kind in "iu":
        limits = np.iinfo(stored.dtype)
        stored[0, 0, :2] = (limits.min, limits.max)
    else:
        stored[0, 0, :2] = (-0.0, np.finfo(np.float32).smallest_subnormal)
    affine = np.array([[0, 0.8, 0, -3], [-0.7, 0, 0, 11], [0, 0, 2.5, 7], [0, 0, 0, 1]])
    image_type = nibabel.Nifti2Image if nifti2 else nibabel.Nifti1Image
    image = image_type(stored, affine, dtype=stored.dtype)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=2)
    image.header.set_slope_inter(scale, offset)
    reader = "NibabelIOWithReorient" if reorient else "NibabelIO"
    with TemporaryDirectory() as directory:
        source = Path(directory) / "scan.nii.gz"
        serialized = image.to_bytes()
        if container == "single":
            source.write_bytes(gzip.compress(serialized))
        else:
            padding = bytes(9) if container == "padded" else b""
            source.write_bytes(gzip.compress(serialized[:120]) + padding
                               + gzip.compress(serialized[120:]) + padding)
        loaded = nibabel.load(source)
        reference = nibabel.as_closest_canonical(loaded) if reorient else loaded
        expected = np.asarray(reference.get_fdata(), dtype=np.float32).transpose(2, 1, 0)[None]
        with patch.object(imageio, "_MIN_BLOCK_GZIP_BYTES", 0):
            actual, properties = read_images(reader, (source, source))
    np.testing.assert_array_equal(
        actual.view(np.uint32), np.repeat(expected.view(np.uint32), 2, axis=0),
    )
    assert properties["spacing"] == tuple(reversed(reference.header.get_zooms()))
    geometry = cast(dict[str, object], properties["nibabel_stuff"])
    np.testing.assert_array_equal(geometry["original_affine"], loaded.affine)
    if reorient:
        np.testing.assert_array_equal(geometry["reoriented_affine"], reference.affine)


@pytest.mark.host
@pytest.mark.parametrize("reader", ["SimpleITKIO", "NibabelIO", "NibabelIOWithReorient"])
def test_shifted_grid_is_not_hidden_by_a_large_origin(tmp_path: Path, reader: str) -> None:
    """An origin shift is the same physical error anywhere in the coordinate system."""
    scan, mask = tmp_path / "scan.nii", tmp_path / "mask.nii"
    voxels = np.ones((3, 4, 5), dtype=np.float32)
    _write_image(scan, voxels, origin=(1024.0, 0.0, 0.0))
    _write_image(mask, voxels, origin=(1024.0078125, 0.0, 0.0))
    _, properties = read_images(reader, [scan])
    with pytest.raises(ContractError, match="segmentation has different"):
        imageio.read_segmentation(reader, mask, properties)


@pytest.mark.host
@pytest.mark.parametrize("reader", ["NibabelIO", "NibabelIOWithReorient"])
def test_header_spacing_may_differ_from_the_affine(tmp_path: Path, reader: str) -> None:
    """Export the mask on the source grid and read it back as a previous stage."""
    nibabel = import_module("nibabel")
    voxels = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
    affine = np.diag((-0.703125, 0.703125, 2.5, 1.0))
    image = nibabel.Nifti1Image(voxels, affine)
    image.header["pixdim"][1:3] = 0.7031
    nibabel.save(image, tmp_path / "scan.nii.gz")
    source = nibabel.load(tmp_path / "scan.nii.gz")
    assert not np.allclose(source.header.get_zooms()[:2], 0.703125)

    data, properties = read_images(reader, [tmp_path / "scan.nii.gz"])
    export_prediction(
        RestoredPrediction(data[0].astype(np.uint16), None), properties, tmp_path / "mask",
        file_ending=".nii.gz", image_reader_writer=reader, overwrite=False,
    )

    mask = nibabel.load(tmp_path / "mask.nii.gz")
    np.testing.assert_array_equal(mask.dataobj, voxels)
    np.testing.assert_array_equal(mask.affine, source.affine)
    labels = imageio.read_segmentation(reader, tmp_path / "mask.nii.gz", properties)
    np.testing.assert_array_equal(labels, data)


@pytest.mark.host
@pytest.mark.parametrize("reader", ["SimpleITKIO", "NibabelIO"])
@pytest.mark.parametrize(
    ("spacing", "origin", "other_spacing", "other_origin", "matches"),
    [
        (5.0, 0.0, 5.00001, 0.0, True),
        (4e-6, 0.0, 4.9e-6, 0.0, False),
        (1.0, float(np.float32(-1234.5678)), 1.0,
         float(np.nextafter(np.float32(-1234.5678), np.float32(0))), True),
        (1.0, -1234.5, 1.0, -1234.49, False),
        (2e-4, 0.0, 2e-4, 1e-5, False),
    ],
)
def test_grid_tolerance_follows_voxel_size(
    reader: str, spacing: float, origin: float, other_spacing: float, other_origin: float,
    matches: bool,
) -> None:
    """Float32 rounding is not a different grid; a hundredth of a voxel is, at any scale."""
    def properties(side: float, offset: float) -> dict[str, object]:
        affine = np.diag((side, side, side, 1.0))
        affine[:3, 3] = offset
        return {
            "spacing": (side,) * 3,
            "sitk_stuff": {
                "spacing": (side,) * 3, "origin": (offset,) * 3,
                "direction": tuple(np.eye(3).ravel().tolist()),
            },
            "nibabel_stuff": {"original_affine": affine},
        }

    actual, expected = properties(other_spacing, other_origin), properties(spacing, origin)
    if matches:
        imageio.require_matching_geometry(reader, actual, expected)
    else:
        with pytest.raises(ContractError, match="segmentation has different"):
            imageio.require_matching_geometry(reader, actual, expected)


@pytest.mark.host
def test_segmentation_spacing_requires_a_value_per_axis() -> None:
    """A single unit spacing must not broadcast across an isotropic volume."""
    with pytest.raises(ContractError, match="spacing"):
        imageio.require_matching_geometry("Tiff3DIO", {"spacing": [1, 1, 1]}, {"spacing": [1]})


@pytest.mark.host
@pytest.mark.parametrize(
    "reader",
    ["SimpleITKIO", "SimpleITKIOWithReorient", "NibabelIO", "NibabelIOWithReorient"],
)
@pytest.mark.parametrize("axis", (0, 1, 2))
def test_modalities_must_share_voxel_positions(tmp_path: Path, reader: str, axis: int) -> None:
    """Every reader stacks co-registered channels and rejects misaligned ones."""
    nibabel = import_module("nibabel")
    raw = np.arange(120, dtype=np.int16).reshape(4, 5, 6)
    affine = np.eye(4)
    affine[axis, axis] = 2
    mirrored = affine.copy()
    mirrored[axis, axis] = -2
    mirrored[axis, 3] = (raw.shape[axis] - 1) * 2
    rotated = affine.copy()
    rotated[:3, :3] = [[1, -0.1, 0], [0.1, 1, 0], [0, 0, 1]] @ affine[:3, :3]

    def read_with(second: NumericArray, grid: np.ndarray) -> NumericArray:
        files = tmp_path / "scan_0000.nii.gz", tmp_path / "scan_0001.nii.gz"
        for path, voxels, matrix in zip(files, (raw, second), (affine, grid), strict=True):
            image = nibabel.Nifti1Image(voxels, matrix)
            image.set_qform(matrix, code=1)
            nibabel.save(image, path)
        return read_images(reader, files)[0]

    nearby, shifted = affine.copy(), affine.copy()
    nearby[axis, 3] = 0.01
    shifted[axis, 3] = 0.5
    channels = read_with(raw, nearby)
    np.testing.assert_array_equal(channels[0], channels[1])
    for grid in (shifted, rotated):
        with pytest.raises(ContractError, match="input modalities have different"):
            read_with(raw, grid)
    if reader.endswith("WithReorient"):
        channels = read_with(np.flip(raw, axis=axis), mirrored)
        np.testing.assert_array_equal(channels[0], channels[1])
        if reader == "NibabelIOWithReorient":
            with pytest.raises(ContractError, match="different original affine"):
                read_images(reader, sorted(tmp_path.glob("scan_*.nii.gz")), strict_geometry=True)
    else:
        with pytest.raises(ContractError, match="input modalities have different"):
            read_with(np.flip(raw, axis=axis), mirrored)


@pytest.mark.host
@pytest.mark.parametrize(
    ("layout", "dtype"),
    [(True, np.uint16), (True, np.int32), (False, np.uint64)],
)
@settings(max_examples=6, deadline=None, derandomize=True)
@given(maximum=st.integers(0, 65535))
@example(maximum=254)
@example(maximum=255)
@example(maximum=65535)
def test_label_writer_keeps_values_and_storage_cutoff(
    maximum: int, layout: bool, dtype: type[np.uint16] | type[np.int32] | type[np.uint64],
) -> None:
    """Write the checked label range directly in uint8 or uint16."""
    nibabel = import_module("nibabel")
    labels = np.array([0, maximum, maximum // 2, 0, maximum, 0], dtype=dtype).reshape(1, 2, 3)
    if layout:
        labels = labels[..., ::-1]
    affine = np.diag([0.7, 0.8, 2.5, 1.0])
    properties = {"nibabel_stuff": {"original_affine": affine}}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "labels.nii.gz"
        write_segmentation("NibabelIO", labels, path, properties, overwrite=False)
        image = nibabel.load(path)
        actual, _ = read_exported_segmentation("NibabelIO", path)
        stored_dtype = np.uint8 if maximum < 255 else np.uint16
        assert image.get_data_dtype() == np.dtype(stored_dtype)
        reference = nibabel.Nifti1Image(labels.T.astype(stored_dtype), affine)
        assert gzip.decompress(path.read_bytes()) == reference.to_bytes()
    np.testing.assert_array_equal(actual[0], labels)
    np.testing.assert_allclose(image.affine, affine, rtol=0, atol=1e-6)


@pytest.mark.host
@pytest.mark.parametrize(
    ("compressed", "reorient"),
    [(True, True), (False, False), (True, False), (False, True)],
)
@settings(max_examples=4, deadline=None, derandomize=True)
@given(label=st.integers((1 << 24) + 1, (1 << 31) - 1))
@example(label=(1 << 24) + 1)
@example(label=(1 << 31) - 1)
def test_nifti_label_reader_preserves_int32_ids_above_float32_precision(
    label: int, compressed: bool, reorient: bool,
) -> None:
    """Read labels on disk without rounding large IDs through float32."""
    nibabel = import_module("nibabel")
    stored = np.zeros((2, 3, 4), dtype=np.int32)
    stored[0, 1, 2] = label
    affine = np.diag([-0.7, 0.8, 2.5, 1.0])
    reader = "NibabelIOWithReorient" if reorient else "NibabelIO"
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("labels.nii.gz" if compressed else "labels.nii")
        nibabel.save(nibabel.Nifti1Image(stored, affine), path)
        with patch.object(imageio, "_MIN_BLOCK_GZIP_BYTES", 0):
            actual, _ = read_exported_segmentation(reader, path)
    expected = stored[::-1] if reorient else stored
    assert type(actual) is np.ndarray and actual.flags.owndata
    np.testing.assert_array_equal(actual, expected.T[None], strict=True)


@pytest.mark.host
@pytest.mark.parametrize("signed", (False, True))
@settings(max_examples=8, deadline=None, derandomize=True)
@given(offset=st.integers(-512, 512))
@example(offset=0)
@example(offset=-512)
def test_float_label_range_is_checked_before_narrowing(offset: int, signed: bool) -> None:
    """Reject a float32 value at the first integer outside the int32 label range."""
    tifffile = import_module("tifffile")
    sample = np.float32((-1 if signed else 1) * (2**31 + offset))
    volume = np.array([0, 1, 0, sample], dtype=np.float32).reshape(1, 2, 2)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "labels.tif"
        tifffile.imwrite(path, volume, photometric="minisblack")
        path.with_suffix(".json").write_text('{"spacing":[1,1,1]}', encoding="utf-8")
        if not 0 <= int(sample) <= np.iinfo(np.int32).max:
            with pytest.raises(ContractError, match=r"non-negative|fit in int32"):
                read_exported_segmentation("Tiff3DIO", path)
        else:
            labels, _ = read_exported_segmentation("Tiff3DIO", path)
            assert int(labels[0, 0, 1, 1]) == int(sample)


@pytest.mark.host
@pytest.mark.parametrize(
    ("shape", "spacing", "origin", "direction", "maximum", "suffix"),
    [
        (
            (4, 5, 6),
            (0.7, 0.8, 2.5),
            (-10.5, 22.25, -40.0),
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            254,
            ".nii.gz",
        ),
        (
            (4, 5, 6),
            (0.9, 1.1, 1.5),
            (7.0, -8.5, 9.25),
            (-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0),
            255,
            ".nii.gz",
        ),
        (
            (4, 5, 6),
            (0.8, 0.9, 1.2),
            (3.0, 4.0, -5.0),
            (
                float(np.cos(0.35)),
                float(-np.sin(0.35)),
                0.0,
                float(np.sin(0.35) * np.cos(0.2)),
                float(np.cos(0.35) * np.cos(0.2)),
                float(-np.sin(0.2)),
                float(np.sin(0.35) * np.sin(0.2)),
                float(np.cos(0.35) * np.sin(0.2)),
                float(np.cos(0.2)),
            ),
            12,
            ".nii.gz",
        ),
        (
            (1, 5, 6),
            (0.6, 0.8),
            (-4.0, 5.5),
            (float(np.cos(0.4)), float(-np.sin(0.4)), float(np.sin(0.4)), float(np.cos(0.4))),
            9,
            ".nii.gz",
        ),
        (
            (3, 4, 5),
            (0.7, 0.8, 2.5),
            (1.0, 2.0, 3.0),
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            7,
            ".nrrd",
        ),
    ],
)
def test_simpleitk_writer_matches_sitk_roundtrip_and_nrrd_fallback(
    shape: tuple[int, int, int],
    spacing: tuple[float, ...],
    origin: tuple[float, ...],
    direction: tuple[float, ...],
    maximum: int,
    suffix: str,
) -> None:
    """Fast .nii.gz SimpleITKIO export matches sitk.WriteImage geometry and voxels."""
    sitk = import_module("SimpleITK")
    segmentation = np.zeros(shape, dtype=np.int32)
    segmentation[0, 1, 2] = maximum
    if shape[0] > 1:
        segmentation[-1, -2, -1] = 1
    properties: dict[str, object] = {
        "sitk_stuff": {
            "spacing": spacing,
            "origin": origin,
            "direction": direction,
        }
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        fast_path = root / f"fast{suffix}"
        ref_path = root / f"ref{suffix}"

        write_segmentation("SimpleITKIO", segmentation, fast_path, properties, overwrite=False)

        ref_labels = segmentation.astype(np.uint8 if maximum < 255 else np.uint16)
        if len(spacing) == 2:
            ref_labels = ref_labels[0]
        ref_image = sitk.GetImageFromArray(ref_labels)
        ref_image.SetSpacing(spacing)
        ref_image.SetOrigin(origin)
        ref_image.SetDirection(direction)
        sitk.WriteImage(ref_image, str(ref_path), True)

        actual = sitk.ReadImage(str(fast_path))
        expected = sitk.ReadImage(str(ref_path))

        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(actual),
            sitk.GetArrayFromImage(expected),
            strict=True,
        )
        assert sitk.GetArrayFromImage(actual).dtype == sitk.GetArrayFromImage(expected).dtype
        assert actual.GetSpacing() == expected.GetSpacing()
        assert actual.GetOrigin() == expected.GetOrigin()
        if all(value in (-1.0, 0.0, 1.0) for value in direction):
            assert actual.GetDirection() == expected.GetDirection()
        else:
            np.testing.assert_allclose(
                actual.GetDirection(), expected.GetDirection(), rtol=0.0, atol=1e-7,
            )
            np.testing.assert_allclose(actual.GetDirection(), direction, rtol=0.0, atol=1e-7)


@pytest.mark.host
@pytest.mark.parametrize("dims", (2, 3))
@pytest.mark.parametrize(
    "signs",
    [(1.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)],
)
@settings(max_examples=4, deadline=None, derandomize=True)
@given(
    angles=st.tuples(
        *(st.floats(-3.14, 3.14, allow_nan=False, allow_infinity=False) for _ in range(3))
    ),
    spacing=st.tuples(
        *(st.floats(0.2, 5.0, allow_nan=False, allow_infinity=False) for _ in range(3))
    ),
    origin=st.tuples(
        *(st.floats(-100.0, 100.0, allow_nan=False, allow_infinity=False) for _ in range(3))
    ),
)
def test_sitk_nifti_affine_lps_ras_roundtrips_orthonormal_and_rejects_invalid(
    dims: int,
    angles: tuple[float, float, float],
    spacing: tuple[float, float, float],
    origin: tuple[float, float, float],
    signs: tuple[float, float, float],
) -> None:
    """Verify 2-D/3-D LPS<->RAS affines round-trip orthonormal geometry and reject invalid."""
    a, b, c = angles
    if dims == 2:
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float64)
        rot = rot * np.asarray(signs[:2], dtype=np.float64)[None, :]
        expected_dir = np.eye(3, dtype=np.float64)
        expected_dir[:2, :2] = rot
        expected_spacing = np.array([spacing[0], spacing[1], 1.0], dtype=np.float64)
        expected_origin = np.array([origin[0], origin[1], 0.0], dtype=np.float64)
    else:
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
        rot = (rz @ ry @ rx) * np.asarray(signs, dtype=np.float64)[None, :]
        expected_dir = rot
        expected_spacing = np.asarray(spacing, dtype=np.float64)
        expected_origin = np.asarray(origin, dtype=np.float64)

    sp_arg = spacing[:dims]
    orig_arg = origin[:dims]
    dir_arg = tuple(float(v) for v in rot.ravel())
    labels = np.zeros((1, 2, 3), dtype=np.uint8)
    properties: dict[str, object] = {
        "sitk_stuff": {"spacing": sp_arg, "origin": orig_arg, "direction": dir_arg},
    }
    nibabel = import_module("nibabel")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "out.nii.gz"
        write_segmentation("SimpleITKIO", labels, path, properties, overwrite=False)
        affine = np.asarray(nibabel.load(str(path)).affine, dtype=np.float64)

    assert affine.shape == (4, 4)
    np.testing.assert_array_equal(affine[3], np.array([0.0, 0.0, 0.0, 1.0]))
    lps = np.diag((-1.0, -1.0, 1.0)) @ affine[:3, :3]
    recovered_spacing = np.linalg.norm(lps, axis=0)
    recovered_dir = lps / recovered_spacing[None, :]
    recovered_origin = np.array([-affine[0, 3], -affine[1, 3], affine[2, 3]], dtype=np.float64)
    np.testing.assert_allclose(recovered_spacing, expected_spacing, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(recovered_dir, expected_dir, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(recovered_origin, expected_origin, rtol=1e-6, atol=1e-6)

    with TemporaryDirectory() as directory:
        bad_spacing = Path(directory) / "bad_spacing.nii.gz"
        bad_props: dict[str, object] = {
            "sitk_stuff": {
                "spacing": (0.0, *sp_arg[1:]),
                "origin": orig_arg,
                "direction": dir_arg,
            },
        }
        with pytest.raises(ContractError, match="SimpleITK spacing"):
            imageio.validate_segmentation_geometry("SimpleITKIO", labels.shape, bad_props)
        with pytest.raises(ContractError, match="SimpleITK spacing"):
            write_segmentation("SimpleITKIO", labels, bad_spacing, bad_props, overwrite=False)


@pytest.mark.host
@pytest.mark.parametrize(
    ("dtype", "unit", "scale_inter", "form"),
    [
        (np.int16, "mm", True, "uncoded"),
        (np.uint8, "unknown", False, "qform"),
        (np.float32, "meter", True, "sform"),
        (np.int16, "micron", False, "sform"),
    ],
)
@settings(max_examples=4, deadline=None, derandomize=True)
@given(theta=st.floats(-1.5, 1.5, allow_nan=False, allow_infinity=False))
@example(theta=0.0)
def test_sitk_fast_nifti_reader_matches_simpleitk_across_geometries(
    dtype: type[np.uint8] | type[np.int16] | type[np.float32],
    unit: str,
    theta: float,
    scale_inter: bool,
    form: str,
) -> None:
    """Fast imagecodecs SimpleITKIO NIfTI reader matches sitk.ReadImage across units and forms."""
    nibabel = import_module("nibabel")
    sitk = import_module("SimpleITK")
    rng = np.random.default_rng(42)
    voxels = (
        rng.integers(0, 120, size=(3, 4, 5)).astype(dtype)
        if dtype is not np.float32
        else rng.normal(size=(3, 4, 5)).astype(np.float32)
    )
    unit_scale = 0.001 if unit == "meter" else 1000.0 if unit == "micron" else 1.0
    rot = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot * np.array([0.7 / unit_scale, 0.8 / unit_scale, 2.5 / unit_scale])
    affine[:3, 3] = np.array([-4.0 / unit_scale, 7.5 / unit_scale, 11.0 / unit_scale])

    image = nibabel.Nifti1Image(voxels, affine)
    image.header.set_xyzt_units(unit if unit != "unknown" else None, "sec")
    if form == "qform":
        image.header.set_qform(affine, code=1)
        image.header.set_sform(np.eye(4), code=0)
    elif form == "sform":
        image.header.set_qform(np.eye(4), code=0)
        image.header.set_sform(affine, code=1)
    else:
        image.set_qform(affine, code=0)
        image.set_sform(affine, code=0)
    if scale_inter and dtype is np.int16:
        voxels[0, 0, 0] = 10240
        image.header.set_slope_inter(0.1, -1024.0)

    with TemporaryDirectory() as directory:
        path = Path(directory) / "ct.nii.gz"
        nibabel.save(image, path)
        ref = sitk.ReadImage(str(path))
        expected = np.asarray(sitk.GetArrayFromImage(ref), dtype=np.float32)[None]
        with patch.object(imageio, "_MIN_BLOCK_GZIP_BYTES", 0):
            actual, props = read_images("SimpleITKIO", (path,))

    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    sitk_stuff = cast(dict[str, object], props["sitk_stuff"])
    for key, ref_values in (
        ("spacing", ref.GetSpacing()),
        ("origin", ref.GetOrigin()),
        ("direction", ref.GetDirection()),
    ):
        np.testing.assert_allclose(
            cast(tuple[float, ...], sitk_stuff[key]), ref_values, rtol=1e-6, atol=1e-6,
        )
    np.testing.assert_allclose(
        cast(tuple[float, ...], props["spacing"]), tuple(reversed(ref.GetSpacing())),
        rtol=1e-6, atol=1e-6,
    )


@pytest.mark.host
def test_sitk_fast_nifti_reader_rejects_nifti2_and_scales_form_mismatch() -> None:
    """Fast reader restricts to NIfTI-1 and compares qform/sform differences in millimeters."""
    nibabel = import_module("nibabel")
    rng = np.random.default_rng(13)
    voxels = rng.integers(0, 64, size=(4, 4, 4), dtype=np.uint8)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        n2_path = root / "nifti2.nii.gz"
        nibabel.save(nibabel.Nifti2Image(voxels, np.eye(4)), n2_path)
        with (
            patch.object(imageio, "_MIN_BLOCK_GZIP_BYTES", 0),
            patch.object(
                imageio, "_decompress_nifti_gz_image",
                side_effect=AssertionError("NIfTI-2 must bypass fast reader"),
            ),
            pytest.raises(ContractError, match="SimpleITK cannot read"),
        ):
            read_images("SimpleITKIO", (n2_path,))

        meter_path = root / "meter_mismatch.nii.gz"
        qf = np.diag([0.001, 0.001, 0.001, 1.0])
        sf = np.diag([0.001, 0.001, 0.001, 1.0])
        # Below the reader's 1e-6 tolerance in meters, but 5e-4 mm once scaled.
        sf[0, 3] = 5e-7
        header = nibabel.Nifti1Header()
        header.set_xyzt_units("meter", "sec")
        header.set_qform(qf, code=1)
        header.set_sform(sf, code=1)
        img = nibabel.Nifti1Image(voxels, None, header)
        nibabel.save(img, meter_path)
        with (
            patch.object(imageio, "_MIN_BLOCK_GZIP_BYTES", 0),
            patch.object(
                imageio,
                "_decompress_nifti_gz_image",
                side_effect=AssertionError("meter mismatch must bypass fast reader"),
            ),
        ):
            actual, _ = read_images("SimpleITKIO", (meter_path,))
            assert actual.shape == (1, 4, 4, 4)


@pytest.mark.host
@pytest.mark.parametrize(
    "orientation",
    ["RAS", "LPS", "LPI", "PIR"],
)
def test_simpleitk_reorient_reader_and_writer_roundtrip(
    tmp_path: Path, orientation: str,
) -> None:
    """SimpleITKIOWithReorient reorients reads to RAS and restores original orientation on write."""
    sitk = import_module("SimpleITK")
    nibabel = import_module("nibabel")
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 500, size=(5, 6, 7), dtype=np.int16)
    base = sitk.GetImageFromArray(raw)
    base.SetSpacing((0.7, 0.9, 1.5))
    base.SetOrigin((-12.0, 24.0, -30.0))
    oriented = sitk.DICOMOrient(base, orientation)
    source = tmp_path / f"case_{orientation}_0000.nii.gz"
    sitk.WriteImage(oriented, str(source))

    actual, props = read_images("SimpleITKIOWithReorient", (source,))
    canonical = nibabel.as_closest_canonical(nibabel.load(str(source)))
    expected_ras = np.asarray(canonical.get_fdata(), dtype=np.float32).transpose(2, 1, 0)[None]
    np.testing.assert_array_equal(actual, expected_ras)
    sitk_stuff = cast(dict[str, object], props["sitk_stuff"])
    assert sitk_stuff["original_orientation"] == orientation
    assert np.allclose(
        cast(tuple[float, ...], props["spacing"]),
        tuple(reversed(sitk.DICOMOrient(oriented, "RAS").GetSpacing())),
    )

    labels_ras = (actual[0] % 5).astype(np.uint8)
    out = tmp_path / f"pred_{orientation}.nii.gz"
    write_segmentation("SimpleITKIOWithReorient", labels_ras, out, props, overwrite=False)
    exported = sitk.ReadImage(str(out))
    assert sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
        exported.GetDirection()
    ) == orientation
    np.testing.assert_allclose(exported.GetSpacing(), oriented.GetSpacing(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(exported.GetOrigin(), oriented.GetOrigin(), rtol=0, atol=1e-4)
    np.testing.assert_allclose(exported.GetDirection(), oriented.GetDirection(), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(exported),
        (sitk.GetArrayFromImage(oriented) % 5).astype(np.uint8),
    )


@pytest.mark.host
def test_imageio_rejects_dangling_symlink_multicomponent_non3d_reorient_and_short_tiff(
    tmp_path: Path,
) -> None:
    """Reject dangling export symlinks, vector/non-3D SITK inputs, and empty-ID TIFF names."""
    sitk = import_module("SimpleITK")
    tifffile = import_module("tifffile")
    nibabel = import_module("nibabel")

    dangling = tmp_path / "dangling.nii.gz"
    dangling.symlink_to(tmp_path / "missing.nii.gz")
    labels = np.zeros((1, 2, 3), dtype=np.uint8)
    props: dict[str, object] = {"nibabel_stuff": {"original_affine": np.eye(4)}}
    with pytest.raises(ContractError, match="already exists"):
        write_segmentation("NibabelIO", labels, dangling, props, overwrite=False)

    vec_img = sitk.GetImageFromArray(np.zeros((2, 3, 4, 3), dtype=np.float32), isVector=True)
    vec_path = tmp_path / "vector.nrrd"
    sitk.WriteImage(vec_img, str(vec_path))
    with pytest.raises(ContractError, match="must be scalar"):
        read_images("SimpleITKIO", (vec_path,))

    img_2d = sitk.GetImageFromArray(np.zeros((4, 5), dtype=np.float32))
    path_2d = tmp_path / "slice.nrrd"
    sitk.WriteImage(img_2d, str(path_2d))
    with pytest.raises(ContractError, match="requires 3-D inputs"):
        read_images("SimpleITKIOWithReorient", (path_2d,))

    short_tif = tmp_path / "_0000.tif"
    tifffile.imwrite(str(short_tif), np.zeros((2, 3, 4), dtype=np.uint8), photometric="minisblack")
    with pytest.raises(ContractError, match="four-digit channel suffix"):
        read_images("Tiff3DIO", (short_tif,))

    # When sform and qform differ by > 1e-6 (5e-6), SimpleITK fallback runs and prefers sform.
    voxels = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    qf = np.eye(4, dtype=np.float64)
    sf = np.eye(4, dtype=np.float64)
    sf[0, 3] = 5e-6
    hdr = nibabel.Nifti1Header()
    hdr.set_qform(qf, code=1)
    hdr.set_sform(sf, code=1)
    diff_path = tmp_path / "sform_pref.nii.gz"
    nibabel.save(nibabel.Nifti1Image(voxels, None, hdr), str(diff_path))
    with (
        patch.object(imageio, "_MIN_BLOCK_GZIP_BYTES", 0),
        patch.object(
            imageio, "_decompress_nifti_gz_image",
            side_effect=AssertionError("qform/sform diff > 1e-6 must bypass fast path"),
        ),
    ):
        _, read_props = read_images("SimpleITKIO", (diff_path,))
    sitk_stuff = cast(dict[str, object], read_props["sitk_stuff"])
    np.testing.assert_allclose(cast(tuple[float, ...], sitk_stuff["origin"])[0], -5e-6, atol=1e-9)
