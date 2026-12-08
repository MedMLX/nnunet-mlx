"""Image readers and segmentation writers compared with the pinned upstream I/O."""

from __future__ import annotations

import gzip
import os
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
from nnunet_mlx.storage import imageio
from nnunet_mlx.storage.imageio import (
    image_reader_output_sidecar,
    read_exported_segmentation,
    read_images,
    require_segmentation_matches,
    write_segmentation,
)


@pytest.fixture(scope="module")
def real_ct() -> np.ndarray[tuple[int, ...], np.dtype[np.int16]]:
    """Read an HCC-TACE-Seg contrast CT crop; the input remains outside Git."""
    default = Path.home() / ".cache" / "medmlx" / "test-data" / "hcc_063_ct.nii.gz"
    path = os.environ.get("MEDMLX_TEST_CT", str(default))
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
    source = tmp_path / "case_0000.png"
    default = Path.home() / ".cache" / "medmlx" / "test-data" / "chest_xray.jpg"
    xray = os.environ.get("MEDMLX_TEST_XRAY", str(default))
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


@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    dtype=st.sampled_from(("int16", "int32", "uint32", "int64", "float32", "float64")),
    scale=st.sampled_from((1.0, 0.25, -0.5, 3.25)),
    offset=st.sampled_from((0.0, 0.125, -23.0)),
    reorient=st.booleans(),
    container=st.sampled_from(("single", "two-members", "padded")),
    nifti2=st.booleans(),
)
@example(dtype="int16", scale=1, offset=0, reorient=True, container="padded", nifti2=False)
@example(dtype="int32", scale=1, offset=0, reorient=False, container="single", nifti2=False)
@example(dtype="float32", scale=1, offset=0, reorient=False, container="two-members", nifti2=True)
@example(dtype="uint32", scale=3.25, offset=0.125, reorient=False, container="single", nifti2=True)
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


@settings(max_examples=12, deadline=None, derandomize=True)
@given(axis=st.integers(0, 2), spacing=st.integers(1, 4))
def test_training_modalities_require_matching_original_affines(axis: int, spacing: int) -> None:
    """Reject differing voxel grids even when canonicalization aligns their voxels."""
    nibabel = import_module("nibabel")
    raw = np.arange(120, dtype=np.int16).reshape(4, 5, 6)
    affine = np.eye(4)
    affine[axis, axis] = spacing
    mirrored = affine.copy()
    mirrored[axis, axis] = -spacing
    mirrored[axis, 3] = (raw.shape[axis] - 1) * spacing
    reader = "NibabelIOWithReorient"
    with TemporaryDirectory() as directory:
        first = Path(directory) / "scan_0000.nii"
        second = Path(directory) / "scan_0001.nii"
        nibabel.save(nibabel.Nifti1Image(raw, affine), first)
        nibabel.save(nibabel.Nifti1Image(np.flip(raw, axis=axis), mirrored), second)

        actual, _ = read_images(reader, (first, second))
        np.testing.assert_array_equal(actual, np.stack((raw.T, raw.T)))
        with pytest.raises(ContractError, match="different original affine"):
            read_images(reader, (first, second), strict_geometry=True)


@settings(max_examples=14, deadline=None, derandomize=True)
@given(
    maximum=st.integers(0, 65535),
    layout=st.booleans(),
    dtype=st.sampled_from((np.uint16, np.int32, np.uint64)),
)
@example(maximum=254, layout=True, dtype=np.uint16)
@example(maximum=255, layout=True, dtype=np.int32)
@example(maximum=65535, layout=False, dtype=np.uint64)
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


@settings(max_examples=14, deadline=None, derandomize=True)
@given(label=st.integers((1 << 24) + 1, (1 << 31) - 1),
       compressed=st.booleans(), reorient=st.booleans())
@example(label=(1 << 24) + 1, compressed=True, reorient=True)
@example(label=(1 << 31) - 1, compressed=False, reorient=False)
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


@settings(max_examples=16, deadline=None, derandomize=True)
@given(label=st.integers(0, 65535), index=st.integers(0, 5), changed=st.booleans())
@example(label=0, index=0, changed=True)
@example(label=65535, index=5, changed=False)
def test_staged_nii_readback_requires_exact_label_values(
    label: int, index: int, changed: bool,
) -> None:
    """Reject even one representable fractional change in a staged label image."""
    nibabel = import_module("nibabel")
    labels = np.full((1, 2, 3), label, dtype=np.uint16)
    stored = labels.astype(np.float64)
    if changed:
        stored.flat[index] = np.nextafter(np.float64(label), np.float64(np.inf))
    affine = np.diag([0.7, 0.8, 2.5, 1.0])
    properties = {"spacing": (2.5, 0.8, 0.7), "nibabel_stuff": {"original_affine": affine}}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "staged.nii.gz"
        nibabel.save(nibabel.Nifti1Image(stored.T, affine), path)
        if changed:
            with pytest.raises(ContractError, match="staged segmentation does not match"):
                require_segmentation_matches("NibabelIO", path, labels, properties)
        else:
            require_segmentation_matches("NibabelIO", path, labels, properties)


@settings(max_examples=12, deadline=None, derandomize=True)
@given(offset=st.integers(-512, 512), signed=st.booleans())
@example(offset=0, signed=False)
@example(offset=-512, signed=False)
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
