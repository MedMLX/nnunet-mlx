"""Torch-free implementations of the pinned nnU-Net image I/O registry."""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from importlib import import_module
from itertools import product
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast
from zlib import error as ZlibError

import numpy as np
import numpy.typing as npt
from medmlx_core.volumes import save_nifti

from nnunet_mlx.contracts import parse_mapping as _mapping
from nnunet_mlx.contracts import parse_number
from nnunet_mlx.errors import ContractError

if TYPE_CHECKING:
    from nibabel.nifti1 import Nifti1Image
    from nibabel.nifti2 import Nifti2Image

type HostArray = npt.NDArray[np.generic]
type StoredLabels = npt.NDArray[np.uint8 | np.uint16]

_MIN_BLOCK_GZIP_BYTES = 8 << 20
_MAX_BLOCK_GZIP_BYTES = 512 << 20
_DIRECTION_TOLERANCE = 1e-5
# Channels are stacked by array index, so larger offsets would misalign the anatomy.
_CHANNEL_TOLERANCE_VOXELS = 0.1
_UNIT_TO_MM = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}


class _NiftiArrayProxy(Protocol):
    """The stored dtype, scaling, and array access exposed by NiBabel's proxy."""

    @property
    def dtype(self) -> np.dtype[np.generic]: ...

    @property
    def slope(self) -> float: ...

    @property
    def inter(self) -> float: ...

    def __array__(self, dtype: np.dtype[np.generic] | None = None, /) -> HostArray: ...

    def get_unscaled(self) -> HostArray: ...


class _Nifti1Header(Protocol):
    """Typed subset of Nifti1Header mutators for strict Pyright."""

    def set_data_dtype(self, datatype: np.dtype[np.generic] | type[np.generic]) -> None: ...

    def set_xyzt_units(self, xyz: str | None = None, t: str | None = None) -> None: ...

    def set_qform(
        self, affine: npt.NDArray[np.float64], code: int | None = None, strip_shears: bool = True
    ) -> None: ...

    def set_sform(
        self, affine: npt.NDArray[np.float64], code: int | None = None
    ) -> None: ...


_SUPPORTED_ENDINGS = {
    "NaturalImage2DIO": (".png", ".bmp", ".tif", ".tiff"),
    "SimpleITKIO": (".nii.gz", ".nrrd", ".mha", ".gipl"),
    "SimpleITKIOWithReorient": (".nii.gz", ".nrrd", ".mha", ".gipl"),
    "Tiff3DIO": (".tif", ".tiff"),
    "NibabelIO": (".nii", ".nii.gz"),
    "NibabelIOWithReorient": (".nii", ".nii.gz"),
}


def resolve_image_reader(name: str, *, file_ending: str | None = None) -> str:
    """Resolve one of nnU-Net's built-in reader/writer classes."""

    class_name = name.rsplit(".", 1)[-1]
    supported = _SUPPORTED_ENDINGS.get(class_name)
    if supported is None:
        raise ContractError(f"unsupported nnU-Net image reader {name!r}")
    if file_ending is not None and file_ending.casefold() not in supported:
        raise ContractError(
            f"nnU-Net image reader {class_name!r} does not support {file_ending!r}"
        )
    return class_name


def image_reader_output_sidecar(
    reader_name: str, segmentation_file: str | Path
) -> Path | None:
    """Return the additional geometry file emitted by a built-in writer."""

    reader = resolve_image_reader(reader_name)
    target = Path(segmentation_file)
    return target.with_suffix(".json") if reader == "Tiff3DIO" else None


def image_reader_input_sidecars(
    reader_name: str, image_files: Sequence[str | Path]
) -> tuple[Path, ...]:
    """Return reader-consumed sidecar files that change how the images are read."""

    reader = resolve_image_reader(reader_name)
    if reader != "Tiff3DIO":
        return ()
    return (_tiff_image_spacing_path(_input_paths(image_files)[0]),)


def segmentation_reader_input_sidecar(
    reader_name: str, segmentation_file: str | Path
) -> Path | None:
    """Return the reader-consumed sidecar that changes how a label map is read."""

    reader = resolve_image_reader(reader_name)
    return Path(segmentation_file).with_suffix(".json") if reader == "Tiff3DIO" else None


def read_images(
    reader_name: str,
    image_files: Sequence[str | Path],
    *,
    strict_geometry: bool = False,
) -> tuple[npt.NDArray[np.float32], dict[str, object]]:
    """Read modalities through the reader named in an nnU-Net plans file.

    Returns finite float32 data in ``(C, D, H, W)`` array order and a properties
    mapping containing spacing in that spatial order and reader-specific geometry.
    Complex input images are rejected before any real-valued conversion.
    Two-dimensional images use a singleton depth. For TIFF modalities, spacing
    comes from the first modality's case JSON sidecar, defaulting to unit spacing
    with a warning if absent. Medical-image modalities must share shape, spacing
    and, after any reorientation, voxel positions within a tenth of the smallest
    voxel spacing. With ``strict_geometry``, Nibabel channels must also share
    their original and active affines.
    """
    reader = resolve_image_reader(reader_name)
    data, properties = _read_voxels(
        reader, image_files, label_data=False, strict_geometry=strict_geometry,
    )
    return cast(npt.NDArray[np.float32], data), properties


def read_segmentation(
    reader_name: str,
    segmentation_file: str | Path,
    expected_properties: Mapping[str, object],
) -> npt.NDArray[np.int32]:
    """Read one non-negative integer label channel and check its case geometry.

    Returns contiguous int32 data in ``(1, D, H, W)`` array order. The properties
    must match ``expected_properties`` according to the selected reader's geometry
    checks; the segmentation's properties are not returned. Labels are read
    without float32 rounding and must fit the nonnegative int32 range.
    """

    reader = resolve_image_reader(reader_name)
    data, properties = _read_voxels(reader, (segmentation_file,), label_data=True)
    labels = _validated_labels(data, name="previous-stage segmentation")
    require_matching_geometry(reader, properties, expected_properties)
    return labels


def read_exported_segmentation(
    reader_name: str, segmentation_file: str | Path
) -> tuple[npt.NDArray[np.int32], dict[str, object]]:
    """Read a segmentation this package itself exported, with its own geometry.

    Unlike :func:`read_segmentation` (which validates a previous-stage
    segmentation against another case's already-known ``expected_properties``
    and discards its own), this returns the file's own geometry for a
    write-back -- the ``nnUNetv2_apply_postprocessing`` read/modify/write
    round trip, where there is no second geometry source to validate against.
    Labels must be finite, integral and within the nonnegative int32 range.
    """

    reader = resolve_image_reader(reader_name)
    data, properties = _read_voxels(reader, (segmentation_file,), label_data=True)
    return _validated_labels(data, name="segmentation"), properties


def validate_segmentation_geometry(
    reader_name: str, shape: tuple[int, ...], properties: Mapping[str, object],
) -> None:
    """Validate export shape and geometry metadata without scanning voxel values.

    NIfTI masks take their grid from the source affine, so the header spacing used
    for preprocessing may differ from the affine's voxel sizes, as in nnU-Net.
    """
    if len(shape) != 3:
        raise ContractError("export segmentation must be an integer XYZ array")
    reader = resolve_image_reader(reader_name)
    if reader in ("SimpleITKIO", "SimpleITKIOWithReorient"):
        spacing, _, _ = _sitk_spatial_geometry(properties)
        if reader == "SimpleITKIOWithReorient":
            _sitk_original_orientation(properties)
        if len(spacing) == 2 and shape[0] != 1:
            raise ContractError("2-D segmentation export requires singleton depth")
        return
    if reader == "NaturalImage2DIO":
        if shape[0] != 1:
            raise ContractError("2-D segmentation export requires singleton depth")
        return
    if reader == "Tiff3DIO":
        _three_positive_floats(properties.get("spacing"), name="TIFF spacing")
        return
    geometry = _mapping(properties.get("nibabel_stuff"), name="nibabel_stuff")
    _affine(geometry.get("original_affine"), name="Nibabel original affine")
    if reader == "NibabelIOWithReorient":
        _affine(geometry.get("reoriented_affine"), name="Nibabel reoriented affine")


def _read_voxels(
    reader: str, paths: Sequence[str | Path], *, label_data: bool, strict_geometry: bool = False,
) -> tuple[HostArray, dict[str, object]]:
    """Read modalities or one label file, preserving the label precision."""
    if reader in ("SimpleITKIO", "SimpleITKIOWithReorient"):
        return _read_sitk_images(
            paths, label_data=label_data, reorient=reader == "SimpleITKIOWithReorient"
        )
    if reader == "Tiff3DIO":
        return _read_tiff_images(paths, label_data=label_data)
    if reader == "NaturalImage2DIO":
        return _read_natural_images(paths, label_data=label_data)
    return _read_nibabel_images(
        paths, reorient=reader == "NibabelIOWithReorient", label_data=label_data,
        strict_geometry=strict_geometry,
    )


def _validated_labels(data: HostArray, *, name: str) -> npt.NDArray[np.int32]:
    """Require a single channel of finite, nonnegative int32-range integer labels."""
    kind = data.dtype.kind
    if data.shape[0] != 1 or kind not in "biuf" or (
        kind == "f" and (not np.isfinite(data).all() or not np.equal(data, np.rint(data)).all())
    ):
        raise ContractError(f"{name} must contain integer labels")
    values = cast(npt.NDArray[np.bool_ | np.integer | np.floating], data)
    if kind in "if" and values.min(initial=0) < 0:
        raise ContractError(f"{name} labels must be non-negative")
    if int(values.max(initial=0)) > np.iinfo(np.int32).max:
        raise ContractError(f"{name} labels must fit in int32")
    return data.astype(np.int32, order="C", subok=False, copy=True)


def write_segmentation(
    reader_name: str,
    segmentation: HostArray,
    output_file: str | Path,
    properties: Mapping[str, object],
    *,
    overwrite: bool,
) -> Path | None:
    """Write a label map through the model folder's configured writer.

    ``segmentation`` is a three-dimensional integer array in reader spatial
    order, with a singleton first axis for 2-D images. Labels must be between
    0 and 65535; output uses uint8 when the maximum is below 255, otherwise
    uint16. Reader-specific properties supply the output geometry.
    Returns the path of the TIFF geometry JSON sidecar, or ``None`` for other
    writers. If ``overwrite`` is false, an existing image or sidecar is rejected.
    Parent directories are created by the selected writer.
    """

    reader = resolve_image_reader(reader_name)
    target = Path(output_file)
    sidecar = image_reader_output_sidecar(reader, target)
    outputs = (target,) if sidecar is None else (target, sidecar)
    existing = [path for path in outputs if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise ContractError(f"segmentation output already exists: {existing}")
    if any((path.exists() or path.is_symlink()) and not path.is_file() for path in outputs):
        raise ContractError("segmentation output path is not a file")
    if reader in ("SimpleITKIO", "SimpleITKIOWithReorient"):
        _write_sitk_segmentation(
            segmentation, target, properties, reorient=reader == "SimpleITKIOWithReorient"
        )
    elif reader == "NaturalImage2DIO":
        _write_natural_segmentation(segmentation, target)
    elif reader == "Tiff3DIO":
        if sidecar is None:
            raise ContractError("TIFF writer unexpectedly lacks a sidecar")
        _write_tiff_segmentation(segmentation, target, sidecar, properties)
    else:
        _write_nibabel_segmentation(
            segmentation,
            target,
            properties,
            reorient=reader == "NibabelIOWithReorient",
        )
    return sidecar


def _read_sitk_images(
    image_files: Sequence[str | Path], *, label_data: bool, reorient: bool = False,
) -> tuple[HostArray, dict[str, object]]:
    """Read co-registered SimpleITK files into ``(C, Z, Y, X)`` host arrays.

    Each 2-D file becomes one channel with a singleton Z axis and the upstream
    placeholder spacing ``(max_spacing * 999, sy, sx)``; 4-D files already carry
    channels. Spacing is reversed from SimpleITK's (x, y, z) to nnU-Net's (z, y, x).
    All files must share shape, spacing and voxel positions. The first file's spacing,
    origin and direction are kept under ``sitk_stuff`` for export. When ``reorient`` is
    true (``SimpleITKIOWithReorient``), each image is reoriented to RAS with SimpleITK
    ``DICOMOrient`` and the first file's orientation code is saved for write-back.
    """

    paths = _input_paths(image_files)
    sitk = None
    arrays: list[HostArray] = []
    spacings: list[tuple[float, ...]] = []
    origins: list[tuple[float, ...]] = []
    directions: list[tuple[float, ...]] = []
    original_orientation: str | None = None
    nnunet_spacings: list[tuple[float, float, float]] = []
    for path in paths:
        fast = None if reorient else _try_read_sitk_nifti_fast(path, label_data=label_data)
        if fast is not None:
            array, spacing, origin, direction, nnunet_spacing = fast
        else:
            if sitk is None:
                sitk = import_module("SimpleITK")
            try:
                image = sitk.ReadImage(str(path))
            except RuntimeError as error:
                raise ContractError(f"SimpleITK cannot read {path.name}: {error}") from error
            if image.GetNumberOfComponentsPerPixel() != 1:
                raise ContractError(
                    f"SimpleITK input {path.name} must be scalar, "
                    f"got {image.GetNumberOfComponentsPerPixel()} components per pixel"
                )
            if reorient:
                if image.GetDimension() != 3:
                    raise ContractError(
                        f"SimpleITKIOWithReorient requires 3-D inputs, "
                        f"got {image.GetDimension()}-D"
                    )
                if original_orientation is None:
                    original_orientation = str(
                        sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
                            image.GetDirection()
                        )
                    )
                image = sitk.DICOMOrient(image, "RAS")
            spacing = tuple(float(value) for value in image.GetSpacing())
            origin = tuple(float(value) for value in image.GetOrigin())
            direction = tuple(float(value) for value in image.GetDirection())
            array = np.asarray(sitk.GetArrayFromImage(image))
            if array.ndim == 2:
                array = array[None, None]
                maximum = max(spacing)
                nnunet_spacing = (maximum * 999, *reversed(spacing))
            elif array.ndim == 3:
                array = array[None]
                nnunet_spacing = tuple(reversed(spacing))
            elif array.ndim == 4:
                nnunet_spacing = tuple(reversed(spacing))[1:]
            else:
                raise ContractError(
                    f"SimpleITK input {path.name} must be 2-D, 3-D, or 4-D, "
                    f"got {array.ndim}-D"
                )
        arrays.append(array)
        spacings.append(spacing)
        origins.append(origin)
        directions.append(direction)
        nnunet_spacings.append(cast(tuple[float, float, float], nnunet_spacing))
    _require_same_shapes(arrays)
    _require_same_spacings(spacings)
    _require_same_positions(
        [_sitk_grid(*grid) for grid in zip(spacings, origins, directions, strict=True)],
        arrays[0].shape, paths,
    )
    data = arrays[0] if label_data else _stack_finite(arrays)
    sitk_stuff: dict[str, object] = {
        "spacing": spacings[0],
        "origin": origins[0],
        "direction": directions[0],
    }
    if original_orientation is not None:
        sitk_stuff["original_orientation"] = original_orientation
    properties: dict[str, object] = {
        "sitk_stuff": sitk_stuff,
        "spacing": nnunet_spacings[0],
    }
    return data, properties


def _sitk_nifti_affine(
    spacing: tuple[float, ...],
    origin: tuple[float, ...],
    direction: tuple[float, ...],
) -> npt.NDArray[np.float64] | None:
    """Build ITK's LPS-to-RAS NIfTI affine for 2-D/3-D orthonormal SimpleITK geometry."""
    dimensions = len(spacing)
    if dimensions not in (2, 3) or any(value <= 0 for value in spacing):
        return None
    matrix = np.asarray(direction, dtype=np.float64).reshape(dimensions, dimensions)
    if not np.allclose(matrix.T @ matrix, np.eye(dimensions), rtol=0.0, atol=1e-4):
        return None
    rot = np.eye(3, dtype=np.float64)
    if dimensions == 3:
        rot = np.diag((-1.0, -1.0, 1.0)) @ matrix
        scale = np.asarray(spacing, dtype=np.float64)
        translation = np.array([-origin[0], -origin[1], origin[2]], dtype=np.float64)
    else:
        rot[:2, :2] = -matrix
        scale = np.array([spacing[0], spacing[1], 1.0], dtype=np.float64)
        translation = np.array([-origin[0], -origin[1], 0.0], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot * scale[None, :]
    affine[:3, 3] = translation
    return affine


def _write_sitk_segmentation(
    segmentation: HostArray,
    target: Path,
    properties: Mapping[str, object],
    *,
    reorient: bool = False,
) -> None:
    """Write a label volume with the geometry stored in ``properties["sitk_stuff"]``.

    ``segmentation`` is ``(Z, Y, X)``. Two-dimensional geometry requires Z == 1.
    Output is compressed. When ``reorient`` is true, the label image is oriented
    back to ``sitk_stuff["original_orientation"]`` before saving.
    """
    labels = _output_labels(segmentation)
    spacing, origin, direction = _sitk_spatial_geometry(properties)
    original_orientation = _sitk_original_orientation(properties) if reorient else None
    dimensions = len(spacing)
    if dimensions == 2:
        if labels.shape[0] != 1:
            raise ContractError("2-D segmentation export requires singleton depth")
        labels = labels[0]
    if not reorient and target.name.casefold().endswith(".nii.gz"):
        affine = _sitk_nifti_affine(spacing, origin, direction)
        if affine is not None:
            voxels = labels.transpose(2, 1, 0) if dimensions == 3 else labels.T
            nibabel = import_module("nibabel")
            image = cast("Nifti1Image", nibabel.Nifti1Image(voxels, affine))
            header = cast(_Nifti1Header, image.header)
            header.set_data_dtype(voxels.dtype)
            header.set_xyzt_units("mm", "sec")
            header.set_qform(affine, code=1)
            header.set_sform(affine, code=1)
            target.parent.mkdir(parents=True, exist_ok=True)
            save_nifti(image, target)
            return
    sitk = import_module("SimpleITK")
    image = sitk.GetImageFromArray(labels)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)
    if original_orientation is not None:
        image = sitk.DICOMOrient(image, original_orientation)
    target.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(target), True)


def _read_natural_images(
    image_files: Sequence[str | Path], *, label_data: bool = False,
) -> tuple[HostArray, dict[str, object]]:
    """Read PNG/BMP/TIFF slices as ``(C, 1, H, W)``; RGB(A) maps to channels.

    No physical spacing exists, so the upstream placeholder ``(999, 1, 1)`` is used.
    """
    paths = _input_paths(image_files)
    image_io = import_module("skimage.io")
    arrays: list[HostArray] = []
    for path in paths:
        array = np.asarray(image_io.imread(str(path)))
        if array.ndim == 3:
            if int(array.shape[-1]) not in (3, 4):
                raise ContractError(
                    f"natural image {path.name} must have RGB or RGBA channels"
                )
            arrays.append(array.transpose(2, 0, 1)[:, None])
        elif array.ndim == 2:
            arrays.append(array[None, None])
        else:
            raise ContractError(
                f"natural image {path.name} must be 2-D grayscale, RGB, or RGBA"
            )
    _require_same_shapes(arrays)
    return (arrays[0] if label_data else _stack_finite(arrays)), {
        "spacing": (999.0, 1.0, 1.0)
    }


def _write_natural_segmentation(segmentation: HostArray, target: Path) -> None:
    """Write a singleton-depth label map as a 2D image."""
    labels = _output_labels(segmentation)
    if labels.shape[0] != 1:
        raise ContractError("2-D segmentation export requires singleton depth")
    target.parent.mkdir(parents=True, exist_ok=True)
    output = labels[0]
    if target.suffix.casefold() in (".tif", ".tiff"):
        tifffile = import_module("tifffile")
        tifffile.imwrite(str(target), output, compression="packbits")
    else:
        image_io = import_module("skimage.io")
        image_io.imsave(str(target), output, check_contrast=False)


def _read_tiff_images(
    image_files: Sequence[str | Path], *, label_data: bool,
) -> tuple[HostArray, dict[str, object]]:
    """Read TIFF voxels and the modality or segmentation spacing sidecar."""
    paths = _input_paths(image_files)
    arrays = [_read_tiff_array(path)[None] for path in paths]
    _require_same_shapes(arrays)
    sidecar = paths[0].with_suffix(".json") if label_data else _tiff_image_spacing_path(paths[0])
    spacing = _read_tiff_spacing(sidecar)
    data = arrays[0] if label_data else _stack_finite(arrays)
    return data, {"spacing": spacing}


def _read_tiff_array(path: Path) -> HostArray:
    """Read a TIFF volume, rejecting arrays that are not three-dimensional."""
    tifffile = import_module("tifffile")
    array = np.asarray(tifffile.imread(str(path)))
    if array.ndim != 3:
        raise ContractError(f"TIFF input {path.name} must be 3-D")
    return array


def _tiff_image_spacing_path(path: Path) -> Path:
    """Derive the shared spacing JSON path from a four-digit modality filename."""
    stem = path.stem
    if (
        len(stem) < 6
        or stem[-5] != "_"
        or not (stem[-4:].isascii() and stem[-4:].isdecimal())
    ):
        raise ContractError(
            f"TIFF modality {path.name} must end in a four-digit channel suffix"
        )
    return path.with_name(f"{stem[:-5]}.json")


def _read_tiff_spacing(path: Path) -> tuple[float, float, float]:
    """Read ``{"spacing": [z, y, x]}`` from the JSON sidecar.

    A missing sidecar warns and falls back to upstream's ``(1, 1, 1)``; a
    malformed one raises ``ContractError``.
    """
    if not path.is_file():
        warnings.warn(
            f"TIFF spacing sidecar {path.name} is missing; using upstream default (1, 1, 1)",
            RuntimeWarning,
            stacklevel=2,
        )
        return (1.0, 1.0, 1.0)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractError(f"TIFF spacing sidecar is invalid: {path}") from error
    root = _mapping(payload, name="TIFF spacing sidecar")
    return _three_positive_floats(root.get("spacing"), name="TIFF spacing")


def _write_tiff_segmentation(
    segmentation: HostArray,
    target: Path,
    sidecar: Path,
    properties: Mapping[str, object],
) -> None:
    """Write a zlib-compressed TIFF and the JSON spacing sidecar read back on load."""
    labels = _output_labels(segmentation)
    spacing = _three_positive_floats(
        properties.get("spacing"), name="TIFF spacing"
    )
    tifffile = import_module("tifffile")
    target.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(target),
        data=labels,
        compression="zlib",
        photometric="minisblack",
    )
    sidecar.write_text(
        json.dumps({"spacing": list(spacing)}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _read_nibabel_images(
    image_files: Sequence[str | Path],
    *,
    reorient: bool,
    label_data: bool = False,
    strict_geometry: bool = False,
) -> tuple[HostArray, dict[str, object]]:
    """Read 3-D NIfTI files as ``(C, Z, Y, X)`` (nibabel's x, y, z transposed).

    With ``reorient`` volumes are first brought to the closest canonical (RAS+)
    axis order; both original and reoriented affines are stored under
    ``nibabel_stuff`` so export can restore the source orientation. Spacing is the
    header zooms reversed to (z, y, x). Shape, spacing and voxel positions must match
    across files.
    """
    paths = _input_paths(image_files)
    narrow_wide = not label_data and len(paths) > 1
    arrays, original_affines, active_affines, spacings = zip(
        *(_read_nifti_channel(path, reorient=reorient, narrow_wide=narrow_wide)
          for path in paths),
        strict=True,
    )
    _require_same_shapes(arrays)
    _require_same_spacings(spacings)
    if strict_geometry:
        for name, grids in (("original", original_affines), ("reoriented", active_affines)):
            if any(not _same_affine(grids[0], grid) for grid in grids[1:]):
                raise ContractError(f"input modalities have different {name} affine")
    _require_same_positions(active_affines, arrays[0].shape, paths)
    geometry: dict[str, object] = {"original_affine": original_affines[0]}
    if reorient:
        geometry["reoriented_affine"] = active_affines[0]
    return (arrays[0] if label_data else _stack_finite(arrays)), {
        "nibabel_stuff": geometry,
        "spacing": spacings[0],
    }


def _read_nifti_channel(
    path: Path, *, reorient: bool, narrow_wide: bool,
) -> tuple[HostArray, npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[float, float, float]]:
    """Read a channel while its compressed stream and original header are available."""
    nibabel = import_module("nibabel")

    def read(
        image: Nifti1Image | Nifti2Image,
    ) -> tuple[HostArray, npt.NDArray[np.float64],
               npt.NDArray[np.float64], tuple[float, float, float]]:
        if int(image.ndim) != 3:
            raise ContractError(f"Nibabel input {path.name} must be 3-D")
        if np.dtype(image.get_data_dtype()).kind == "c":
            raise ContractError("input images must contain real values")
        original_affine = _affine(image.affine, name=f"{path.name} affine")
        active_image = nibabel.as_closest_canonical(image) if reorient else image
        active_affine = _affine(
            active_image.affine, name=f"{path.name} reoriented affine"
        )
        zooms = tuple(float(value) for value in active_image.header.get_zooms())
        spacing = _three_positive_floats(
            zooms[::-1], name=f"{path.name} spacing"
        )
        source: object = active_image.dataobj
        unscaled: HostArray | _NiftiArrayProxy | None = None
        if isinstance(source, np.ndarray):
            unscaled = cast(HostArray, source)
        elif isinstance(source, nibabel.arrayproxy.ArrayProxy):
            proxy = cast(_NiftiArrayProxy, source)
            if proxy.slope == 1 and proxy.inter == 0:
                unscaled = proxy
        # Binary64 can represent these inputs exactly. Keep their native size
        # until stacking or checking label range, including unscaled int32 labels.
        if unscaled is not None and (
            (unscaled.dtype.kind == "f" and unscaled.dtype.itemsize <= 8)
            or (unscaled.dtype.kind in "iu" and unscaled.dtype.itemsize <= 4)
        ):
            values = np.asanyarray(unscaled)
        else:
            values = np.asarray(cast(HostArray, active_image.get_fdata(caching="unchanged")))
        # Release binary64 intermediates before reading the next modality.
        if narrow_wide and values.dtype.itemsize > 4:
            values = values.astype(np.float32)
        return values.transpose(2, 1, 0)[None], original_affine, active_affine, spacing

    image = nibabel.load(str(path))
    if type(image) in (nibabel.Nifti1Image, nibabel.Nifti2Image):
        fast = _decompress_nifti_gz_image(path, cast("Nifti1Image | Nifti2Image", image))
        if fast is not None:
            return read(fast)
    return read(image)


def _decompress_nifti_gz_image(
    path: Path, image: Nifti1Image | Nifti2Image, *, compressed_bytes: int | None = None,
) -> Nifti1Image | Nifti2Image | None:
    """Decode single-member ``.nii.gz`` payloads with imagecodecs when in block bounds."""
    if not path.name.casefold().endswith(".nii.gz"):
        return None
    if compressed_bytes is None:
        compressed_bytes = path.stat().st_size
    offset = getattr(image.dataobj, "offset", None)
    if not isinstance(offset, int) or isinstance(offset, bool):
        return None
    voxel_bytes = prod(map(int, image.shape)) * np.dtype(image.get_data_dtype()).itemsize
    payload_bytes = offset + voxel_bytes
    if not (
        _MIN_BLOCK_GZIP_BYTES <= compressed_bytes <= _MAX_BLOCK_GZIP_BYTES
        and 0 < payload_bytes <= _MAX_BLOCK_GZIP_BYTES
    ):
        return None
    codecs = import_module("imagecodecs")
    if not codecs.GZIP.available:
        return None
    try:
        with path.open("rb") as stream:
            payload = codecs.gzip_decode(stream.read(compressed_bytes), out=payload_bytes)
    except codecs.DeflateError:
        # The block codec reads one member. NiBabel handles concatenated streams.
        return None
    if len(payload) != payload_bytes:
        return None
    return image.from_bytes(payload)


def _try_read_sitk_nifti_fast(
    path: Path, *, label_data: bool,
) -> tuple[
    HostArray,
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, float, float],
] | None:
    """Read ITK-equivalent 3-D ``.nii.gz`` volumes via imagecodecs when unambiguous."""
    if not path.name.casefold().endswith(".nii.gz") or os.environ.get("ITK_NIFTI_SFORM_PERMISSIVE"):
        return None
    compressed_bytes = path.stat().st_size
    if not (_MIN_BLOCK_GZIP_BYTES <= compressed_bytes <= _MAX_BLOCK_GZIP_BYTES):
        return None
    nibabel = import_module("nibabel")
    from nibabel.filebasedimages import ImageFileError
    from nibabel.spatialimages import HeaderDataError

    try:
        image = nibabel.load(str(path))
    except (OSError, EOFError, ValueError, ZlibError, ImageFileError, HeaderDataError):
        return None
    if type(image) is not nibabel.Nifti1Image:
        return None
    if int(image.ndim) != 3 or min(map(int, image.shape)) < 1:
        return None
    data_dtype = np.dtype(image.get_data_dtype())
    if data_dtype.kind not in "iuf":
        return None
    source: object = image.dataobj
    if not isinstance(source, nibabel.arrayproxy.ArrayProxy):
        return None
    proxy = cast(_NiftiArrayProxy, source)
    scaled = proxy.slope != 1 or proxy.inter != 0
    if scaled and (
        label_data
        or data_dtype.kind not in "iu"
        or data_dtype.itemsize > 2
        or not (math.isfinite(proxy.slope) and math.isfinite(proxy.inter))
    ):
        return None
    header = image.header
    unit_code = int(header["xyzt_units"]) & 0x07
    scale = _UNIT_TO_MM.get(unit_code)
    if scale is None:
        return None
    pixdim = np.asarray(header["pixdim"][1:4], dtype=np.float64) * scale
    if pixdim.shape != (3,) or not np.isfinite(pixdim).all() or np.any(pixdim <= 0):
        return None
    qform_code = int(header["qform_code"])
    sform_code = int(header["sform_code"])
    affine: npt.NDArray[np.float64] | None
    if sform_code > 0:
        sform = np.asarray(header.get_sform(coded=False), dtype=np.float64)
        if qform_code > 0 and not np.allclose(
            sform[:3, :] * scale,
            np.asarray(header.get_qform(coded=False), dtype=np.float64)[:3, :] * scale,
            rtol=0.0,
            atol=1e-6,
        ):
            return None
        affine = sform
    elif qform_code > 0:
        affine = np.asarray(header.get_qform(coded=False), dtype=np.float64)
    else:
        affine = None
    if affine is not None:
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            return None
        lps = np.diag((-1.0, -1.0, 1.0)) @ affine[:3, :3] * scale
        zooms = np.linalg.norm(lps, axis=0)
        if np.any(zooms <= 0) or not np.allclose(zooms, pixdim, rtol=0.0, atol=1e-6):
            return None
        rot = lps / zooms[None, :]
        if not np.allclose(rot.T @ rot, np.eye(3), rtol=0.0, atol=1e-4):
            return None
        origin = (
            float(-affine[0, 3] * scale),
            float(-affine[1, 3] * scale),
            float(affine[2, 3] * scale),
        )
        direction = tuple(float(value) for value in rot.ravel())
    else:
        origin = (0.0, 0.0, 0.0)
        # ITK uses an identity LPS direction when neither spatial form is set.
        direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    fast_image = _decompress_nifti_gz_image(
        path, cast("Nifti1Image | Nifti2Image", image), compressed_bytes=compressed_bytes,
    )
    if fast_image is None:
        return None
    if scaled:
        unscaled = np.asanyarray(cast(_NiftiArrayProxy, fast_image.dataobj).get_unscaled())
        # ITK applies the header scaling in double precision before the float32 cast.
        # Scale in bounded Z slabs so large volumes avoid a full float64 allocation.
        values = np.empty(unscaled.shape, dtype=np.float32)
        plane_bytes = max(1, int(unscaled.shape[0]) * int(unscaled.shape[1]) * 8)
        slab_slices = max(1, (16 << 20) // plane_bytes)
        depth = int(unscaled.shape[2])
        for start in range(0, depth, slab_slices):
            end = min(start + slab_slices, depth)
            slab = unscaled[..., start:end].astype(np.float64)
            slab *= proxy.slope
            slab += proxy.inter
            values[..., start:end] = slab.astype(np.float32)
    else:
        values = np.asanyarray(fast_image.dataobj)
    spacing = tuple(float(value) for value in pixdim)
    nnunet_spacing = (spacing[2], spacing[1], spacing[0])
    return values.transpose(2, 1, 0)[None], spacing, origin, direction, nnunet_spacing


def nifti_label_image(
    segmentation: HostArray, original_affine: npt.NDArray[np.float64], *,
    reoriented_affine: npt.NDArray[np.float64] | None = None,
) -> Nifti1Image:
    """Store ZYX labels in a NIfTI image on the source voxel grid."""
    nibabel = import_module("nibabel")
    labels = _output_labels(segmentation).transpose(2, 1, 0)
    image = nibabel.Nifti1Image(
        labels, reoriented_affine if reoriented_affine is not None else original_affine,
    )
    if reoriented_affine is not None:
        orientation = import_module("nibabel.orientations")
        transform = orientation.ornt_transform(
            orientation.axcodes2ornt("RAS"), orientation.io_orientation(original_affine),
        )
        image = image.as_reoriented(transform)
    return cast("Nifti1Image", image)


def _write_nibabel_segmentation(
    segmentation: HostArray,
    target: Path,
    properties: Mapping[str, object],
    *,
    reorient: bool,
) -> None:
    """Write ``(Z, Y, X)`` labels as NIfTI, undoing the reading reorientation.

    With ``reorient`` the volume carries the reoriented affine and is reoriented
    back to the source axis order; a warning is issued if the resulting affine
    differs from the stored original.
    """
    geometry = _mapping(properties.get("nibabel_stuff"), name="nibabel_stuff")
    original_affine = _affine(
        geometry.get("original_affine"), name="Nibabel original affine"
    )
    reoriented_affine = (
        _affine(geometry.get("reoriented_affine"), name="Nibabel reoriented affine")
        if reorient else None
    )
    image = nifti_label_image(segmentation, original_affine, reoriented_affine=reoriented_affine)
    if geometry.get("unit") == "mm":
        cast(_Nifti1Header, image.header).set_xyzt_units("mm")
    output_affine = image.affine
    if reorient and (output_affine is None or not _same_affine(original_affine, output_affine)):
        warnings.warn(
            f"restored Nibabel affine does not match the source for {target.name}",
            RuntimeWarning, stacklevel=2,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    save_nifti(image, target)


def _input_paths(image_files: Sequence[str | Path]) -> tuple[Path, ...]:
    """Require at least one existing input image file."""
    paths = tuple(Path(path) for path in image_files)
    if not paths:
        raise ContractError("raw prediction requires at least one image file")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise ContractError(f"input image files do not exist: {missing}")
    return paths


def _stack_finite(arrays: Sequence[HostArray]) -> npt.NDArray[np.float32]:
    """Stack real input modalities as float32 and reject nonfinite values."""
    if any(array.dtype.kind == "c" for array in arrays):
        raise ContractError("input images must contain real values")
    data = np.vstack(arrays, dtype=np.float32, casting="unsafe")
    # Every integer through uint64 converts to a finite float32.
    integral = all(array.dtype.kind in "biu" and array.dtype.itemsize <= 8 for array in arrays)
    if not integral and any(not np.isfinite(channel).all() for channel in data):
        raise ContractError("input images contain non-finite values")
    return data


def _require_same_shapes(arrays: Sequence[HostArray]) -> None:
    """Reject input modalities with different array shapes."""
    shapes = [array.shape for array in arrays]
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ContractError(f"input modalities have different shapes: {shapes}")


def _require_same_spacings(spacings: Sequence[tuple[float, ...]]) -> None:
    """Reject input modalities with different voxel spacings."""
    if any(not _same_spacing(spacings[0], spacing) for spacing in spacings[1:]):
        raise ContractError("input modalities have different spacing")


def _sitk_grid(
    spacing: tuple[float, ...], origin: tuple[float, ...], direction: tuple[float, ...],
) -> npt.NDArray[np.float64]:
    """Return the ``(axes, axes + 1)`` index-to-world matrix of the spatial axes."""
    axes = min(len(spacing), 3)
    matrix = np.asarray(direction, dtype=np.float64).reshape(len(spacing), -1)[:axes, :axes]
    return np.column_stack((matrix * np.asarray(spacing[:axes]), origin[:axes]))


def _require_same_positions(
    grids: Sequence[npt.NDArray[np.float64]], shape: tuple[int, ...], paths: Sequence[Path],
) -> None:
    """Reject modalities whose voxels lie apart from the first modality's.

    ``grids`` hold index-to-world matrices in (x, y, z) index order and ``shape`` is the
    ``(C, Z, Y, X)`` array shape. The offset between two grids is largest at a corner.
    """
    if len(grids) == 1:
        return
    first = grids[0][:3]
    axes = first.shape[1] - 1
    corners = np.array([
        (*corner, 1) for corner in product(*((0, size - 1) for size in shape[:0:-1][:axes]))
    ], dtype=np.float64)
    limit = _CHANNEL_TOLERANCE_VOXELS * np.linalg.norm(first[:, :axes], axis=0).min()
    for path, grid in zip(paths[1:], grids[1:], strict=True):
        if np.linalg.norm(corners @ (grid[:3] - first).T, axis=1).max() > limit:
            raise ContractError(
                f"input modalities have different voxel positions: {paths[0].name}, {path.name}"
            )


def _same_spacing(left: npt.ArrayLike, right: npt.ArrayLike) -> bool:
    """Compare voxel spacings with nnU-Net's ``np.allclose`` defaults."""
    return np.shape(left) == np.shape(right) and bool(np.allclose(left, right))


def _same_origin(left: npt.ArrayLike, right: npt.ArrayLike, spacing: npt.ArrayLike) -> bool:
    """Allow a thousandth of the smallest voxel side plus float32 rounding.

    A tolerance relative to the origin alone would accept larger shifts farther from it.
    """
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    if first.shape != second.shape:
        return False
    voxel = float(np.asarray(spacing, dtype=np.float64).min())
    rounding = 2 * np.finfo(np.float32).eps * np.maximum(np.abs(first), np.abs(second))
    return bool(np.all(np.abs(first - second) <= 1e-3 * voxel + rounding))


def _same_direction(left: npt.ArrayLike, right: npt.ArrayLike) -> bool:
    """Compare direction cosines, allowing 0.005 voxels of drift across 512 voxels."""
    return np.shape(left) == np.shape(right) and bool(
        np.allclose(left, right, rtol=0.0, atol=_DIRECTION_TOLERANCE)
    )


def _same_affine(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> bool:
    """Apply the direction and origin tolerances to two voxel-to-world matrices."""
    zooms = np.linalg.norm(left[:3, :3], axis=0)
    drift = np.abs(left[:3, :3] - right[:3, :3])
    return bool(np.all(drift <= _DIRECTION_TOLERANCE * zooms)) and _same_origin(
        left[:3, 3], right[:3, 3], zooms
    )


def require_matching_geometry(
    reader: str,
    actual: Mapping[str, object],
    expected: Mapping[str, object],
) -> None:
    """Require physical geometry in the reader's canonical coordinate convention."""

    reader = resolve_image_reader(reader)
    if reader in ("SimpleITKIO", "SimpleITKIOWithReorient"):
        spacing, origin, direction = _sitk_spatial_geometry(actual)
        expected_spacing, expected_origin, expected_direction = _sitk_spatial_geometry(expected)
        for name, same in (
            ("spacing", _same_spacing(spacing, expected_spacing)),
            ("origin", _same_origin(origin, expected_origin, expected_spacing)),
            ("direction", _same_direction(direction, expected_direction)),
        ):
            if not same:
                raise ContractError(f"segmentation has different {name}")
        if reader == "SimpleITKIOWithReorient" and (
            _sitk_original_orientation(actual) != _sitk_original_orientation(expected)
        ):
            raise ContractError("segmentation has different orientation")
        return
    if not reader.startswith("NibabelIO"):
        actual_spacing = _three_positive_floats(actual.get("spacing"), name="spacing")
        expected_spacing = _three_positive_floats(expected.get("spacing"), name="spacing")
        if not _same_spacing(actual_spacing, expected_spacing):
            raise ContractError("segmentation has different spacing")
        return
    # A mask's header spacing comes from its affine and can differ from the image's.
    actual_geometry = _mapping(actual.get("nibabel_stuff"), name="nibabel_stuff")
    expected_geometry = _mapping(expected.get("nibabel_stuff"), name="nibabel_stuff")
    keys = (
        ("original_affine", "reoriented_affine")
        if reader == "NibabelIOWithReorient"
        else ("original_affine",)
    )
    for key in keys:
        if not _same_affine(
            _affine(actual_geometry.get(key), name=key),
            _affine(expected_geometry.get(key), name=key),
        ):
            raise ContractError(
                f"segmentation has different {key.replace('_', ' ')}"
            )


def _affine(value: object, *, name: str) -> npt.NDArray[np.float64]:
    """Parse a finite 4 by 4 affine matrix."""
    affine = np.asarray(value, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ContractError(f"{name} must be a finite 4x4 matrix")
    return affine


def _output_labels(segmentation: HostArray) -> StoredLabels:
    """Validate a 3D label map and narrow directly to the writer's label dtype."""
    raw_labels = np.asarray(segmentation)
    if raw_labels.ndim != 3 or not np.issubdtype(raw_labels.dtype, np.integer):
        raise ContractError("export segmentation must be an integer XYZ array")
    labels = cast(npt.NDArray[np.integer], raw_labels)
    maximum = int(labels.max(initial=0))
    if maximum > np.iinfo(np.uint16).max:
        raise ContractError("export segmentation labels must fit in uint16")
    if labels.dtype.kind == "i" and labels.min(initial=0) < 0:
        raise ContractError("export segmentation labels must be non-negative")
    return labels.astype(_label_storage_type(maximum), copy=False)


def _label_storage_type(maximum: int) -> type[np.uint8] | type[np.uint16]:
    """Use the pinned nnU-Net writer's cutoff at label 255."""
    return np.uint8 if maximum < 255 else np.uint16


def _positive_float_tuple(value: object, *, name: str) -> tuple[float, ...]:
    """Parse a numeric tuple and require every value to be positive."""
    values = _float_tuple(value, name=name)
    if any(item <= 0 for item in values):
        raise ContractError(f"{name} must contain positive numbers")
    return values


def _three_positive_floats(
    value: object, *, name: str
) -> tuple[float, float, float]:
    """Require exactly three positive numeric values."""
    values = _positive_float_tuple(value, name=name)
    if len(values) != 3:
        raise ContractError(f"{name} must contain three values")
    return values[0], values[1], values[2]


def _sitk_spatial_geometry(
    properties: Mapping[str, object],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Validate and return ``(spacing, origin, direction)`` from ``sitk_stuff``.

    4-D geometry (modality as the fourth axis) is reduced to its spatial 3-D part
    and must not couple modalities to spatial axes.
    """
    geometry = _mapping(properties.get("sitk_stuff"), name="sitk_stuff")
    spacing = _positive_float_tuple(geometry.get("spacing"), name="SimpleITK spacing")
    origin = _float_tuple(geometry.get("origin"), name="SimpleITK origin")
    direction = _float_tuple(geometry.get("direction"), name="SimpleITK direction")
    dimensions = len(spacing)
    if dimensions not in (2, 3, 4) or len(origin) != dimensions:
        raise ContractError("SimpleITK geometry must be 2-D, 3-D, or 4-D")
    if len(direction) != dimensions * dimensions:
        raise ContractError("SimpleITK direction rank does not match its geometry")
    if dimensions < 4:
        return spacing, origin, direction
    matrix = np.asarray(direction, dtype=np.float64).reshape(4, 4)
    if not np.allclose(matrix[:3, 3], 0) or not np.allclose(matrix[3, :3], 0):
        raise ContractError(
            "4-D SimpleITK geometry couples modalities to spatial axes"
        )
    return spacing[:3], origin[:3], tuple(matrix[:3, :3].ravel())


def _sitk_original_orientation(properties: Mapping[str, object]) -> str:
    """Validate and return the SimpleITK orientation code saved by SimpleITKIOWithReorient."""
    geometry = _mapping(properties.get("sitk_stuff"), name="sitk_stuff")
    value = geometry.get("original_orientation")
    if not isinstance(value, str) or not value.strip():
        raise ContractError("SimpleITKIOWithReorient requires original_orientation")
    return value


def _float_tuple(value: object, *, name: str) -> tuple[float, ...]:
    """Parse a sequence of finite numeric metadata values."""
    if not isinstance(value, list | tuple):
        raise ContractError(f"{name} must be an array")
    result: list[float] = []
    for item in cast(Sequence[object], value):
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ContractError(f"{name} must contain numbers")
        result.append(parse_number(item, name=name))
    return tuple(result)
