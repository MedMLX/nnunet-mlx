"""Pure NumPy/NiBabel geometry, canonicalization, zoom, cropping, and restoration for SIAM v4.

Reproduces upstream SIAM's TorchIO ``ToCanonical``, ``_canonical_to_original``,
``_auto_zoom``, ``_input_spacing``, ``CropOrPad(mask_name) + Pad(4) +
EnsureShapeMultiple(2)``, and nearest-neighbor grid resampling without importing
Torch or TorchIO.
"""

from __future__ import annotations

import io
import os
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from medmlx_core.errors import InvalidInputError
from medmlx_core.postprocess import binary_mask_slices
from medmlx_core.volumes import save_nifti

from nnunet_mlx.errors import ContractError

AUTO_ZOOM_RANGE: tuple[float, float] = (0.7, 1.3)
AUTO_ZOOM_ISOTROPY_TOL: float = 0.05


_SPATIAL_UNIT_SCALE_TO_MM: dict[str, float] = {
    "unknown": 1.0,
    "mm": 1.0,
    "meter": 1000.0,
    "micron": 1e-3,
}


class _NiftiHeader(Protocol):
    def get_zooms(self) -> tuple[float, ...]: ...
    def get_xyzt_units(self) -> tuple[str, str]: ...
    def set_xyzt_units(
        self, xyz: str | int | None = ..., t: str | int | None = ...
    ) -> None: ...


class _NiftiImage(Protocol):
    shape: tuple[int, ...]
    ndim: int
    affine: npt.NDArray[np.float64]
    dataobj: object
    header: _NiftiHeader

    def get_fdata(self, dtype: object = ...) -> npt.NDArray[np.floating]: ...
    def to_filename(self, filename: Path) -> None: ...
    def to_stream(self, io_obj: io.IOBase) -> None: ...
    def set_filename(self, filename: str) -> None: ...


class _Nibabel(Protocol):
    def load(self, filename: str | Path) -> _NiftiImage: ...
    def Nifti1Image(
        self, dataobj: npt.NDArray[np.generic], affine: npt.NDArray[np.float64]
    ) -> _NiftiImage: ...
    def aff2axcodes(self, aff: npt.NDArray[np.float64]) -> tuple[str, ...]: ...


class _Orientations(Protocol):
    def io_orientation(self, affine: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
    def axcodes2ornt(self, axcodes: tuple[str, ...]) -> npt.NDArray[np.float64]: ...
    def ornt_transform(
        self, start_ornt: npt.NDArray[np.float64], end_ornt: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]: ...
    def apply_orientation(
        self, arr: npt.NDArray[np.generic], ornt: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.generic]: ...
    def inv_ornt_aff(
        self, ornt: npt.NDArray[np.float64], shape: tuple[int, ...]
    ) -> npt.NDArray[np.float64]: ...


def _nib() -> _Nibabel:
    return cast(_Nibabel, import_module("nibabel"))


def _orientations() -> _Orientations:
    return cast(_Orientations, import_module("nibabel.orientations"))


def _image_file_error() -> type[Exception]:
    mod = import_module("nibabel.filebasedimages")
    return cast(type[Exception], mod.ImageFileError)


@dataclass(frozen=True, slots=True)
class CanonicalGeometry:
    """Grid metadata linking an original-orientation volume to its RAS canonical view."""

    orientation: tuple[str, str, str]
    ornt: npt.NDArray[np.float64]
    original_shape: tuple[int, int, int]
    original_affine: npt.NDArray[np.float64]
    canonical_shape: tuple[int, int, int]
    canonical_affine: npt.NDArray[np.float64]
    native_spacing_zyx: tuple[float, float, float]


def save_nifti_array(
    data: npt.NDArray[np.generic],
    affine: npt.NDArray[np.float64],
    path: Path,
) -> None:
    """Write ``(data, affine)`` in mm atomically through ``medmlx_core.volumes.save_nifti``."""
    nib = _nib()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".nii.gz" if target.name.lower().endswith(".nii.gz") else target.suffix
    fd, staged_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=suffix, dir=target.parent)
    os.close(fd)
    staged = Path(staged_name)
    try:
        img = nib.Nifti1Image(data, affine)
        img.header.set_xyzt_units(xyz="mm")
        save_nifti(img, staged)
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _validated_affine_4x4(
    affine: npt.NDArray[np.float64], *, role: str = "affine"
) -> npt.NDArray[np.float64]:
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ContractError(f"expected 4x4 {role}, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ContractError(f"{role} matrix must contain finite values")
    linear = matrix[:3, :3]
    col_norms = np.linalg.norm(linear, axis=0)
    if not np.all(col_norms > 0.0):
        raise ContractError(f"{role} matrix has a zero-norm axis")
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or abs(det) <= 1e-12:
        raise ContractError(f"{role} matrix is singular")
    return matrix


def canonicalize_xyz(
    volumes_xyz: Sequence[npt.NDArray[np.generic]],
    affine: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float32], CanonicalGeometry]:
    """Reorient co-registered 3-D ``(X, Y, Z)`` volumes to canonical RAS ``(C, Z, Y, X)``.

    Matches upstream ``SIAMpred.nn_prediction._tio_to_nnunet``: voxels are
    permuted and flipped (never interpolated), cast to float32, and transposed
    to ``(C, Z, Y, X)`` with ``native_spacing_zyx`` in ``(z, y, x)`` order.
    """
    if not volumes_xyz:
        raise ContractError("canonicalize_xyz requires at least one 3-D volume")
    nib = _nib()
    orient = _orientations()
    orig_affine = _validated_affine_4x4(affine)
    first_shape = volumes_xyz[0].shape
    if len(first_shape) != 3:
        raise ContractError(f"SIAM v4 expects 3-D volumes, got shape {first_shape}")
    orig_shape = (int(first_shape[0]), int(first_shape[1]), int(first_shape[2]))
    try:
        raw_axcodes = nib.aff2axcodes(orig_affine)
        axcodes = (str(raw_axcodes[0]), str(raw_axcodes[1]), str(raw_axcodes[2]))
        ornt = orient.io_orientation(orig_affine)
        ras = orient.axcodes2ornt(("R", "A", "S"))
        is_ras = axcodes == ("R", "A", "S")
        xfm = None if is_ras else orient.ornt_transform(ornt, ras)
        canon_affine = (
            orig_affine.copy()
            if xfm is None
            else orig_affine @ orient.inv_ornt_aff(xfm, orig_shape)
        )
    except np.linalg.LinAlgError as error:
        raise ContractError(f"affine matrix is singular: {error}") from error
    channels: list[npt.NDArray[np.float32]] = []
    canon_shape: tuple[int, int, int] | None = None
    for vol in volumes_xyz:
        if vol.shape != orig_shape:
            raise ContractError(f"shape mismatch between channels: {vol.shape} != {orig_shape}")
        arr = np.asarray(vol, dtype=np.float32)
        reoriented = (
            arr if xfm is None else np.ascontiguousarray(orient.apply_orientation(arr, xfm))
        )
        shape_xyz = (int(reoriented.shape[0]), int(reoriented.shape[1]), int(reoriented.shape[2]))
        if canon_shape is None:
            canon_shape = shape_xyz
        channels.append(np.ascontiguousarray(reoriented.transpose((2, 1, 0)), dtype=np.float32))
    if canon_shape is None:
        raise ContractError("canonicalize_xyz requires at least one 3-D volume")
    spacings_xyz = np.linalg.norm(canon_affine[:3, :3], axis=0)
    native_spacing_zyx = (float(spacings_xyz[2]), float(spacings_xyz[1]), float(spacings_xyz[0]))
    stacked = np.ascontiguousarray(np.stack(channels, axis=0), dtype=np.float32)
    geom = CanonicalGeometry(
        orientation=axcodes,
        ornt=ornt,
        original_shape=orig_shape,
        original_affine=orig_affine,
        canonical_shape=canon_shape,
        canonical_affine=canon_affine,
        native_spacing_zyx=native_spacing_zyx,
    )
    return stacked, geom


def _load_3d_nifti_image(path: Path, *, kind: str) -> _NiftiImage:
    nib = _nib()
    image_file_error = _image_file_error()
    try:
        img = nib.load(path)
    except (OSError, EOFError, zlib.error, ValueError, image_file_error) as error:
        raise InvalidInputError(f"Cannot read NIfTI image {path}: {error}") from error
    if int(img.ndim) != 3:
        raise ContractError(f"{kind}, got shape {img.shape}")
    return img


def _nifti_affine_mm(img: _NiftiImage) -> npt.NDArray[np.float64]:
    """Return ``img.affine`` normalized to mm using header ``xyzt_units``.

    Both linear voxel axes and translations live in the header's spatial unit.
    ``mm`` and ``unknown`` preserve the NIfTI millimeter convention unchanged;
    ``meter`` and ``micron`` scale rows 0..2 while keeping row 3 homogeneous.
    """
    try:
        xyz_unit, _ = img.header.get_xyzt_units()
    except KeyError as error:
        raise ValueError(f"unsupported NIfTI spatial unit code {error}") from error
    scale = _SPATIAL_UNIT_SCALE_TO_MM.get(xyz_unit)
    if scale is None:
        raise ValueError(f"unsupported NIfTI spatial unit {xyz_unit!r}")
    affine = np.array(img.affine, dtype=np.float64, copy=True)
    if affine.shape != (4, 4):
        raise ValueError(f"expected 4x4 affine, got {affine.shape}")
    if scale != 1.0:
        affine[:3, :] *= scale
    return affine


def load_nifti_xyz(path: Path) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64]]:
    """Load one 3-D NIfTI volume as ``(X, Y, Z)`` float32 and ``(4, 4)`` float64 mm affine."""
    image_file_error = _image_file_error()
    img = _load_3d_nifti_image(path, kind="SIAM v4 takes one 3-D NIfTI volume")
    try:
        data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        affine = _nifti_affine_mm(img)
    except (OSError, EOFError, zlib.error, ValueError, image_file_error) as error:
        raise InvalidInputError(f"Cannot read NIfTI image {path}: {error}") from error
    return data, affine


def load_label_nifti_xyz(path: Path) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Load one 3-D integer label NIfTI volume as ``(X, Y, Z)`` int32 and float64 mm affine."""
    image_file_error = _image_file_error()
    img = _load_3d_nifti_image(path, kind="expected 3-D label NIfTI volume")
    try:
        data = np.asarray(img.dataobj, dtype=np.int32)
        affine = _nifti_affine_mm(img)
    except (OSError, EOFError, zlib.error, ValueError, image_file_error) as error:
        raise InvalidInputError(f"Cannot read NIfTI image {path}: {error}") from error
    return data, affine


def canonical_seg_zyx_to_original_xyz(
    seg_zyx: npt.NDArray[np.integer],
    geom: CanonicalGeometry,
) -> npt.NDArray[np.uint8] | npt.NDArray[np.int16]:
    """Invert ``canonicalize_xyz`` on a canonical ``(Z, Y, X)`` label map.

    Matches upstream ``CanonicalNiftiIO.write_seg``: casts to ``uint8`` when
    ``max < 256`` else ``int16``, and applies the exact inverse axis permutation
    and flips back to ``geom.original_shape`` / ``geom.original_affine``.
    """
    seg_xyz = np.ascontiguousarray(seg_zyx.transpose((2, 1, 0)))
    max_val = int(seg_xyz.max()) if seg_xyz.size else 0
    if max_val < 256:
        typed: npt.NDArray[np.uint8] | npt.NDArray[np.int16] = seg_xyz.astype(np.uint8)
    else:
        typed = seg_xyz.astype(np.int16)
    if geom.orientation == ("R", "A", "S"):
        return typed
    orient = _orientations()
    ras = orient.axcodes2ornt(("R", "A", "S"))
    inv_xfm = orient.ornt_transform(ras, geom.ornt)
    restored = orient.apply_orientation(typed, inv_xfm)
    if max_val < 256:
        return np.ascontiguousarray(restored, dtype=np.uint8)
    return np.ascontiguousarray(restored, dtype=np.int16)


def mask_region_probabilities(
    proba_czyx: npt.NDArray[np.float32],
    tissue_mask_zyx: npt.NDArray[np.bool_],
    *,
    stage_key: str = "",
) -> npt.NDArray[np.float32]:
    """Zero foreground probabilities outside ``tissue_mask_zyx`` and set background to 1.0."""
    if proba_czyx.ndim != 4 or int(proba_czyx.shape[0]) < 1:
        label = f" for {stage_key}" if stage_key else ""
        raise ContractError(
            f"expected 4-D (C, Z, Y, X) probabilities{label}, got {proba_czyx.shape}"
        )
    if tissue_mask_zyx.shape != proba_czyx.shape[1:]:
        label = f" for {stage_key}" if stage_key else ""
        raise ContractError(
            f"tissue mask shape {tissue_mask_zyx.shape} != probabilities shape "
            f"{proba_czyx.shape[1:]}{label}"
        )
    # Modify in-place when writable to avoid doubling peak RSS on 133-class GM arrays.
    masked = np.array(proba_czyx, dtype=np.float32, copy=not proba_czyx.flags.writeable)
    masked *= tissue_mask_zyx[np.newaxis, ...]
    masked[0] += (~tissue_mask_zyx).astype(np.float32)
    return masked


def canonical_proba_czyx_to_original_xyz1c(
    proba_czyx: npt.NDArray[np.float32],
    geom: CanonicalGeometry,
) -> npt.NDArray[np.float32]:
    """Invert ``canonicalize_xyz`` on canonical ``(C, Z, Y, X)`` probabilities.

    Returns ``(X, Y, Z, 1, C)`` float32 in original orientation, matching the
    5-D NIfTI layout written by upstream TorchIO ``LabelMap.save``.
    """
    # (C, Z, Y, X) -> (X, Y, Z, C)
    proba_xyzc = np.ascontiguousarray(proba_czyx.transpose((3, 2, 1, 0)), dtype=np.float32)
    if geom.orientation != ("R", "A", "S"):
        orient = _orientations()
        ras = orient.axcodes2ornt(("R", "A", "S"))
        inv_xfm = orient.ornt_transform(ras, geom.ornt)
        proba_xyzc = np.ascontiguousarray(
            orient.apply_orientation(proba_xyzc, inv_xfm), dtype=np.float32
        )
    return np.ascontiguousarray(proba_xyzc[:, :, :, np.newaxis, :], dtype=np.float32)


def validate_zoom_options(
    zoom: float,
    *,
    zoom_highres_only: bool,
    lowres: bool,
) -> float:
    """Validate ``zoom`` and ``zoom_highres_only`` without opening any image."""
    raw_zoom = cast(object, zoom)
    if (
        isinstance(raw_zoom, bool)
        or not isinstance(raw_zoom, int | float)
        or not np.isfinite(float(raw_zoom))
    ):
        raise ContractError(f"zoom must be a finite number, got {zoom!r}")
    z = float(zoom)
    if z < 0.0 and z != -1.0:
        raise ContractError(
            f"zoom {z:g} must be 0 (header spacing), > 0 (factor), or -1 (auto zoom)"
        )
    if zoom_highres_only and z != 0.0 and lowres:
        raise ContractError(
            "zoom_highres_only has no effect with single-resolution lowres mode; use zoom alone"
        )
    return z


def validate_zoom(
    zoom: float,
    *,
    zoom_highres_only: bool,
    lowres: bool,
    native_spacing_zyx: tuple[float, float, float],
    final_tissue_spacing_zyx: tuple[float, float, float],
    case_name: str = "",
) -> None:
    """Validate ``zoom`` and ``zoom_highres_only`` before running any stage."""
    z = validate_zoom_options(zoom, zoom_highres_only=zoom_highres_only, lowres=lowres)
    if z == -1.0:
        compute_auto_zoom_spacing(native_spacing_zyx, final_tissue_spacing_zyx, case_name=case_name)


def compute_auto_zoom_spacing(
    native_spacing: Sequence[float],
    target_spacing: Sequence[float],
    *,
    case_name: str = "",
) -> tuple[float, float, float]:
    """Implement upstream ``_auto_zoom`` for ``zoom == -1``."""
    native = np.asarray(native_spacing, dtype=np.float64)
    target = float(np.mean(target_spacing))
    vox = float(native.mean())
    native_str = "x".join(f"{v:g}" for v in native)
    lo, hi = AUTO_ZOOM_RANGE
    prefix = f"zoom -1 {case_name}: " if case_name else "zoom -1: "
    if float(native.max() - native.min()) > AUTO_ZOOM_ISOTROPY_TOL * vox:
        raise ContractError(
            f"{prefix}voxel size {native_str} mm is not isotropic "
            f"(more than {100 * AUTO_ZOOM_ISOTROPY_TOL:g}% difference between axes)"
        )
    factor = target / vox
    if not (lo <= factor <= hi):
        raise ContractError(
            f"{prefix}voxel size {native_str} mm needs zoom {factor:.3f} outside "
            f"training range [{lo}, {hi}] for {target:g} mm model"
        )
    return (float(target_spacing[0]), float(target_spacing[1]), float(target_spacing[2]))


def effective_stage_spacing(
    native_spacing_zyx: tuple[float, float, float],
    *,
    model_spacing_zyx: tuple[float, float, float],
    final_tissue_spacing_zyx: tuple[float, float, float],
    zoom: float,
    zoom_highres_only: bool,
    case_name: str = "",
) -> tuple[float, float, float]:
    """Compute the input spacing declared to nnU-Net preprocessing for one model stage.

    With ``zoom_highres_only=True``, only models whose target spacing matches
    ``final_tissue_spacing_zyx`` receive the zoom; other models (including the
    1 mm stage-1 model and 1 mm P4 region models in cascade mode) see the
    unzoomed header spacing, matching upstream ``nnUNetPredictorSIAM``.
    """
    z = float(zoom)
    if z == 0.0:
        return native_spacing_zyx
    if zoom_highres_only and not np.allclose(
        model_spacing_zyx, final_tissue_spacing_zyx, atol=1e-3
    ):
        return native_spacing_zyx
    if z == -1.0:
        return compute_auto_zoom_spacing(
            native_spacing_zyx, final_tissue_spacing_zyx, case_name=case_name
        )
    return (
        native_spacing_zyx[0] * z,
        native_spacing_zyx[1] * z,
        native_spacing_zyx[2] * z,
    )


def _apply_affine_point(
    affine: npt.NDArray[np.float64], index: Sequence[int]
) -> npt.NDArray[np.float64]:
    vec = np.array([float(index[0]), float(index[1]), float(index[2]), 1.0], dtype=np.float64)
    return (affine @ vec)[:3]


def crop_region_xyz(
    image_xyz: npt.NDArray[np.float32],
    mask_xyz: npt.NDArray[np.bool_],
    affine: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8], npt.NDArray[np.float64]]:
    """Crop and pad ``(image_xyz, mask_xyz)`` exactly as upstream TorchIO does.

    Reproduces ``tio.Compose([tio.CropOrPad(mask_name='lab'), tio.Pad(4),
    tio.EnsureShapeMultiple(2)])`` in original orientation:
      1. Tight crop to the nonzero bounding box of ``mask_xyz``.
      2. Zero-pad by 4 voxels on both sides of each axis (origin shifts by -4).
      3. For each odd axis length, pad by 1 voxel on the LOW (``ini``) side
         (origin shifts by -1 along that axis), matching TorchIO's
         ``CropOrPad._get_six_bounds_parameters`` (``ceil(1/2)=1, floor(1/2)=0``).
    """
    if image_xyz.shape != mask_xyz.shape or image_xyz.ndim != 3:
        raise ContractError("crop_region_xyz requires matching 3-D image and mask")
    mask_bool = np.asarray(mask_xyz, dtype=bool)
    box = binary_mask_slices(mask_bool)
    if box is None:
        raise ContractError("cannot crop an empty region mask")
    cropped_img = np.ascontiguousarray(image_xyz[box], dtype=np.float32)
    cropped_mask = np.ascontiguousarray(mask_bool[box], dtype=np.uint8)
    new_affine = np.asarray(affine, dtype=np.float64).copy()
    new_affine[:3, 3] = _apply_affine_point(new_affine, tuple(s.start for s in box))

    # Step 2: tio.Pad(4) + Step 3: tio.EnsureShapeMultiple(2)
    # Combined low/high pad per axis: low = 4 + (1 if size % 2 else 0), high = 4.
    pad_low = tuple(4 + (int(size) % 2) for size in cropped_img.shape)
    pad_high = (4, 4, 4)
    paddings = tuple((lo, hi) for lo, hi in zip(pad_low, pad_high, strict=True))
    padded_img = np.pad(cropped_img, paddings, mode="constant", constant_values=0.0)
    padded_mask = np.pad(cropped_mask, paddings, mode="constant", constant_values=0)
    new_affine[:3, 3] = _apply_affine_point(
        new_affine, (-pad_low[0], -pad_low[1], -pad_low[2])
    )
    return (
        np.ascontiguousarray(padded_img, dtype=np.float32),
        np.ascontiguousarray(padded_mask, dtype=np.uint8),
        new_affine,
    )


def place_label_on_target_grid(
    src_xyz: npt.NDArray[np.integer],
    src_affine: npt.NDArray[np.float64],
    dst_shape: tuple[int, int, int],
    dst_affine: npt.NDArray[np.float64],
) -> npt.NDArray[np.int16]:
    """Place or nearest-neighbor resample a region label map onto the tissue grid.

    For aligned cropped/padded region outputs (identical linear 3x3 affine part
    and integer voxel offset), copies the overlapping slice directly without
    floating-point coordinate rounding; otherwise falls back to exact affine
    nearest-neighbor resampling matching TorchIO ``Resample(target=ft)``.
    """
    src = np.asarray(src_xyz, dtype=np.int16)
    sa = _validated_affine_4x4(src_affine, role="source affine")
    da = _validated_affine_4x4(dst_affine, role="target affine")
    if src.shape == dst_shape and np.allclose(sa, da, atol=1e-4):
        return src.copy()

    # Check if src and dst share the exact voxel grid up to an integer shift.
    if np.allclose(sa[:3, :3], da[:3, :3], atol=1e-4):
        try:
            inv_da = np.linalg.inv(da)
        except np.linalg.LinAlgError as error:
            raise ContractError(f"target affine matrix is singular: {error}") from error
        shift_f = (inv_da @ sa)[:, 3][:3]
        shift_i = np.rint(shift_f).astype(np.int64)
        if np.allclose(shift_f, shift_i, atol=1e-3):
            out = np.zeros(dst_shape, dtype=np.int16)
            src_slices: list[slice] = []
            dst_slices: list[slice] = []
            for axis in range(3):
                off = int(shift_i[axis])
                d0 = max(0, off)
                d1 = min(dst_shape[axis], off + src.shape[axis])
                if d0 >= d1:
                    return out
                s0 = d0 - off
                s1 = d1 - off
                src_slices.append(slice(s0, s1))
                dst_slices.append(slice(d0, d1))
            out[tuple(dst_slices)] = src[tuple(src_slices)]
            return out

    # General nearest-neighbor affine resampling via SciPy affine_transform.
    ndimage = import_module("scipy.ndimage")
    try:
        mapping = np.linalg.inv(sa) @ da
    except np.linalg.LinAlgError as error:
        raise ContractError(f"source affine matrix is singular: {error}") from error
    resampled = ndimage.affine_transform(
        src,
        matrix=mapping[:3, :3],
        offset=mapping[:3, 3],
        output_shape=dst_shape,
        order=0,
        mode="grid-constant",
        cval=0,
    )
    return np.ascontiguousarray(resampled, dtype=np.int16)
