"""Paired real CT and liver-mask crops for image preprocessing tests."""

from __future__ import annotations

import os
import sys
from functools import cache
from importlib import import_module
from pathlib import Path

import numpy as np
import numpy.typing as npt


def asset_root() -> Path:
    """Locate the shared test-data directory, which outlives individual checkouts."""
    return Path(
        os.environ.get("MEDMLX_TEST_DATA_DIR", str(Path.home() / ".cache/medmlx/test-data"))
    )


def recording_path(filename: str) -> Path:
    """Locate an image-dependent upstream recording beside its source images."""
    return asset_root() / "nnunet-mlx" / filename


def resolve_test_asset(env_var: str, filename: str) -> Path:
    """Resolve an external qualification asset or skip under pytest when absent."""
    override = os.environ.get(env_var)
    path = Path(override) if override else asset_root() / filename
    if not path.is_file():
        if "pytest" in sys.modules:
            import pytest

            pytest.skip(f"missing external test asset: {path}")
        raise FileNotFoundError(f"missing external test asset: {path}")
    return path


def liver_crop(
    shape: tuple[int, int, int],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int16]]:
    """Load aligned HCC-TACE contrast CT and liver annotations on one source grid."""
    image, labels = _liver_crop(shape)
    return image.copy(), labels.copy()


@cache
def _liver_crop(
    shape: tuple[int, int, int],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int16]]:
    """Decompress the CT and liver volumes once per crop."""
    nib = import_module("nibabel")
    ct = nib.load(resolve_test_asset("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz"))
    liver = nib.load(resolve_test_asset("MEDMLX_TEST_LIVER", "hcc_063_liver.nii.gz"))
    if ct.shape != liver.shape or not np.allclose(ct.affine, liver.affine):
        raise ValueError("HCC-TACE CT and liver grids differ")
    region = tuple(
        slice(start, start + size) for start, size in zip((120, 220, 60), shape, strict=True)
    )
    image = np.asarray(ct.dataobj, dtype=np.float32)[region] / np.float32(1024)
    labels = np.asarray(liver.dataobj, dtype=np.int16)[region]
    if image.shape != shape or not np.any(labels):
        raise ValueError("HCC-TACE crop must contain source liver")
    return image, labels


def tumor_crop(shape: tuple[int, int, int]) -> npt.NDArray[np.int16]:
    """Load the HCC-TACE tumor annotation on the same crop as the liver."""
    nib = import_module("nibabel")
    ct = nib.load(resolve_test_asset("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz"))
    tumor = nib.load(resolve_test_asset("MEDMLX_TEST_TUMOR", "hcc_063_tumor.nii.gz"))
    if ct.shape != tumor.shape or not np.allclose(ct.affine, tumor.affine):
        raise ValueError("HCC-TACE CT and tumor grids differ")
    region = tuple(
        slice(start, start + size) for start, size in zip((120, 220, 60), shape, strict=True)
    )
    labels = np.asarray(tumor.dataobj, dtype=np.int16)[region]
    if labels.shape != shape or not np.any(labels):
        raise ValueError("HCC-TACE crop must contain source tumor")
    return labels


def anatomical_labels() -> npt.NDArray[np.int16]:
    """Map HCC-TACE liver and tumor masks and other CT tissue to distinct IDs."""
    return _anatomical_labels().copy()


@cache
def _anatomical_labels() -> npt.NDArray[np.int16]:
    """Decompress the CT and annotation volumes once."""
    nib = import_module("nibabel")
    ct = nib.load(resolve_test_asset("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz"))
    liver = nib.load(resolve_test_asset("MEDMLX_TEST_LIVER", "hcc_063_liver.nii.gz"))
    tumor = nib.load(resolve_test_asset("MEDMLX_TEST_TUMOR", "hcc_063_tumor.nii.gz"))
    if any(
        image.shape != ct.shape or not np.allclose(image.affine, ct.affine)
        for image in (liver, tumor)
    ):
        raise ValueError("HCC-TACE CT and annotation grids differ")
    region = (slice(100, 125), slice(205, 235), slice(55, 65))
    tissue = np.asarray(ct.dataobj, dtype=np.float32)[region] > -500
    organ = np.asarray(liver.dataobj, dtype=np.int16)[region] > 0
    lesion = np.asarray(tumor.dataobj, dtype=np.int16)[region] > 0
    return np.where(lesion, 7, np.where(organ, 2, np.where(tissue, 11, 0))).astype(np.int16)
