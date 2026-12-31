"""Native MLX SIAM v4 (model 4) head tissue, cascade, and sub-region runtime."""

from __future__ import annotations

from pathlib import Path

from nnunet_mlx.errors import ContractError


class CaseInputError(ContractError):
    """The requested volume, geometry or output destination cannot be used."""


def nifti_stem(path: Path) -> str:
    """Strip a single or compressed NIfTI suffix, preserving the case name."""
    for suffix in (".nii.gz", ".nii"):
        if path.name.lower().endswith(suffix):
            return path.name[:-len(suffix)]
    raise CaseInputError(f"SIAM v4 input must end with .nii or .nii.gz: {path}")
