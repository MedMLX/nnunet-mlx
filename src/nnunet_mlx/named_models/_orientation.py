"""Predict in the voxel order a model was trained on and return the mask on the input grid."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from pathlib import Path
from typing import cast

from medmlx_core.errors import InvalidInputError
from medmlx_core.volumes import save_nifti

from nnunet_mlx import medmlx
from nnunet_mlx.errors import ContractError
from nnunet_mlx.medmlx_types import RunResult


def segment_in_axes(
    source_path: Path, output: Path, *, axes: str, name: str, overwrite: bool,
    predict: Callable[[Path, Path, bool], RunResult], voxel_size: float | None = None,
) -> RunResult:
    """Run ``predict`` on the volume stored along ``axes`` and turn its mask back.

    Voxels are permuted and flipped, never interpolated, and saved as float32. A volume
    already stored along ``axes`` goes to ``predict`` unchanged.

    Args:
        source_path: One 3-D NIfTI volume.
        output: Destination folder for ``mask.nii.gz``.
        axes: Direction each voxel axis points, such as ``RAS``.
        name: The model's name in error messages.
        overwrite: Allow replacing an existing mask.
        predict: Segments one image into a folder; its last argument allows overwriting.
        voxel_size: Overwrites the diagonal of the turned affine, in mm, as upstream SIAM
            does. The mask keeps the input geometry.
    """
    from importlib import import_module
    from tempfile import TemporaryDirectory

    import numpy as np

    from nnunet_mlx.prediction.export import (
        ExportedFiles,
        RestoredPrediction,
        completion_receipt_path,
        export_prediction,
        publish_prediction,
        require_prediction_destination,
    )
    from nnunet_mlx.siam_v4.geometry import nifti_affine_mm

    nibabel = import_module("nibabel")
    orientations = import_module("nibabel.orientations")
    image_file_error = cast(
        type[Exception], import_module("nibabel.filebasedimages").ImageFileError
    )
    target = output / "mask.nii.gz"
    generation = ExportedFiles(target, probabilities=output / medmlx.PROBABILITIES,
                              properties=output / medmlx.PROBABILITY_PROPERTIES)
    try:
        require_prediction_destination(generation, overwrite=overwrite,
                                       input_files=(source_path,),
                                       extra_paths=(completion_receipt_path(output / "mask"),))
    except ContractError as error:
        raise InvalidInputError(str(error)) from error
    try:
        source = nibabel.load(str(source_path))
        source_affine = nifti_affine_mm(source)
    except (OSError, EOFError, zlib.error, ValueError, image_file_error) as error:
        raise InvalidInputError(f"Cannot read NIfTI image {source_path}: {error}") from error
    if int(source.ndim) != 3:
        raise InvalidInputError(f"{name} takes one 3-D volume, got shape {source.shape}")
    if source_affine.shape != (4, 4) or not np.isfinite(source_affine).all():
        raise InvalidInputError(f"{name} input affine must be a finite 4x4 matrix: {source_path}")
    linear = source_affine[:3, :3]
    if not np.all(np.linalg.norm(linear, axis=0) > 0.0):
        raise InvalidInputError(f"{name} input affine has a zero-norm axis: {source_path}")
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or abs(det) <= 1e-12:
        raise InvalidInputError(f"{name} input affine matrix is singular: {source_path}")
    try:
        stored = orientations.io_orientation(source_affine)
        trained = orientations.axcodes2ornt(axes)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise InvalidInputError(f"Invalid NIfTI affine in {source_path}: {error}") from error
    if voxel_size is None and np.array_equal(stored, trained):
        return predict(source_path, output, overwrite)
    try:
        turned = source.as_reoriented(orientations.ornt_transform(stored, trained))
        turned_data = turned.get_fdata(dtype=np.float32, caching="unchanged")
        affine = nifti_affine_mm(turned)
        del turned, source
    except (
        OSError,
        EOFError,
        zlib.error,
        ValueError,
        np.linalg.LinAlgError,
        image_file_error,
    ) as error:
        raise InvalidInputError(f"Cannot read NIfTI image {source_path}: {error}") from error
    if voxel_size is not None:
        affine[0, 0] = affine[1, 1] = affine[2, 2] = float(voxel_size)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".turned-", dir=output) as staging:
        staged_input = Path(staging) / "turned.nii.gz"
        staged_image = nibabel.Nifti1Image(turned_data, affine)
        staged_image.header.set_xyzt_units("mm")
        save_nifti(staged_image, staged_input)
        del staged_image, turned_data
        result = predict(staged_input, Path(staging) / "out", False)
        staged = nibabel.load(result["outputs"]["mask"])
        labels = np.asarray(staged.dataobj)
        restored = orientations.apply_orientation(
            labels, orientations.ornt_transform(trained, stored)
        )
        # Validate the restored source grid before the shared final publication.
        identity = {"inputs": [str(source_path)], "voxel_size": voxel_size,
                    "details": result["details"]}
        staged_files = export_prediction(
            RestoredPrediction(np.ascontiguousarray(restored.transpose(2, 1, 0),
                                                     dtype=np.uint16), None),
            {"nibabel_stuff": {"original_affine": source_affine, "unit": "mm"}},
            Path(staging) / "restored",
            file_ending=".nii.gz", image_reader_writer="NibabelIO", overwrite=False,
            completion_identity=identity,
        )
        try:
            publish_prediction(staged_files, ExportedFiles(target), generation=generation,
                               output_prefix=output / "mask", overwrite=overwrite,
                               input_files=(source_path,), completion_identity=identity)
        except ContractError as error:
            raise InvalidInputError(str(error)) from error
    result["outputs"]["mask"] = target.resolve().as_posix()
    return result
