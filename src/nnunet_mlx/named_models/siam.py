"""SIAM v0.3 head-tissue segmentation of one MRI or CT, MedMLX model ``siam``."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike
from medmlx_core.volumes import save_nifti
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.errors import ContractError
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS, CheckpointSource
from nnunet_mlx.named_models._cohort import SingleImageModel
from nnunet_mlx.prediction.source import SIAM_SOURCE_PROFILE

SOURCE = CheckpointSource(
    id="siam-hf",
    label="SIAM v0.3 head tissue segmentation",
    dataset="SIAM v0.3 (model 3, 17 head tissue and anomaly classes)",
    input_channels=("Head MRI or CT",),
    asset_hint=(
        "Omit weights_path to download the pinned five-fold SIAM v0.3 safetensors "
        "checkpoint (revision {revision}); medmlx setup siam pre-downloads it. Verify "
        "upstream weight terms before redistribution."
    ),
)

MODEL: ModelDeclaration = {
    "id": "siam", "label": "SIAM head tissue segmentation", "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.siam:run",
    "input_requirements": [
        {"images": {"image_path": {"modality": "MRI"}}},
        {"images": {"image_path": {"modality": "CT"}}},
    ],
    "validate_arguments": "nnunet_mlx.named_models.siam:validate_arguments",
    "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
    "cohort": "nnunet_mlx.named_models.siam:load_model",
    "summary": "Contrast-agnostic full-head tissue segmentation of one MRI or CT volume "
               "(SIAM v0.3, with an anomaly label).",
    # Measured MLX peak for a full-head T1 (five folds, 40 tiles, M5 Max); grows with FOV.
    "peak_memory_gb": 8.7,
    "labels": {
        "1": "GM", "2": "WM", "3": "CSF", "4": "CSFv", "5": "cerGM", "6": "Thal",
        "7": "Pal", "8": "Put", "9": "Caud", "10": "Accu", "11": "Amyg", "12": "Hippo",
        "13": "Dura", "14": "vascular", "15": "Skull", "16": "Head", "17": "Anomalies",
    },
    "example_arguments": {
        "image_path": "head_t1.nii.gz",
        "output_dir": "siam_out",
    },
}


def _check_precision(precision: str) -> None:
    if precision not in {"fast-fp32", "fast-fp16"}:
        raise InvalidInputError(f"unsupported precision {precision!r}")


def validate_arguments(
    *, voxel_size: float | None, precision: str, fold: int | None, **_: object,
) -> None:
    """Check spacing, fold and precision before resolving SIAM assets."""
    _check_precision(precision)
    if voxel_size is not None and not (
        isinstance(cast(object, voxel_size), int | float)
        and not isinstance(cast(object, voxel_size), bool) and 0 < voxel_size < 10
    ):
        raise InvalidInputError("voxel_size must be a spacing in mm between 0 and 10")
    medmlx.validate_arguments(precision=precision, fold=fold)


def run(
    *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
    overwrite: bool = False, voxel_size: float | None = None, fold: int | None = None,
    precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
) -> RunResult:
    """Segment head tissues of one MRI or CT volume as SIAM v0.3 does.

    Reproduces ``siam-pred -m 3`` (formerly ``-m 0`` before SIAM v0.4 made model 4
    the default; github.com/romainVala/SIAM): the network sees the volume in
    closest-canonical RAS voxel order, every fold is ensembled with Gaussian
    0.5-step sliding windows and no mirroring, and the label map is returned on
    the input grid. SIAM writes the reoriented label map back with
    nearest-neighbor resampling onto the input; for a pure axis permutation and
    flip that is the exact inverse reorientation used here.

    Args:
        image_path: One 3-D NIfTI head volume of any contrast.
        output_dir: Destination for ``mask.nii.gz``.
        weights_path: Local converted model folder; omitted weights download automatically.
        overwrite: Allow replacing an existing mask; input/output aliases are always refused.
        voxel_size: SIAM's ``-voxelsize``: before prediction, overwrite the canonical
            affine's diagonal with this isotropic spacing in mm, without resampling.
            Upstream uses it to scale small heads, such as newborns (about 1.4 times the
            true spacing), towards adult size. The mask keeps the input geometry.
        fold: Optional single fold; by default every fold in the model folder is used.
        precision: ``"fast-fp32"`` (default) or opt-in ``"fast-fp16"``.
    """
    def predict(image: Path, destination: Path, replace: bool) -> RunResult:
        return medmlx.segment_case(
            download_id=MODEL["id"] if weights_path is None else None,
            weights_path=lambda: model_folder("siam", weights_path),
            image_paths=[image], output_dir=destination, overwrite=replace,
            folds=None if fold is None else [fold], grid_of="image_path",
            source_profile=SIAM_SOURCE_PROFILE, precision=precision, use_mirroring=False,
        )

    return _segment(
        image_path, output_dir, overwrite, voxel_size, predict, fold=fold, precision=precision,
    )


class SiamModel(SingleImageModel):
    """Apply SIAM's orientation and voxel-size handling separately to every volume."""

    def run(
        self, *, image_path: PathLike, output_dir: PathLike, overwrite: bool = False,
        voxel_size: float | None = None,
    ) -> RunResult:
        """Predict in canonical orientation and restore this case's original grid."""
        return _segment(image_path, output_dir, overwrite, voxel_size, self._predict)

    def _predict(self, image: Path, destination: Path, replace: bool) -> RunResult:
        return super().run(image_path=image, output_dir=destination, overwrite=replace)


def load_model(
    *, weights_path: PathLike | None = None, fold: int | None = None,
    precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
) -> SiamModel:
    """Load SIAM v0.3 for repeated head MRI or CT segmentation."""
    _check_precision(precision)
    return SiamModel(medmlx.load_model(
        weights_path=lambda: model_folder("siam", weights_path),
        folds=None if fold is None else [fold],
        source_profile=SIAM_SOURCE_PROFILE, precision=precision, use_mirroring=False,
    ))


def _segment(
    image_path: PathLike, output_dir: PathLike, overwrite: bool, voxel_size: float | None,
    predict: Callable[[Path, Path, bool], RunResult], *, fold: int | None = None,
    precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
) -> RunResult:
    """Share input checks, canonicalization and atomic publication across both entry points."""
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

    validate_arguments(voxel_size=voxel_size, precision=precision, fold=fold)
    (source_path,), _ = medmlx.check_request(
        [image_path], output_dir=output_dir, overwrite=overwrite,
        folds=None if fold is None else [fold], precision=precision, use_mirroring=False,
    )
    nibabel = import_module("nibabel")
    orientations = import_module("nibabel.orientations")
    image_file_error = cast(
        type[Exception], import_module("nibabel.filebasedimages").ImageFileError
    )
    output = Path(output_dir).expanduser()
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
        raise InvalidInputError(f"SIAM takes one 3-D volume, got shape {source.shape}")
    if source_affine.shape != (4, 4) or not np.isfinite(source_affine).all():
        raise InvalidInputError(f"SIAM input affine must be a finite 4x4 matrix: {source_path}")
    linear = source_affine[:3, :3]
    if not np.all(np.linalg.norm(linear, axis=0) > 0.0):
        raise InvalidInputError(f"SIAM input affine has a zero-norm axis: {source_path}")
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or abs(det) <= 1e-12:
        raise InvalidInputError(f"SIAM input affine matrix is singular: {source_path}")
    try:
        ornt = orientations.io_orientation(source_affine)
        ras = orientations.axcodes2ornt("RAS")
    except (ValueError, np.linalg.LinAlgError) as error:
        raise InvalidInputError(f"Invalid NIfTI affine in {source_path}: {error}") from error
    if voxel_size is None and np.array_equal(ornt, ras):
        # Upstream predicts RAS inputs directly, without rewriting them.
        return predict(source_path, output, overwrite)
    # torchio.ToCanonical, used upstream, is this nibabel reorientation: voxels are
    # permuted and flipped, never interpolated, and saved as float32.
    try:
        canonical = source.as_reoriented(ornt)
        canonical_data = canonical.get_fdata(dtype=np.float32, caching="unchanged")
        affine = nifti_affine_mm(canonical)
        del canonical, source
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
        # Upstream overwrites only the diagonal of the canonical affine.
        affine[0, 0] = affine[1, 1] = affine[2, 2] = float(voxel_size)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".siam-", dir=output) as staging:
        staged_input = Path(staging) / "canonical.nii.gz"
        staged_image = nibabel.Nifti1Image(canonical_data, affine)
        staged_image.header.set_xyzt_units("mm")
        save_nifti(staged_image, staged_input)
        del staged_image, canonical_data
        result = predict(staged_input, Path(staging) / "out", False)
        staged = nibabel.load(result["outputs"]["mask"])
        labels = np.asarray(staged.dataobj)
        # The mask is on the canonical voxel grid; invert the reorientation exactly.
        restored = orientations.apply_orientation(
            labels, orientations.ornt_transform(ras, ornt)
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
