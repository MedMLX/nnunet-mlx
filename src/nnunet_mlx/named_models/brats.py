"""nnU-Net BraTS brain-tumor MRI segmentation, MedMLX model ``nnunet-brats2021``."""

from __future__ import annotations

from collections.abc import Mapping

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike, input_channels
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS, CheckpointSource
from nnunet_mlx.named_models._cohort import MultiImageModel

_CONFIGURATION = "3d_fullres"
# Network channel order, as named in the checkpoint's dataset.json.
CHANNELS = ("t1", "t1ce", "t2", "flair")

SOURCE = CheckpointSource(
    id="brats19-zenodo-11582627",
    label="BraTS19 released BAMF checkpoint",
    dataset="Dataset002_BRATS19",
    source_url="https://zenodo.org/records/11582627",
    input_channels=tuple(
        {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}[key] for key in CHANNELS
    ),
    asset_hint=(
        "Omit weights_path to download the named BraTS model automatically; a local "
        "3d_fullres folder can override it. Supply four co-registered NIfTI inputs as t1, "
        "t1ce, t2 and flair; outputs keep the released BAMF labels."
    ),
)

MODEL: ModelDeclaration = {
    "id": "nnunet-brats2021", "label": "nnU-Net BraTS 2021", "task": "segmentation",
    "input_requirements": [{
        "images": {
            f"image_paths.{key}": {"modality": "MRI", "sequence": key} for key in CHANNELS
        },
        "same_grid": True,
    }],
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.brats:run",
    "validate_arguments": "nnunet_mlx.named_models.brats:validate_arguments",
    "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
    "cohort": "nnunet_mlx.named_models.brats:load_model",
    # Measured MLX peak for a 240x240x155 four-sequence MRI; larger inputs need more.
    "peak_memory_gb": 7.5,
    "summary": "Brain tumor segmentation on co-registered T1, T1ce, T2 and FLAIR MRI "
               "with the original BAMF labels (Dataset002_BRATS19, Zenodo 11582627).",
    "labels": {"1": "edema", "2": "nonenhancing", "3": "empty", "4": "enhancing"},
    "example_arguments": {
        "image_paths": {
            "t1": "t1.nii.gz",
            "t1ce": "t1ce.nii.gz",
            "t2": "t2.nii.gz",
            "flair": "flair.nii.gz",
        },
        "output_dir": "brats_out",
    },
}


def _folds(fold: int | None) -> list[int]:
    if fold is not None and (type(fold) is not int or fold not in range(5)):
        raise InvalidInputError("BraTS fold must be between 0 and 4")
    return list(range(5)) if fold is None else [fold]


def validate_arguments(*, fold: int | None, **_: object) -> None:
    """Check the selected fold before resolving the four input channels."""
    _folds(fold)


def run(
    *, image_paths: Mapping[str, PathLike], output_dir: PathLike,
    weights_path: PathLike | None = None, overwrite: bool = False, fold: int | None = None,
    use_mirroring: bool = True,
) -> RunResult:
    """Segment four co-registered MRI sequences with the original BAMF label map.

    Labels remain background 0, edema 1, nonenhancing 2, empty 3 and enhancing 4.
    Invalid folds fail before downloading.

    Args:
        image_paths: ``{"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}``:
            co-registered NIfTI volumes on one grid.
        output_dir: Folder for ``mask.nii.gz``; created if missing.
        weights_path: Model folder; omitted weights download MedMLX/nnunet-brats-mlx.
        overwrite: Replace an existing mask; input/output aliases are always refused.
        fold: Optional single trained fold, 0 to 4; by default all five are ensembled.
        use_mirroring: Average test-time flips as in the original runner.
    """
    folds = _folds(fold)
    channels = input_channels(image_paths, CHANNELS)
    return medmlx.segment_case(
        download_id=MODEL["id"] if weights_path is None else None,
        weights_path=lambda: model_folder("nnunet-brats2021", weights_path),
        image_paths=list(channels.values()), output_dir=output_dir,
        configuration=_CONFIGURATION, folds=folds, overwrite=overwrite,
        grid_of=f"image_paths.{CHANNELS[0]}", use_mirroring=use_mirroring,
    )


def load_model(
    *, weights_path: PathLike | None = None, fold: int | None = None, use_mirroring: bool = True,
) -> MultiImageModel:
    """Load all five BraTS folds or one selected fold for four-sequence MRI cases."""
    return MultiImageModel(medmlx.load_model(
        weights_path=lambda: model_folder("nnunet-brats2021", weights_path),
        configuration=_CONFIGURATION, folds=_folds(fold), use_mirroring=use_mirroring,
    ), CHANNELS)
