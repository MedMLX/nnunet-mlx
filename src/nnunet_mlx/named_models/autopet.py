"""nnU-Net AutoPET II PET/CT lesion segmentation, MedMLX model ``nnunet-autopet``."""

from __future__ import annotations

from collections.abc import Mapping

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.files import PathLike, input_channels
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS, CheckpointSource
from nnunet_mlx.named_models._cohort import MultiImageModel

_CONFIGURATION = "3d_fullres_resenc_bs80"

MODEL: ModelDeclaration = {
    "id": "nnunet-autopet", "label": "nnU-Net AutoPET II", "task": "segmentation",
    "input_requirements": [{
        "images": {
            "image_paths.ct": {"modality": "CT", "units": "HU"},
            "image_paths.pet": {"modality": "PET", "tracer": "FDG", "units": "SUV"},
        },
        "same_grid": True,
    }],
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.autopet:run",
    "validate_arguments": "nnunet_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
    "cohort": "nnunet_mlx.named_models.autopet:load_model",
    # Measured MLX peak for a 400x400x284 whole-body PET/CT; larger inputs need more.
    "peak_memory_gb": 4.8,
    "summary": "Tumor lesion segmentation of co-registered CT and SUV PET volumes.",
    "labels": {"1": "tumor"},
    "example_arguments": {
        "image_paths": {"ct": "ct.nii.gz", "pet": "pet.nii.gz"},
        "output_dir": "autopet_out",
    },
}

# Network channel order; dataset.json names both channels "CT".
CHANNELS = ("ct", "pet")

# Research source from gc_autopet_fpr at 55db0359be8295ca6b88a5031568e669eba0b9dd.
SOURCE = CheckpointSource(
    id="autopet-ii-zenodo-8362371",
    label="AutoPET II PET/CT tumor",
    dataset="Dataset221_AutoPETII_2023",
    source_url="https://zenodo.org/records/8362371",
    input_channels=tuple({"ct": "CT (HU)", "pet": "FDG PET (SUV)"}[key] for key in CHANNELS),
    asset_hint=(
        "Omit weights_path to download the named AutoPET model automatically. Supply "
        "co-registered image_paths as ct and pet. The model selects bs80 plans; no "
        "checkpoint qualification is implied."
    ),
)


def run(
    *, image_paths: Mapping[str, PathLike], output_dir: PathLike,
    weights_path: PathLike | None = None, overwrite: bool = False,
    use_mirroring: bool = True, step_fraction: float = 0.5,
) -> RunResult:
    """Segment tumor lesions (1) from co-registered CT and SUV PET, on their grid.

    Every fold present in the model folder is ensembled with the ``3d_fullres_resenc_bs80``
    plans.

    Args:
        image_paths: ``{"ct": ..., "pet": ...}``: CT in Hounsfield units and FDG PET
            in SUV, co-registered NIfTI volumes on one grid.
        output_dir: Folder for ``mask.nii.gz``; created if missing.
        weights_path: Model folder; omitted weights download MedMLX/nnunet-autopet-mlx.
        overwrite: Replace an existing mask; input/output aliases are always refused.
        use_mirroring: Average the checkpoint's test-time flips.
        step_fraction: Sliding-window step as a fraction of the patch, in (0, 1].
    """
    channels = input_channels(image_paths, CHANNELS)
    return medmlx.segment_case(
        download_id=MODEL["id"] if weights_path is None else None,
        weights_path=lambda: model_folder("nnunet-autopet", weights_path),
        image_paths=list(channels.values()), output_dir=output_dir,
        configuration=_CONFIGURATION, overwrite=overwrite,
        grid_of=f"image_paths.{CHANNELS[0]}",
        use_mirroring=use_mirroring, step_fraction=step_fraction,
    )


def load_model(
    *, weights_path: PathLike | None = None, use_mirroring: bool = True,
    step_fraction: float = 0.5,
) -> MultiImageModel:
    """Load the AutoPET ensemble for co-registered CT and SUV PET pairs."""
    return MultiImageModel(medmlx.load_model(
        weights_path=lambda: model_folder("nnunet-autopet", weights_path),
        configuration=_CONFIGURATION, use_mirroring=use_mirroring, step_fraction=step_fraction,
    ), CHANNELS)
