"""PancCTMultiTalentV2 pancreas and cancer CT segmentation, MedMLX model ``nnunet-pancreas``."""

from __future__ import annotations

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.files import PathLike
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS, CheckpointSource
from nnunet_mlx.named_models._cohort import SingleImageModel

_CONFIGURATION = "3d_fullres_bs4"

SOURCE = CheckpointSource(
    id="pancct-multitalent-v2",
    label="PancCTMultiTalentV2",
    dataset="Dataset999_PancCTPretrain",
    source_url="https://zenodo.org/records/17212158",
    input_channels=("CT (HU)",),
    asset_hint=(
        "Omit weights_path to download the named pancreas model automatically; a local "
        "3d_fullres_bs4 folder with the inference-staged fold_all can override it. Labels: "
        "pancreas (1) and cancer (2)."
    ),
)

MODEL: ModelDeclaration = {
    "id": "nnunet-pancreas", "label": "Pancreas segmentation", "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.pancreas:run",
    "input_requirements": [{"images": {"image_path": {"modality": "CT", "units": "HU"}}}],
    "validate_arguments": "nnunet_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
    "cohort": "nnunet_mlx.named_models.pancreas:load_model",
    # Measured MLX peak for a 768x768x101 abdominal CT with mirroring; larger inputs need more.
    "peak_memory_gb": 7.2,
    "summary": "Pancreas and cancer segmentation on abdominal CT with PancCTMultiTalentV2.",
    "labels": {"1": "pancreas", "2": "cancer"},
    "example_arguments": {
        "image_path": "abdomen_ct.nii.gz",
        "output_dir": "pancreas_out",
    },
}


def run(
    *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
    overwrite: bool = False, fold: int = 0, use_mirroring: bool = True,
) -> RunResult:
    """Segment pancreas (1) and cancer (2) in one CT, on the CT's grid.

    Uses the inference-staged PancCTMultiTalentV2 checkpoint with its original
    ``3d_fullres_bs4`` configuration.

    Args:
        image_path: CT NIfTI volume in Hounsfield units.
        output_dir: Folder for ``mask.nii.gz``; created if missing.
        weights_path: Model folder; omitted weights download MedMLX/nnunet-pancreas-mlx.
        overwrite: Replace an existing mask; input/output aliases are always refused.
        fold: Converted checkpoint slot. The released fold_all is staged in slot 0.
        use_mirroring: Average test-time flips as in the original runner.
    """
    return medmlx.segment_case(
        download_id=MODEL["id"] if weights_path is None else None,
        weights_path=lambda: model_folder("nnunet-pancreas", weights_path),
        image_paths=[image_path], output_dir=output_dir,
        configuration=_CONFIGURATION, folds=[fold], overwrite=overwrite,
        grid_of="image_path", use_mirroring=use_mirroring,
    )


def load_model(
    *, weights_path: PathLike | None = None, fold: int = 0, use_mirroring: bool = True,
) -> SingleImageModel:
    """Load the selected PancCTMultiTalentV2 fold for repeated CT segmentation."""
    return SingleImageModel(medmlx.load_model(
        weights_path=lambda: model_folder("nnunet-pancreas", weights_path),
        configuration=_CONFIGURATION, folds=[fold], use_mirroring=use_mirroring,
    ))
