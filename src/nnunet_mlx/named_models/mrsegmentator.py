"""MRSegmentator 1.2 MR segmentation, MedMLX model ``mrsegmentator``."""

from __future__ import annotations

from typing import cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS, CheckpointSource
from nnunet_mlx.named_models._cohort import SingleImageModel
from nnunet_mlx.prediction.source import MRSEGMENTATOR_SOURCE_PROFILE

_CONFIGURATION = "3d_fullres_bs8"

SOURCE = CheckpointSource(
    id="mrsegmentator-1.2-base",
    label="MRSegmentator 1.2 base",
    dataset="Dataset050_ukbb_inhouse_nako",
    source_url="https://github.com/hhaentze/MRSegmentator/releases/tag/v1.2.0",
    input_channels=("MR",),
    asset_hint=(
        "Required: pass weights_path to a local MRSegmentator 1.2 base folder with "
        "3d_fullres_bs8 plans; there is no automatic download. The named adapter selects "
        "source-fp32 and no mirroring. Verify weight terms."
    ),
)

MODEL: ModelDeclaration = {
    "id": "mrsegmentator", "label": "MRSegmentator", "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.mrsegmentator:run",
    "input_requirements": [{"images": {"image_path": {"modality": "MRI"}}}],
    "validate_arguments": "nnunet_mlx.named_models.mrsegmentator:validate_arguments",
    "cohort": "nnunet_mlx.named_models.mrsegmentator:load_model",
    "setup_supported": False,
    "summary": "Multi-organ MRI segmentation with local MRSegmentator 1.2 base weights.",
    "labels": {
        "1": "spleen",
        "2": "right_kidney",
        "3": "left_kidney",
        "4": "gallbladder",
        "5": "liver",
        "6": "stomach",
        "7": "pancreas",
        "8": "right_adrenal_gland",
        "9": "left_adrenal_gland",
        "10": "left_lung",
        "11": "right_lung",
        "12": "heart",
        "13": "aorta",
        "14": "inferior_vena_cava",
        "15": "portal_vein_and_splenic_vein",
        "16": "left_iliac_artery",
        "17": "right_iliac_artery",
        "18": "left_iliac_vena",
        "19": "right_iliac_vena",
        "20": "esophagus",
        "21": "small_bowel",
        "22": "duodenum",
        "23": "colon",
        "24": "urinary_bladder",
        "25": "spine",
        "26": "sacrum",
        "27": "left_hip",
        "28": "right_hip",
        "29": "left_femur",
        "30": "right_femur",
        "31": "left_autochthonous_muscle",
        "32": "right_autochthonous_muscle",
        "33": "left_iliopsoas_muscle",
        "34": "right_iliopsoas_muscle",
        "35": "left_gluteus_maximus",
        "36": "right_gluteus_maximus",
        "37": "left_gluteus_medius",
        "38": "right_gluteus_medius",
        "39": "left_gluteus_minimus",
        "40": "right_gluteus_minimus",
    },
    "example_arguments": {
        "image_path": "mri.nii.gz",
        "weights_path": "mrsegmentator_weights",
        "output_dir": "mrsegmentator_out",
    },
}


def _folds(fast: bool, fold: int | None) -> list[int]:
    if fold is not None and (type(fold) is not int or fold not in range(5)):
        raise InvalidInputError("MRSegmentator fold must be between 0 and 4")
    if not isinstance(cast(object, fast), bool):
        raise InvalidInputError("fast must be boolean; pass fast=true or fast=false")
    return [fold] if fold is not None else [0] if fast else list(range(5))


def validate_arguments(*, fast: bool, fold: int | None, **_: object) -> None:
    """Reject unsupported fold selections without loading the model."""
    _folds(fast, fold)


def run(
    *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
    overwrite: bool = False, fast: bool = False, fold: int | None = None,
) -> RunResult:
    """Segment MR with the original MRSegmentator 1.2 base profile and precision.

    Default inference averages all five folds. ``fast=True`` selects fold 0;
    an explicit fold takes precedence. Mirroring stays disabled, and precision
    remains ``source-fp32``. Invalid folds fail before downloading.

    Args:
        image_path: MR NIfTI volume.
        output_dir: Folder for ``mask.nii.gz``; created if missing.
        weights_path: Local model folder. Automatic weights are not configured.
        overwrite: Replace an existing mask; input/output aliases are always refused.
        fast: Use fold 0 when no explicit fold is supplied.
        fold: Optional single fold, 0 to 4.
    """
    folds = _folds(fast, fold)
    return medmlx.segment_case(
        weights_path=lambda: model_folder("mrsegmentator", weights_path),
        image_paths=[image_path], output_dir=output_dir,
        configuration=_CONFIGURATION, folds=folds, overwrite=overwrite,
        grid_of="image_path", source_profile=MRSEGMENTATOR_SOURCE_PROFILE,
        precision="source-fp32", use_mirroring=False,
    )


def load_model(
    *, weights_path: PathLike | None = None, fast: bool = False, fold: int | None = None,
) -> SingleImageModel:
    """Keep the selected MRSegmentator folds loaded at the source FP32 precision."""
    return SingleImageModel(medmlx.load_model(
        weights_path=lambda: model_folder("mrsegmentator", weights_path),
        configuration=_CONFIGURATION, folds=_folds(fast, fold),
        source_profile=MRSEGMENTATOR_SOURCE_PROFILE, precision="source-fp32", use_mirroring=False,
    ))
