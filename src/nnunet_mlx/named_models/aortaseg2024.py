"""AortaSeg24 segments 23 SVS/STS aortic zones and branch arteries on CT angiography."""

from __future__ import annotations

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.files import PathLike

from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models._cohort import SingleImageModel
from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-aortaseg2024", "Dataset021_CTAAorta", "CTA",
    foreground=(
        ("Zone_0", "aortic zone 0"),
        ("Innominate", "innominate artery"),
        ("Zone_1", "aortic zone 1"),
        ("Left_Common_Carotid", "left common carotid artery"),
        ("Zone_2", "aortic zone 2"),
        ("Left_Subclavian_Artery", "left subclavian artery"),
        ("Zone_3", "aortic zone 3"),
        ("Zone_4", "aortic zone 4"),
        ("Zone_5", "aortic zone 5"),
        ("Zone_6", "aortic zone 6"),
        ("Celiac_Artery", "celiac artery"),
        ("Zone_7", "aortic zone 7"),
        ("SMA", "superior mesenteric artery"),
        ("Zone_8", "aortic zone 8"),
        ("Right_Renal_Artery", "right renal artery"),
        ("Left_Renal_Artery", "left renal artery"),
        ("Zone_9", "aortic zone 9"),
        ("Zone_10_R_(Right_Common_Iliac_Artery)", "right common iliac artery"),
        ("Zone_10_L_(Left_Common_Iliac_Artery)", "left common iliac artery"),
        ("Right_Internal_Iliac_Artery_Dice_Score", "right internal iliac artery"),
        ("Left_Internal_Iliac_Artery_Dice_Score", "left internal iliac artery"),
        ("Zone_11_R_(Right_External_Iliac_Artery)", "right external iliac artery"),
        ("Zone_11_L_(Left_External_Iliac_Artery)", "left external iliac artery"),
    ),
    asset_note=(
        "23 SVS/STS aortic zones and branch arteries; no mirroring. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="AortaSeg24 aortic zones and branches",
    channel_label="CT angiography (HU)",
    label="nnU-Net AortaSeg24",
    summary="23 SVS/STS aortic zones and arch, visceral and iliac branches on CTA.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="cta.nii.gz", peak_memory_gb=4.43,
)
MODEL: ModelDeclaration = _model.declare(f"{__name__}:")


def run(
    *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
    overwrite: bool = False,
) -> RunResult:
    """Segment 23 aortic zones and branch arteries on CTA without mirroring.

    Args:
        image_path: One 3D NIfTI CT angiogram (``.nii`` or ``.nii.gz``) in Hounsfield units.
        output_dir: Directory for the mask and completion receipt.
        weights_path: Local model folder. Omit to use the pinned Hub weights.
        overwrite: Replace existing prediction files.
    """
    return _model.run(
        image_path=image_path, output_dir=output_dir, weights_path=weights_path,
        overwrite=overwrite, use_mirroring=False,
    )


def load_model(*, weights_path: PathLike | None = None) -> SingleImageModel:
    """Load the AortaSeg24 checkpoint once for a series of CTA scans."""
    return _model.load_model(weights_path=weights_path, use_mirroring=False)
