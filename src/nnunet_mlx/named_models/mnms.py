"""M&Ms segments LV blood pool (1), LV myocardium (2) and RV (3) on cardiac cine MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-mnms", "Dataset101_MnMs1_SA", "ssfp",
    (
        ("LVBP", "left ventricle blood pool"),
        ("LVM", "left ventricle myocardium"),
        ("RV", "right ventricle"),
    ),
    asset_note=(
        "Left ventricle cavity, myocardium and right ventricle. Weights use CC BY-NC 4.0 "
        "(research use only)."
    ),
    checkpoint_label="M&Ms cardiac cine MRI",
    channel_label="Short-axis cine cardiac MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net M&Ms cardiac MRI",
    summary="Left ventricle cavity, myocardium and right ventricle on short-axis cine MRI.",
    image={"modality": "MRI"},
    example="cardiac_cine.nii.gz", peak_memory_gb=3.47,
)
run = _model.run
load_model = _model.load_model
