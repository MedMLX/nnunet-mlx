"""KiPA22 segments renal vein (1), kidney (2), renal artery (3) and tumor (4) on CTA."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-kipa2022", "Dataset104_kipa22", "CTA",
    (
        ("renal vein", "renal vein"),
        ("kidney", "kidney"),
        ("renal artery", "renal artery"),
        ("tumor", "kidney tumor"),
    ),
    asset_note=(
        "Single-phase CTA renal vein, kidney, renal artery and tumor. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="KiPA22 renal vessels, kidney and tumor",
    channel_label="Renal CT angiography (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net KiPA22",
    summary="Renal veins, kidneys, renal arteries and renal tumors on single-phase CTA.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="renal_cta.nii.gz", peak_memory_gb=3.14,
)
run = _model.run
load_model = _model.load_model
